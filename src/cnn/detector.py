"""전체 사진과 칸 확대 사진에 공통으로 쓰는 YOLOX-S 차량 검출기."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "model/ueda-yolox.onnx"
SIDE = 640
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PROPOSAL_FLOOR = 0.10
WEAK_SCORE = 0.15
OCCUPIED_SCORE = 0.35
DARK_ROW_LUT = [round(255 * (value / 255) ** .68) for value in range(256)] * 3


# YOLOX로 사진 전체나 지정한 영역에서 차량을 찾는다.
def detect_region(image, region=None, *, mode="standard", mirrored=False):
    if region is None:
        region = (0, 0, *image.size)
    tensor, ratio = prepare_input(image, region, mode=mode, mirrored=mirrored)
    output = session().run(["output"], {"images": tensor})[0][0]
    return vehicle_boxes(output, image, region, ratio, mode=mode, mirrored=mirrored)


# 여러 영역에서 차량을 찾고 같은 차는 한 대로 합친다.
def detect_regions(image, windows):
    detections = []
    for view, (region, mode, mirrored) in enumerate(windows):
        for hit in detect_region(image, region, mode=mode, mirrored=mirrored):
            hit["view"] = view
            detections.append(hit)
    return suppress_duplicates(detections)


# 사진 비율을 유지하고 여백을 채워 640×640 모델 입력을 만든다.
def prepare_input(image, region, *, mode="standard", mirrored=False):
    crop = image.crop(region)
    if mirrored:
        crop = ImageOps.mirror(crop)
    if mode == "row" and np.percentile(np.asarray(crop.convert("L")), 60) < 88:
        crop = crop.point(DARK_ROW_LUT)
    elif mode == "review" and not mirrored:
        light, cb, cr = crop.convert("YCbCr").split()
        light = Image.blend(light, ImageOps.autocontrast(light, cutoff=1), .65)
        crop = Image.merge("YCbCr", (light, cb, cr)).convert("RGB")
    ratio = SIDE / max(crop.size)
    resized = crop.resize((int(crop.width * ratio), int(crop.height * ratio)), Image.Resampling.BILINEAR)
    canvas = np.full((SIDE, SIDE, 3), 114, dtype=np.float32)
    canvas[:resized.height, :resized.width] = resized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])
    return tensor, ratio


# CPU에서 사용할 YOLOX 모델을 한 번만 불러온다.
@lru_cache(maxsize=1)
def session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


# 차량 위치를 계산할 때 쓸 격자 좌표와 간격을 구한다.
@lru_cache(maxsize=1)
def anchors():
    grids, strides = [], []
    for stride in (8, 16, 32):
        side = SIDE // stride
        rows, cols = np.indices((side, side), dtype=np.float32)
        grids.append(np.column_stack((cols.ravel(), rows.ravel())))
        strides.append(np.full((side * side, 1), stride, dtype=np.float32))
    return np.concatenate(grids), np.concatenate(strides)


# 모델 예측에서 차량을 골라 원본 사진의 좌표로 바꾼다.
def vehicle_boxes(output, image, region, ratio, *, mode="standard", mirrored=False):
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    min_x = 3 if mode == "row" or left > 0 else -np.inf
    min_y = 3 if mode == "row" or top > 0 else -np.inf
    max_x = width - 3 if mode == "row" or right < image.width else np.inf
    max_y = height - 3 if mode == "row" or bottom < image.height else np.inf
    locations = np.flatnonzero(output[:, 4] >= PROPOSAL_FLOOR)
    if not len(locations):
        return []
    output = output[locations]

    class_scores = output[:, 5:]
    classes = class_scores.argmax(axis=1)
    scores = output[:, 4] * class_scores.max(axis=1)
    keep = (scores >= PROPOSAL_FLOOR) & np.isin(classes, list(VEHICLES))

    grid, stride = anchors()
    cells = locations[keep]
    centers = (output[keep, :2] + grid[cells]) * stride[cells]
    sizes = np.exp(np.clip(output[keep, 2:4], -10, 10)) * stride[cells]
    corners = np.column_stack((centers - sizes / 2, centers + sizes / 2)) / ratio
    detections = []
    for box, score, class_id in zip(corners, scores[keep], classes[keep]):
        x1, y1, x2, y2 = box
        if mode != "standard":
            x1, y1 = max(0, round(float(x1))), max(0, round(float(y1)))
            x2, y2 = min(width, round(float(x2))), min(height, round(float(y2)))
        if mirrored:
            x1, x2 = width - x2, width - x1
        if x1 < min_x or y1 < min_y or x2 > max_x or y2 > max_y:
            continue
        mapped = [max(0, round(float(x1) + left)), max(0, round(float(y1) + top)),
                  min(image.width, round(float(x2) + left)),
                  min(image.height, round(float(y2) + top))]
        if mapped[0] < mapped[2] and mapped[1] < mapped[3]:
            detections.append({"box": mapped, "score": round(float(score), 4),
                               "className": VEHICLES[int(class_id)]})
    return detections


# 겹치는 차량 상자를 하나로 묶고 각 영역의 검출 점수를 남긴다.
def suppress_duplicates(detections):
    if not detections:
        return []
    boxes = np.asarray([d["box"] for d in detections], dtype=np.float32)
    order = np.argsort([-d["score"] for d in detections], kind="stable")
    result = []
    while len(order):
        index = order[0]
        if detections[index]["score"] < WEAK_SCORE:
            break
        iou = box_iou(boxes[index], boxes[order])
        views = {}
        for other in order[iou >= .45]:
            d = detections[other]
            views.setdefault(d.get("view", 0), (d["box"], d["score"]))
        vehicle = {k: detections[index][k] for k in ("box", "score", "className")}
        vehicle["observations"] = list(views.values())
        result.append(vehicle)
        order = order[iou < .45]
    return result


# 두 차량 상자가 얼마나 겹치는지 0~1 사이의 값으로 구한다.
def box_iou(first, second):
    a, b = np.asarray(first), np.asarray(second)
    sides = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    overlap = np.maximum(sides, 0).prod(axis=-1)
    union = (a[..., 2:] - a[..., :2]).prod(axis=-1) + (b[..., 2:] - b[..., :2]).prod(axis=-1) - overlap
    return overlap / union


# 차량 상자의 가로 중앙에서 지정한 높이의 기준점을 구한다.
def contact(box, fraction):
    x1, y1, x2, y2 = box
    return np.asarray([.5 * (x1 + x2), y1 + fraction * (y2 - y1)])


# 주차칸의 면적을 가장 긴 변의 길이로 나눠 사진 속 두께를 추정한다.
def polygon_thickness(polygon):
    following = np.roll(polygon, -1, axis=0)
    area = .5 * abs(np.sum(polygon[:, 0] * following[:, 1] - polygon[:, 1] * following[:, 0]))
    return area / max(1.0, np.linalg.norm(following - polygon, axis=1).max())


# 기준점이 주차칸 경계 안에 있는지 확인한다.
def inside(point, polygon):
    edges = np.roll(polygon, -1, axis=0) - polygon
    offsets = point - polygon
    signed = edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0]
    return bool(np.all(signed >= -0.01) or np.all(signed <= 0.01))
