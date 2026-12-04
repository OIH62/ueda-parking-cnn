"""U89·U94·U95의 바닥 표식과 차량을 대조해 전용면 점유를 판정한다."""
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from .detector import OCCUPIED_SCORE, ROOT, box_iou, contact, detect_region, inside
from .pavement import polygon_grid


TEMPLATES = ROOT / "model/ueda-floor-marks.png"
EDGE_TEMPLATE = ROOT / "model/ueda-u95-mark.png"
MARK_LAYOUT = {"U89": (246, 119/246, 17/64), "U94": (109, 24/109, 13/44), "U95": (74, .50, .31)}


# 칸 번호에 맞는 바닥 표식 견본을 불러온다.
@lru_cache(maxsize=3)
def _references(bay_id):
    if bay_id == "U95":
        with Image.open(EDGE_TEMPLATE) as source:
            return [source.convert("L")]
    boxes = [(0, 0, 73, 32), (0, 32, 73, 64)] if bay_id == "U89" else [(0, 64, 50, 85)]
    with Image.open(TEMPLATES) as atlas:
        return [atlas.crop(box) for box in boxes]


# 표식과 노면 무늬를 비교할 수 있도록 조명에 의한 밝기 차이를 줄인다.
def _remove_light_gradient(pixels):
    height, width = pixels.shape[-2:]
    x = np.arange(width, dtype=np.float32) - (width - 1) / 2
    y = (np.arange(height, dtype=np.float32) - (height - 1) / 2)[:, None]
    centered = pixels - pixels.mean(axis=(-2, -1), keepdims=True)
    dx = (centered * x).mean(axis=(-2, -1), keepdims=True) / (x * x).mean()
    dy = (centered * y).mean(axis=(-2, -1), keepdims=True) / (y * y).mean()
    return centered - dx * x - dy * y


# 주차칸에서 견본과 가장 닮은 표식의 위치와 점수를 찾는다.
def find_mark(image, bay_id, polygon):
    edge = bay_id == "U95"
    if not edge and polygon.shape != (4, 2):
        return None
    width, height = np.ptp(polygon, axis=0)
    left, top = polygon.min(axis=0)
    base, u, v = MARK_LAYOUT[bay_id]
    scale = width / base
    if (edge and (width < 40 or height < 30)) or (not edge and not .65 <= scale <= 1.4):
        return None
    x, y = round(left + u * width), round(top + v * height)
    tolerance = max(5, round(8 * scale)) if edge else round(10 * scale)
    min_size, min_contrast = (8, 4) if edge else (5, 2.7)
    best = None
    for ref in _references(bay_id):
        w, h = max(min_size, round(ref.width * scale)), max(min_size, round(ref.height * scale))
        roi = (max(0, x - tolerance), max(0, y - tolerance),
               min(image.width, x + w + tolerance), min(image.height, y + h + tolerance))
        if roi[2] - roi[0] < w or roi[3] - roi[1] < h:
            continue
        template = _remove_light_gradient(np.asarray(ref.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32))
        crop = np.asarray(image.crop(roi).convert("L"), dtype=np.float32)
        windows = _remove_light_gradient(sliding_window_view(crop, (h, w)))
        rms = np.sqrt((windows * windows).mean(axis=(-2, -1)))
        norm = np.maximum(rms * np.sqrt((template * template).mean()), 1e-5)
        scores = (windows * template).mean(axis=(-2, -1)) / norm
        scores[rms < min_contrast] = 0
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        score = float(scores[row, col])
        if best is not None and score <= best[0]:
            continue
        weakest = None
        if not edge:
            patches = np.array_split(windows[row, col], 3, axis=1)
            marks = np.array_split(template, 3, axis=1)
            weakest = min((a * b).sum() / max(1e-5, np.linalg.norm(a) * np.linalg.norm(b))
                          for a, b in zip(patches, marks))
        px, py = roi[0] + int(col), roi[1] + int(row)
        best = score, weakest, [px, py, px + w, py + h]
    return best


# U89·U94의 바닥 표식과 양옆 노면을 확인해 빈자리인지 판단한다.
def check_marked_ground(image, bay, detections, prediction):
    if bay["id"] not in ("U89", "U94"):
        return {}
    polygon = np.asarray(bay["polygon"], dtype=float)
    found = find_mark(image, bay["id"], polygon)
    if found is None:
        return {}
    score, weakest, mark = found
    details = {"markCorrelation": round(score, 3)}
    if score < .75 or weakest < .56:
        return details
    left = .30 if bay["id"] == "U89" else .11
    for start in (left, .80):
        xy = np.rint(polygon_grid(polygon, (start, start + .11, 12), (.37, .61, 7))).astype(int)
        patch = np.asarray([[image.getpixel((int(x), int(y)))[:3] for x, y in row] for row in xy], dtype=float)
        luminance = patch @ np.array([.299, .587, .114])
        if np.quantile(np.abs(_remove_light_gradient(luminance)), .9) > 17:
            return details
    details["markBox"] = mark
    if prediction.get("vehicleBox"):
        vehicle = next((v for v in detections if v["box"] == prediction["vehicleBox"]), None)
        if not vehicle or vehicle["className"] == "motorcycle" or vehicle["score"] >= .50:
            return details
        box = np.asarray(vehicle["box"])
        lo = np.maximum(box[:2], mark[:2])
        hi = np.minimum(box[2:], mark[2:])
        overlap = np.maximum(hi - lo, 0).prod() / ((mark[2] - mark[0]) * (mark[3] - mark[1]))
        if overlap < .8:
            return details
    label = "전용면" if bay["id"] == "U89" else "휠체어"
    evidence = (f"차량 후보 상자 안에 {label} 표식이 그대로 드러나 있고 양옆의 노면도 보입니다."
                if prediction.get("vehicleBox") else f"칸 중앙의 {label} 표식 전체와 양옆의 노면이 보입니다.")
    return {**details, "state": "vacant", "reason": None, "evidence": evidence,
            "vehicleScore": None, "vehicleBox": None}


# 전용 주차칸을 두 배율로 확대해 같은 차량이 보이는지 확인한다.
def confirm_marked_vehicle(image, polygon):
    cx, cy = polygon.mean(axis=0)
    width, depth = np.ptp(polygon, axis=0)
    confirmed = []
    for factor, mirrored in ((2.2, True), (3.1, False)):
        side = width * factor
        region = (max(0, int(cx - side / 2)), max(0, int(cy - .48 * side)),
                  min(image.width, int(cx + side / 2)), min(image.height, int(cy + max(.24 * side, .85 * depth))))
        candidates = []
        for proposal in detect_region(image, region, mode="row", mirrored=mirrored):
            foot = contact(proposal["box"], .8)
            if proposal["score"] >= OCCUPIED_SCORE and inside(foot, polygon):
                candidates.append(proposal)
        if not candidates:
            return None
        confirmed.append(max(candidates, key=lambda v: v["score"]))
    best = max(confirmed, key=lambda v: v["score"])
    if box_iou(confirmed[0]["box"], confirmed[1]["box"]) >= .55 and best["score"] >= .45:
        return best
    return None


# U95의 표식 위치를 덮는 차량 후보 중 점수가 가장 높은 차를 고른다.
def _local_vehicle(polygon, detections):
    low = polygon.min(axis=0)
    span, depth = np.ptp(polygon, axis=0)
    marker_x, marker_y = low + np.array([.65 * span, .50 * depth])
    candidates = []
    for vehicle in detections:
        x1, y1, x2, y2 = vehicle["box"]
        if (x1 <= marker_x <= x2 and y1 <= marker_y <= y2
                and .28 * span <= x2 - x1 <= 2.1 * span
                and .45 * depth <= y2 - y1 <= 2.35 * depth
                and marker_y - .08 * depth <= y2 <= marker_y + .59 * depth):
            candidates.append(vehicle)
    return max(candidates, key=lambda v: v["score"], default=None)


# 화면 끝에 보이는 U95의 표식과 차량을 대조해 점유 상태를 판정한다.
def classify_edge(image, bay, detections, *, detect_region=None):
    polygon = np.asarray(bay["polygon"], dtype=float)
    mark = find_mark(image, "U95", polygon)
    similarity, _, mark_box = mark if mark is not None else (0.0, None, None)
    vehicle = _local_vehicle(polygon, detections)
    mark_visible = similarity >= .74
    if not mark_visible and detect_region and (not vehicle or vehicle["score"] < .45):
        x, y = np.rint(polygon.mean(axis=0)).astype(int)
        scale = np.ptp(polygon[:, 0]) / 74
        extra = []
        for radius in (85, 135, 225):
            side = max(20, round(radius * scale))
            region = (max(0, x - side), max(0, y - side),
                      min(image.width, x + side), min(image.height, round(y + side * .55)))
            extra.extend(detect_region(image, region))
        vehicle = _local_vehicle(polygon, list(detections) + extra)
    score = vehicle["score"] if vehicle else 0
    if mark_visible and score < .45:
        state = "vacant"
        reason = "오른쪽에 남아 있는 바닥 표식의 획이 보여 빈자리로 판정했습니다."
    elif score >= .45 and not mark_visible:
        state = "occupied"
        reason = "차량 검출 상자가 바닥 표식 위치를 덮고 차체 하단도 이 칸에 걸립니다."
    else:
        state = "unknown"
        reason = ("바닥 표식과 차량 검출이 겹쳐 보입니다." if mark_visible else
                  "보이는 부분에서 바닥 표식이나 차량을 확인하기 어렵습니다.")
    return {"state": state, "assessable": True, "reason": reason, "evidence": reason,
            "markCorrelation": round(similarity, 3),
            "markBox": mark_box if mark_visible else None,
            "vehicleScore": vehicle["score"] if vehicle else None,
            "vehicleBox": vehicle["box"] if vehicle else None}
