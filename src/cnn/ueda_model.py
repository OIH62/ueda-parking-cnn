"""주차장 전체·칸 확대 관측을 합쳐, 한 장의 사진에서 95칸의 상태를 결정한다."""

from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageDraw

from .detector import OCCUPIED_SCORE, ROOT, contact, detect_region, detect_regions, inside, polygon_thickness
from .marked_bays import check_marked_ground, classify_edge, confirm_marked_vehicle
from .pavement import visible_pavement

from .detector import MODEL, PROPOSAL_FLOOR, WEAK_SCORE, suppress_duplicates

LAYOUT = ROOT / "data/ueda-layout.json"


# 주차장 사진에서 차량을 찾고 95개 주차칸의 상태를 판정한다.
def analyze(jpeg_bytes, *, view=None):
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    if view is not None:
        from .archive_layout import layout_for_photo
        layout = layout_for_photo(layout, view)
    with Image.open(BytesIO(jpeg_bytes)) as source:
        if source.size != (layout["width"], layout["height"]):
            raise ValueError("카메라 영상 크기가 등록한 주차 구도와 달라 판정할 수 없습니다.")
        image = source.convert("RGB")

    bays = layout["bays"]
    windows = [(region, "standard", False) for region in regions_for_bays(image, bays)]
    windows.extend((region, "row", True) for region in bank_regions(image, bays))
    vehicles = detect_regions(image, windows)
    bays = match_bays(image, bays, vehicles)
    for vehicle in vehicles:
        vehicle.pop("observations")
    coverage = {key: layout[key] for key in ("officialCapacity", "capacitySource", "source") if key in layout}
    if "coverage" in layout:
        coverage["notes"] = layout["coverage"]
    return {"model": "YOLOX-S", "width": image.width, "height": image.height,
            "vehicles": vehicles, "bays": bays, "coverage": coverage}


# 사진 전체, 여러 칸을 담은 구역, 개별 칸 주변의 검사 좌표를 차례로 구한다.
def regions_for_bays(image, bays):
    yield (0, 0, image.width, image.height)
    eligible = [bay for bay in bays if bay.get("assessable", True) and not bay.get("partialView")]
    if not eligible:
        return

    points = np.concatenate([bay["polygon"] for bay in eligible])
    low_x, low_y = np.maximum(points.min(axis=0) - 125, (0, 0)).astype(int)
    high_x, high_y = np.minimum(points.max(axis=0) + 125, image.size).astype(int)

    # 이웃한 검사 영역이 서로 겹치도록 시작 좌표를 정한다.
    def starts(low, high, window):
        count = max(1, int(np.ceil((high - low - window) / (window * .7))) + 1)
        return np.rint(np.linspace(low, max(low, high - window), count)).astype(int)

    x_starts = starts(low_x, high_x, 760)
    for y in starts(low_y, high_y, 640):
        for x in x_starts:
            yield (int(x), int(y), int(min(high_x, x + 760)), int(min(high_y, y + 640)))

    covered = []
    for bay in eligible:
        polygon = np.asarray(bay["polygon"])
        cx, cy = polygon.mean(axis=0)
        width = max(58, float(np.ptp(polygon[:, 0])))
        if any(.65 <= width / previous_width <= 1.55
               and abs(cx - x) < width * .80 and abs(cy - y) < width * .43
               for x, y, previous_width in covered):
            continue
        covered.append((cx, cy, width))
        yield (max(0, int(cx - 1.55*width)), max(0, int(cy - .98*width)),
               min(image.width, int(cx + 1.55*width)), min(image.height, int(cy + .66*width)))


# 같은 줄에서 카메라와의 거리가 비슷한 주차칸을 한 검사 영역으로 묶는다.
def bank_regions(image, bays):
    zones = {}
    rows = {"center-left", "center-right", "right-left", "right-right", "street-rear"}
    for bay in bays:
        if bay.get("row") in rows:
            polygon = np.asarray(bay["polygon"])
            layer = int((polygon[:, 1].mean() - image.height * 4 / 9) // 65)
            zones.setdefault((bay["row"], layer), []).extend(polygon)
    for points in zones.values():
        points = np.asarray(points)
        low, high = points.min(axis=0), points.max(axis=0)
        width = max(150, high[0] - low[0] + 80)
        cx = (high[0] + low[0]) / 2
        yield (max(0, int(cx - width * .65)), max(0, int(low[1] - width * .35)),
               min(image.width, int(cx + width * .65)), min(image.height, int(high[1] + width * .2)))


# 주차칸 안의 밝기와 명암 차이가 판정에 충분한지 확인한다.
def visibility(gray, polygon):
    left, top = np.maximum(0, polygon.min(axis=0).astype(int))
    right, bottom = np.minimum(polygon.max(axis=0).astype(int) + 1, gray.shape[::-1])
    if right <= left or bottom <= top:
        return False
    mask = Image.new("L", (right - left, bottom - top))
    outline = [(int(x - left), int(y - top)) for x, y in polygon]
    ImageDraw.Draw(mask).polygon(outline, fill=255)
    pixels = gray[top:bottom, left:right][np.asarray(mask) != 0]
    if not len(pixels):
        return False
    low, high = np.percentile(pixels, [10, 90])
    return bool(high > 19 and low < 236 and high - low > 7)


# 검출된 차량을 주차칸에 배정하고 바닥 단서를 확인해 칸별 상태를 정한다.
def match_bays(image, bays, detections):
    polygons = [np.asarray(b["polygon"], dtype=float) for b in bays]
    centers = [p.mean(axis=0) for p in polygons]
    dimensions = [np.maximum(p.max(axis=0) - p.min(axis=0), 1) for p in polygons]
    thickness = [polygon_thickness(polygon) for polygon in polygons]
    bounds = np.asarray([[*p.min(axis=0), *p.max(axis=0)] for p in polygons])
    partial = [bay.get("partialView", False) for bay in bays]

    # 차량 기준점이 들어가는 주차칸을 찾는다.
    def target(point):
        x, y = point
        possible = np.flatnonzero((bounds[:, 0] <= x) & (x <= bounds[:, 2])
                                  & (bounds[:, 1] <= y) & (y <= bounds[:, 3]))
        candidates = [i for i in possible if not partial[i] and inside(point, polygons[i])]
        if candidates:
            return min(candidates, key=lambda i: np.linalg.norm((point - centers[i]) / dimensions[i]))
        return None

    matches = {}
    uncertain = set()
    for vehicle in detections:
        box, score = vehicle["box"], vehicle["score"]
        point = contact(box, .75)
        index = target(point)
        observations = vehicle.get("observations", [(box, score)])
        strong_views = [(b, value) for b, value in observations if value >= .13]
        lower_contact = False
        if index is None and len(strong_views) >= 3 and score >= .22:
            lower = target(contact(box, .93))
            if (lower is not None and thickness[lower] < 17 and bays[lower].get("row") != "street-rear"
                    and box[2] - box[0] <= 3.3 * (box[3] - box[1])):
                agreeing = sum(target(contact(b, .88)) == lower and target(contact(b, .93)) == lower
                               for b, _ in strong_views)
                if agreeing >= max(3, np.ceil(.75 * len(strong_views))):
                    index = lower
                    lower_contact = True
        if index is not None:
            fraction = .93 if lower_contact else .75
            votes = sum(target(contact(b, fraction)) == index for b, _ in strong_views)
            width_ratio = (box[2] - box[0]) / dimensions[index][0]
            plausible_size = (.37 <= width_ratio <= 1.45
                              and box[3] - box[1] <= .88 * dimensions[index][0])
            repeated = ((votes >= 2 and score >= .235 and votes >= .65 * len(strong_views))
                        or (votes >= 3 and score >= .18 and votes >= .75 * len(strong_views)))
            confirmed = score >= OCCUPIED_SCORE or (plausible_size and repeated)
            match = (confirmed, score, vehicle, votes, lower_contact)
            if index not in matches or match[:2] > matches[index][:2]:
                matches[index] = match
            if thickness[index] < 17:
                for frac in (.69, .88):
                    other = target(contact(box, frac))
                    if other is not None and other != index:
                        uncertain.add(other)
        else:
            for i, poly in enumerate(polygons):
                if not partial[i] and inside(point, centers[i] + 1.12 * (poly - centers[i])):
                    uncertain.add(i)

    possibly_hidden = set()
    row_indices = {}
    for index, bay in enumerate(bays):
        row_indices.setdefault(bay.get("row"), []).append(index)
    for indices in row_indices.values():
        ordered = sorted(indices, key=lambda i: centers[i][1])
        parked = {i for i in ordered if i in matches and matches[i][0]}
        crowded = len(parked) >= .5 * len(ordered)
        for position, current in enumerate(ordered):
            if current in matches or thickness[current] > 28:
                continue
            nearby = ordered[max(0, position - 2):position + 3]
            if crowded and parked.intersection(nearby):
                possibly_hidden.add(current)

    gray = np.asarray(image.convert("L"))
    result = []
    for index, bay in enumerate(bays):
        match = matches.get(index)
        state = "unknown"
        reason = None
        evidence = None
        vehicle = match[2] if match else None
        assessable = bay.get("assessable", True)
        details = {}
        if partial[index]:
            details = classify_edge(image, bay, detections, detect_region=detect_region)
        elif not assessable:
            state = "unobservable"
            reason = bay.get("reason") or "이 구도에서는 칸 전체를 확인하기 어렵습니다."
        elif match and match[0]:
            state = "occupied"
            if match[4]:
                evidence = f"서로 다른 확대 영상 {match[3]}개에서 차체 하단이 이 칸에 겹칩니다."
            elif match[3] >= 2:
                evidence = f"서로 다른 확대 영상 {match[3]}개에서 같은 칸에 차량이 검출됐습니다."
            else:
                evidence = "차량 검출 상자의 접지점이 이 칸 안에 있습니다."
        elif match:
            reason = "차량 후보의 점수 또는 같은 칸에 배정된 검출 횟수가 부족합니다."
        elif index in uncertain:
            reason = "차량이 주차 칸의 경계에 걸쳐 보입니다."
        elif index in possibly_hidden:
            reason = "혼잡한 줄에서 가까운 차량이 이 칸을 가릴 수 있습니다."
        elif thickness[index] < 8:
            reason = "사진에서 주차 칸의 폭이 너무 좁습니다."
        elif not visibility(gray, polygons[index]):
            reason = "차량과 바닥을 구분할 수 있을 만큼 명암 차이가 크지 않습니다."
        else:
            state = "vacant"
        if not match and assessable and not partial[index] and state == "unknown":
            if visible_pavement(gray, polygons[index]):
                state = "vacant"
                reason = None
                evidence = "칸 안에서 연속된 노면과 주차선을 확인했습니다."
        prediction = {"id": bay["id"], "polygon": bay["polygon"], "kind": bay.get("kind", "ordinary"),
                      "row": bay.get("row"), "state": state, "assessable": assessable,
                      "partialView": partial[index], "reason": reason, "evidence": evidence,
                      "vehicleScore": vehicle["score"] if vehicle else None,
                      "vehicleBox": vehicle["box"] if vehicle else None, **details}
        if assessable and bay["id"] in ("U89", "U94"):
            prediction.update(check_marked_ground(image, bay, detections, prediction))
            if not prediction.get("markBox") and prediction["state"] != "occupied":
                verified = confirm_marked_vehicle(image, polygons[index])
                if verified:
                    prediction.update(state="occupied", reason=None, vehicleScore=verified["score"],
                                      vehicleBox=verified["box"],
                                      evidence="바닥 표식 위치에 걸린 같은 차량을 두 배율의 확대 영상에서 확인했습니다.")
        result.append(prediction)
    return result
