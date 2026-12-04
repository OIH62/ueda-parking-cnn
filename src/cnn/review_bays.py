"""이미 촬영한 원본에서 보류된 주차 칸만 다른 배율과 노출로 다시 확인한다."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .archive_layout import layout_for_photo
from .marked_bays import _remove_light_gradient, check_marked_ground, classify_edge
from .pavement import polygon_grid, visible_pavement
from .detector import ROOT, box_iou, contact, detect_regions, inside, polygon_thickness
from .ueda_model import LAYOUT


# 가까운 보류 칸을 묶어 두 배율로 확대하고 차량을 찾는다.
def _review_groups(image, bays):
    groups = []
    for bay in bays:
        polygon = np.asarray(bay["polygon"])
        center = polygon.mean(axis=0)
        width = max(45, np.ptp(polygon[:, 0]))
        for origin, span, members in groups:
            if (.76 <= width / span <= 1.32 and abs(center[0] - origin[0]) < .38 * span
                    and abs(center[1] - origin[1]) < .21 * span
                    and bay["row"] == members[0]["row"]):
                members.append(bay)
                break
        else:
            groups.append((center, width, [bay]))
    for (cx, cy), span, members in groups:
        windows = []
        for scale, mirrored in ((2.12, False), (4.15, True)):
            width = span * scale
            region = (max(0, int(cx - width / 2)), max(0, int(cy - .48 * width)),
                      min(image.width, int(cx + width / 2)), min(image.height, int(cy + .28 * width)))
            windows.append((region, "review", mirrored))
        yield members, detect_regions(image, windows)


# 두 확대 사진에서 찾은 차가 이 칸에 있는지 확인한다.
def _confirmed(candidate, polygon, occupied):
    views = candidate["observations"]
    if len(views) < 2 or candidate["score"] < .42:
        return False
    span = np.ptp(polygon[:, 0])
    for box, score in views:
        if (score < .26 or not .35*span <= box[2]-box[0] <= 1.45*span
                or not all(inside(contact(box, f), polygon) for f in (.74, .84))):
            return False
    box = candidate["box"]
    return (box_iou(views[0][0], views[1][0]) >= .62
            and all(box_iou(box, previous) < .45 for previous in occupied))


# 밝기를 보정하기 전후에 주차선과 바닥이 모두 보이는지 확인한다.
def _ground(gray, polygon):
    if polygon.shape != (4, 2) or polygon_thickness(polygon) < 6:
        return False
    low = np.maximum(0, np.floor(polygon.min(axis=0) - 30).astype(int))
    high = np.minimum(gray.shape[::-1], np.ceil(polygon.max(axis=0) + 31).astype(int))
    raw = gray[low[1]:high[1], low[0]:high[0]]
    dark, bright = np.percentile(raw, (10, 90))
    if bright - dark < 15:
        return False
    smooth = Image.fromarray(raw).filter(ImageFilter.GaussianBlur(.55))
    balanced = Image.blend(smooth, ImageOps.autocontrast(smooth, cutoff=1), .5)
    return all(visible_pavement(np.asarray(patch), polygon - low) for patch in (smooth, balanced))


REFERENCE_SHA256 = "dce37ad88b169b92c4a0578edf6e32f7fc61fd9aab9073709c54f34fca0f6eac"


# 주차칸을 세 부분으로 나눠 바닥의 무늬와 밝기를 구한다.
def _floor_pieces(gray, polygon):
    grid = polygon_grid(polygon, (.10, .90, 39), (-.08, 1.08, 23))
    x, y = np.rint(grid).astype(int).transpose(2, 0, 1)
    sample = gray[y.clip(0, gray.shape[0] - 1), x.clip(0, gray.shape[1] - 1)].astype(float)
    for patch in np.hsplit(sample, 3):
        pattern = _remove_light_gradient(patch)
        yield pattern, pattern.std(), np.median(patch)


# 야간 사진에서 빈칸의 바닥 무늬를 추출해 칸 번호별로 저장한다.
@lru_cache(maxsize=1)
def _empty_reference():
    folder = ROOT / "data/ueda-history"
    try:
        manifest = json.loads((folder / "manifest.json").read_bytes())
        frame = next(f for f in manifest["frames"] if f["id"] == "night")
        photo = (folder / "night.jpg").read_bytes()
        if frame["sha256"] != REFERENCE_SHA256 or sha256(photo).hexdigest() != REFERENCE_SHA256:
            return {}
        layout = layout_for_photo(json.loads(LAYOUT.read_bytes()), frame["view"])
    except (OSError, ValueError, KeyError, StopIteration):
        return {}
    with Image.open(BytesIO(photo)) as source:
        gray = np.asarray(source.convert("L"))
    rows = {"center-left", "center-right", "street-front", "building-side"}
    references = {}
    for bay in layout["bays"]:
        if bay["row"] in rows and not bay.get("partialView") and len(bay["polygon"]) == 4:
            pieces = tuple(_floor_pieces(gray, np.asarray(bay["polygon"])))
            if all(contrast >= 3.2 for _, contrast, _ in pieces):
                references[bay["id"]] = pieces
    return references


# 현재 칸의 바닥 무늬가 빈칸일 때와 일치하는지 확인한다.
def _matches_floor(gray, polygon, reference):
    if not reference or polygon.shape != (4, 2) or polygon_thickness(polygon) < 5.5:
        return False
    for offset in product((-2, 0, 2), repeat=2):
        pieces = _floor_pieces(gray, polygon + offset)
        for (base, strength, median), (current, contrast, brightness) in zip(reference, pieces):
            if not .50 * strength <= contrast <= 1.9 * strength or abs(median - brightness) > 26:
                break
            if (base * current).mean() / (strength * contrast) < .72:
                break
        else:
            return True
    return False


# 차량과 바닥을 확인해 보류된 한 칸의 상태를 다시 판단한다.
def _review_bay(image, gray, bay, candidates, baseline_vehicles, occupied, reference):
    polygon = np.asarray(bay["polygon"], dtype=float)
    if bay.get("partialView"):
        vehicles = baseline_vehicles + candidates
        if bay.get("vehicleBox"):
            vehicles = [*vehicles, {"box":bay["vehicleBox"], "score":bay["vehicleScore"]}]
        result = classify_edge(image, bay, vehicles)
        if result["state"] == "occupied":
            if any(c["box"] == result["vehicleBox"] and len(c["observations"]) == 2
                   for c in candidates):
                return result
        return {}

    nearby = [c for c in candidates if any(inside(contact(c["box"], f), polygon) for f in (.68, .78, .88))]
    if bay["id"] in ("U89", "U94"):
        ground = check_marked_ground(image, bay, baseline_vehicles, bay)
        if ground.get("markBox"):
            if ground.get("state") == "vacant" and not nearby:
                return ground
            return {}
    for vehicle in nearby:
        if _confirmed(vehicle, polygon, occupied):
            return {"state":"occupied", "vehicleBox":vehicle["box"], "vehicleScore":vehicle["score"],
                    "reason":None, "evidence":"두 확대 사진에서 같은 차량이 검출됐고, 차체 하단이 모두 이 칸에 있습니다."}
    if nearby:
        return {}
    if (bay.get("vehicleScore") or 0) < .22 and _matches_floor(gray, polygon, reference.get(bay["id"])):
        return {"state":"vacant", "vehicleBox":None, "vehicleScore":None, "reason":None,
                "evidence":"두 확대 영상에서 차량이 잡히지 않고, 칸의 세 구역 모두 빈 칸을 찍은 기준 사진의 노면과 일치합니다."}
    if not bay.get("vehicleBox") and bay.get("kind", "ordinary") == "ordinary" and _ground(gray, polygon):
        return {"state":"vacant", "reason":None, "evidence":"확대 검사에서 차량 후보가 없고, 노면과 구획선이 밝기 보정 전후에 확인됩니다."}
    return {}


# 보류된 칸만 다시 검사하고 새로 확인한 상태를 반영한다.
def review_unknown(jpeg_bytes, baseline):
    pending = [bay for bay in baseline["bays"] if bay["state"] == "unknown"]
    changes = {}
    if pending:
        with Image.open(BytesIO(jpeg_bytes)) as source:
            if source.size != (baseline["width"], baseline["height"]):
                raise ValueError("재분석 원본의 크기와 첫 분석 결과가 다릅니다.")
            image = source.convert("RGB")
        gray = np.asarray(image.convert("L"))
        reference = {} if sha256(jpeg_bytes).hexdigest() == REFERENCE_SHA256 else _empty_reference()
        occupied = [b["vehicleBox"] for b in baseline["bays"] if b["state"] == "occupied" and b.get("vehicleBox")]
        for bays, candidates in _review_groups(image, pending):
            for bay in bays:
                update = _review_bay(image, gray, bay, candidates, baseline["vehicles"], occupied, reference)
                if update:
                    changes[bay["id"]] = update
                    if update["state"] == "occupied":
                        occupied.append(update["vehicleBox"])
    vacant = sum(update["state"] == "vacant" for update in changes.values())
    bays = [{**bay, **changes[bay["id"]]} if bay["id"] in changes else bay for bay in baseline["bays"]]
    return {**baseline, "bays":bays,
            "review":{"examined":len(pending), "resolved":len(changes), "vacant":vacant,
                      "occupied":len(changes)-vacant, "remaining":len(pending)-len(changes),
                      "resolvedIds":[b["id"] for b in bays if b["id"] in changes]}}
