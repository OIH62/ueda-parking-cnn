"""과거 원본 사진에 맞춰 라이브 구도의 칸 좌표만 사영한다."""
import numpy as np


# 주차칸 경계에서 사진 안에 보이는 부분만 남긴다.
def clip_to_image(polygon, width, height):
    result = polygon
    for axis, edge, direction in ((0, 0, 1), (0, width - 1, -1),
                                  (1, 0, 1), (1, height - 1, -1)):
        if not len(result):
            break
        clipped = []
        start = result[-1]
        for end in result:
            start_inside = direction * (start[axis] - edge) >= 0
            end_inside = direction * (end[axis] - edge) >= 0
            if start_inside != end_inside:
                t = (edge - start[axis]) / (end[axis] - start[axis])
                clipped.append(start + t * (end - start))
            if end_inside:
                clipped.append(end)
            start = end
        result = np.asarray(clipped)
    return result


# 현재 주차칸 좌표를 과거 사진의 촬영 구도에 맞게 바꾼다.
def layout_for_photo(live, view):
    width, height = view["width"], view["height"]
    matrix = np.asarray(view["liveToPhoto"], dtype=float)
    if width < 1 or height < 1 or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("보관 사진의 구도 정보를 확인할 수 없습니다.")
    bays = []
    for bay in live["bays"]:
        polygon = np.asarray(bay["polygon"], dtype=float)
        points = np.column_stack((polygon, np.ones(len(polygon)))) @ matrix.T
        if np.any(np.abs(points[:, 2]) < 1e-8):
            raise ValueError("보관 사진에서 주차 칸 좌표를 투영할 수 없습니다.")
        pos = points[:, :2] / points[:, 2, None]
        clipped = clip_to_image(pos, width, height)
        rounded = np.rint(clipped).astype(int)
        if len(np.unique(rounded, axis=0)) < 3:
            raise ValueError("등록한 보관 사진에서 주차 칸이 화면 밖에 있습니다.")
        bays.append({**bay, "polygon": rounded.tolist()})
    return {**live, "width": width, "height": height, "bays": bays}
