"""등록한 두 구획선과 그 사이의 노면이 실제 픽셀에서 모두 보이는지 검사한다."""
import numpy as np


# 주차칸의 네 꼭짓점을 기준으로 밝기를 읽을 좌표를 만든다.
def polygon_grid(polygon, u, v):
    tl, tr, br, bl = polygon
    across = np.linspace(*u)[:, None]
    top, bottom = tl + across * (tr - tl), bl + across * (br - bl)
    down = np.linspace(*v)[:, None, None]
    return top + down * (bottom - top)


# 사진의 밝기 차이로 주차선과 맨바닥이 보이는지 확인한다.
def visible_pavement(gray, polygon):
    corners = np.asarray(polygon, dtype=float)
    if corners.shape != (4, 2):
        return False
    xy = polygon_grid(corners, (.15, .85, 25), (-.6, 1.6, 67))
    x, y = xy[:, :, 0], xy[:, :, 1]
    h, w = gray.shape
    if x.min() < 0 or x.max() >= w - 1 or y.min() < 0 or y.max() >= h - 1:
        return False
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = x - ix, y - iy
    samples = ((1 - dy) * ((1 - dx) * gray[iy, ix] + dx * gray[iy, ix + 1])
               + dy * ((1 - dx) * gray[iy + 1, ix] + dx * gray[iy + 1, ix + 1]))
    contrast = samples[5:-5] - np.maximum(samples[:-10], samples[10:])
    line = np.quantile(contrast, .25, axis=1)
    core = samples[26:41]
    horizontal = np.quantile(np.abs(np.diff(core, axis=1)), .9)
    vertical = np.quantile(np.ptp(core, axis=0), .85)
    spread = np.quantile(core, .93) - np.quantile(core, .07)
    if (15 < np.median(core) < 227 and horizontal < 5 and vertical < 17 and spread < 16
            and max(line[5:23].max(), line[36:50].max()) >= 9):
        return True
    inner = samples[12:53]
    if (np.quantile(np.abs(np.diff(inner, axis=1)), .90) < 5
            and np.quantile(np.ptp(inner[:, 3:-3], axis=1), .8) < 29
            and np.quantile(np.ptp(inner, axis=0), .25) > 22
            and 24 < np.median(inner) < 217):
        return True
    for upper in range(5, 23):
        for lower in range(upper + 25, min(upper + 36, len(line))):
            if min(line[upper], line[lower]) < 4 or max(line[upper], line[lower]) < 10:
                continue
            gap = lower - upper
            core = samples[upper + 5 + gap // 4:lower + 5 - gap // 4]
            if (np.quantile(np.abs(np.diff(core, n=2, axis=1)), .88) < 4
                    and np.quantile(np.ptp(core, axis=0), .8) < 14
                    and abs(np.median(core) - np.median(samples[upper+5])) > 8):
                return True
    return False
