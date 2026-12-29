import numpy as np

# Disc radii in pixels of a 256-pixel forward view.
RADII = {'pick': 30.318, 'place': 34.65, 'ee': 43.312}
GRAY = 127
RING = 2.0
RING_COLORS = {'pick': (255, 0, 255), 'place': (0, 255, 255)}
FIXED_PROMPT = 'pick up the marked object and place it on the marked target'


def uv_world(pw, K, E):
    pc = np.linalg.inv(np.asarray(E, np.float64)) @ np.r_[np.asarray(pw, np.float64), 1.0]
    uvw = np.asarray(K, np.float64) @ pc[:3]
    return np.array([uvw[0] / uvw[2] / 480.0, uvw[1] / uvw[2] / 480.0])


def apply_mask(img, pick, place, ee, R256):
    img = np.asarray(img)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    keep = np.zeros((h, w), bool)
    dist = {}
    for role, uv in (('pick', pick), ('place', place), ('ee', ee)):
        if uv is None or not np.all(np.isfinite(uv)):
            continue
        r = R256[role] * w / 256.0
        d = np.sqrt((xx - (float(uv[0]) * w - 0.5)) ** 2 + (yy - (float(uv[1]) * h - 0.5)) ** 2)
        keep |= d <= r
        dist[role] = (d, r)
    out = np.full_like(img, GRAY)
    out[keep] = img[keep]
    for role in ('place', 'pick'):
        if role in dist:
            d, r = dist[role]
            out[np.abs(d - r) <= RING / 2] = RING_COLORS[role]
    return out, float(keep.mean())
