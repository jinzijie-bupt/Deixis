import hashlib, json
from pathlib import Path
import numpy as np

BASE_R256 = {'pick': 28.0, 'place': 32.0, 'ee': 40.0}
GRAY = 127
RING = 2.0
RING_COLORS = {'pick': (255, 0, 255), 'place': (0, 255, 255)}
FIXED_PROMPT = 'pick up the marked object and place it on the marked target'
RADII = Path('radii.json')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scaled(s):
    return {k: v * float(s) for k, v in BASE_R256.items()}


def load_radii(path=RADII):
    d = json.loads(Path(path).read_text())
    assert d.get('frozen') is True, 'radii not frozen'
    return {k: float(v) for k, v in d['R256'].items()}, sha(path)


def uv_ptr(xy256):
    if xy256 is None or not np.all(np.isfinite(xy256)):
        return None
    return np.array([(float(xy256[0]) + 0.5) / 256.0, (float(xy256[1]) + 0.5) / 256.0])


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


def keep_fraction(pick, place, ee, R256, w=224):
    return apply_mask(np.zeros((w, w, 3), np.uint8), pick, place, ee, R256)[1]
