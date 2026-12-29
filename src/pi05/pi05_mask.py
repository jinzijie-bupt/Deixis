import json
import os
from pathlib import Path
import numpy as np
from pi05_cache import FIXED_PROMPT, RES, PtrCache, sha

R256 = {'pick': 28.0, 'place': 32.0, 'ee': 40.0}
GRAY = 127
RING = 2.0
RING_COLORS = {'pick': (255, 0, 255), 'place': (0, 255, 255)}
CAM_CACHE = Path(os.environ.get('DEIXIS_CAMERAS', 'cameras.json'))
CAM_CACHE_SHA = os.environ.get(
    'DEIXIS_CAMERA_DIGEST', '4b300adb8dc35f33519581e8971fba7dfe2b6081079711bf5adb5fcee36baf28'
)
MASK_CONFIG = dict(
    R256=R256,
    res=RES,
    gray=GRAY,
    ring_px=RING,
    ring_colors=RING_COLORS,
    ee_ring=None,
    order='place ring, pick ring',
    wrist='unmasked',
    prompt=FIXED_PROMPT,
)


def project_px(M, P):

    h = np.asarray(M, np.float64) @ np.r_[np.asarray(P, np.float64), 1.0]
    return np.array([255.0 - h[0] / h[2], h[1] / h[2]])


def ee_uv(M, P):
    x, y = project_px(M, P)
    return np.array([(x + 0.5) / 256.0, (y + 0.5) / 256.0])


def apply_mask(img, pick, place, ee):

    img = np.asarray(img)
    h, w = img.shape[:2]
    assert (h, w) == (RES, RES), img.shape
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


class PtrCache2(PtrCache):
    def both(self, ep_path, k):
        off, n, st = self.index[ep_path]
        j = min(k // st, n - 1)
        U, P = self.uv[off : off + n], self.uvp[off : off + n]
        fu, fp = np.isfinite(U).all(1), np.isfinite(P).all(1)

        def pick_from(F, A):
            b = np.nonzero(F[: j + 1])[0]
            if len(b):
                return A[b[-1]].astype(np.float64)
            a = np.nonzero(F[j + 1 :])[0]
            return A[j + 1 + a[0]].astype(np.float64) if len(a) else None

        return pick_from(fu, U), pick_from(fp, P)


_CAMS = None


def train_cam(e, z):

    global _CAMS
    keys = z.files if hasattr(z, 'files') else z.keys()
    if 'cam_M' in keys:
        return np.asarray(z['cam_M'], np.float64)
    if 'camera_matrix_256' in keys:
        return np.asarray(z['camera_matrix_256'], np.float64)
    if _CAMS is None:
        assert sha(CAM_CACHE) == CAM_CACHE_SHA, 'camera cache sha mismatch'
        _CAMS = json.loads(CAM_CACHE.read_text())['cams']
    return np.asarray(_CAMS[e['bddl_attr']], np.float64)
