import hashlib, json
import os
from pathlib import Path
import numpy as np

FIXED_PROMPT = 'pick up the marked object and place it on the marked target'
RES = 224
R_PX, LINE, OUTL = 9.0, 2.0, 1.0
COLORS = {'pick': (255, 0, 255), 'place': (0, 255, 255)}

REPLAY_META = Path(os.environ.get('DEIXIS_REPLAY_META', 'replays.json'))
PTR_CACHE = Path(os.environ.get('DEIXIS_CACHE', 'points.npz'))
PI05_TORCH = Path(str(Path(os.environ.get('DEIXIS_CKPT_ROOT', '.')) / 'pi05_libero_pytorch_fp32'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def xvla_primary_specs():

    m = json.loads(REPLAY_META.read_text())
    return list(m['args']['data']), m['args']['initials'], {s['spec']: s['episode_list_sha256'] for s in m['sources']}


def _dist(h, w, cx, cy, shape):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    return np.sqrt(dx * dx + dy * dy) if shape == 'ring' else np.maximum(np.abs(dx), np.abs(dy))


def draw_marker(img, uv, role):

    out = np.array(img, copy=True)
    if uv is None or not np.all(np.isfinite(uv)):
        return out
    h, w = out.shape[:2]
    assert (h, w) == (RES, RES), out.shape
    cx, cy = float(uv[0]) * w - 0.5, float(uv[1]) * h - 0.5
    d = _dist(h, w, cx, cy, 'ring' if role == 'pick' else 'square')
    band = np.abs(d - R_PX)
    out[band <= LINE / 2 + OUTL] = 0
    out[band <= LINE / 2] = COLORS[role]
    return out


class PtrCache:
    def __init__(self, path=PTR_CACHE):
        assert sha(path) == json.loads(Path(path).with_suffix('.json').read_text())['sha256'], (
            'base_pointer cache sha mismatch'
        )
        z = np.load(path)
        self.uv, self.uvp = z['uv'], z['uvp']
        self.index = json.loads(Path(path).with_suffix('.json').read_text())['index']

    def lookup(self, ep_path, k):
        off, n, st = self.index[ep_path]
        j = min(k // st, n - 1)
        place = self.uvp[off + j]
        if np.all(np.isfinite(place)):
            return 'place', place.astype(np.float64)
        for jj in range(j, -1, -1):
            u = self.uv[off + jj]
            if np.all(np.isfinite(u)):
                return 'pick', u.astype(np.float64)
        return 'pick', None
