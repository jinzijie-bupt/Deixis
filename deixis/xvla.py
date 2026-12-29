"""X-VLA geometry for a model-view camera. Depth is in millimetres."""

import numpy as np

DEFAULT = dict(
    crop_frac=2.0,
    mask_frac=0.0,
    act_frame="tgt_rel",
    uv_token="none",
    grey=127,
    z0=0.0458114250759321,
)
CENTRE = (0.5, 0.5)


def approach_warp(prop, act, k, kc, delta):

    prop = prop.copy()
    act = act.copy()
    w = lambda t: max(0.0, 1.0 - t / float(kc))
    prop[:2] += delta * w(k)
    for i in range(len(act)):
        act[i, :2] += delta * w(k + 1 + i)
    return prop, act


def uv_to_pix256(uv):

    u, v = float(uv[0]), float(uv[1])
    x224 = u * 224.0 - 0.5
    y224 = v * 224.0 - 0.5
    return (x224 + 0.5) * 256.0 / 224.0 - 0.5, (y224 + 0.5) * 256.0 / 224.0 - 0.5


def backproject(uv, M, z0):

    x256, y256 = uv_to_pix256(uv)
    col, row = 255.0 - x256, y256
    M = np.asarray(M, np.float64)

    A = np.array(
        [
            [M[0, 0] - col * M[2, 0], M[0, 1] - col * M[2, 1]],
            [M[1, 0] - row * M[2, 0], M[1, 1] - row * M[2, 1]],
        ]
    )
    b = -np.array(
        [
            (M[0, 2] - col * M[2, 2]) * z0 + (M[0, 3] - col * M[2, 3]),
            (M[1, 2] - row * M[2, 2]) * z0 + (M[1, 3] - row * M[2, 3]),
        ]
    )
    x, y = np.linalg.solve(A, b)
    return np.array([x, y, z0])


def crop(img, uv, cfg):

    H, W = img.shape[:2]
    side = max(8, int(round(cfg["crop_frac"] * W)))
    half = side / 2.0
    cx, cy = float(uv[0]) * W, float(uv[1]) * H
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    out = np.full((side, side, 3), cfg["grey"], np.uint8)
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(W, x0 + side), min(H, y0 + side)
    if xs1 > xs0 and ys1 > ys0:
        out[ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0] = img[ys0:ys1, xs0:xs1]
    r = cfg["mask_frac"] * W
    if r > 0:
        yy, xx = np.mgrid[0:side, 0:side]
        far = (xx + x0 + 0.5 - cx) ** 2 + (yy + y0 + 0.5 - cy) ** 2 > r * r
        out[far] = cfg["grey"]
    return out


def origin(uv, grip_closed, cfg, M, z0=None):

    if cfg["act_frame"] == "abs" or grip_closed:
        return np.zeros(3)
    o = backproject(uv, M, cfg["z0"] if z0 is None else z0)
    o[2] = 0.0
    return o


def to_frame(prop, act, o):

    prop = prop.copy()
    act = act.copy()
    prop[:3] -= o
    act[:, :3] -= o
    return prop, act


def point_tokens(model, Fmap, uv_cond, cfg):

    import torch

    B = Fmap.shape[0]
    Fn = model.point_module.v_norm(Fmap)
    c = torch.tensor(CENTRE, dtype=torch.float32, device=Fmap.device).expand(B, 2)
    q = model.gt_heat(c)
    zfeat = (q.to(Fn.dtype)[..., None] * Fn).sum(1)
    uv_tok = uv_cond.float() if cfg["uv_token"] == "abs" else c
    return model.tokens(uv_tok, zfeat)


def active_role(last_grip):
    """Use the last executed X-VLA gripper command."""
    return "place" if last_grip > 0.5 else "pick"


def depth_height(uv, depth_mm, matrix):
    """Back-project the median positive depth in the clipped 3 by 3 window."""
    x, y = uv[0] * 256 - 0.5, uv[1] * 256 - 0.5
    i, j = (int(np.clip(round(c), 0, 255)) for c in (x, y))
    window = depth_mm[max(0, j - 1) : j + 2, max(0, i - 1) : i + 2]
    positive = window[window > 0]
    if not len(positive):
        return None
    d = float(np.median(positive)) / 1000.0
    world = np.linalg.inv(matrix) @ np.array([(255 - x) * d, y * d, d, 1.0])
    return float(world[2])


def reference(uv, depth_mm, matrix, cfg=DEFAULT):
    """Return the horizontal action origin. Use the active point in both phases."""
    return origin(uv, False, cfg, matrix, depth_height(uv, depth_mm, matrix))


def restore(actions, origin):
    """Map predicted translations to world coordinates."""
    result = actions.copy()
    result[:, :3] += origin
    return result
