"""pi0.5 views. Use (u, v) in the rotated front image."""

import numpy as np

RES = 224
CROP_SIDE_FRAC = 64 / 256
CROP_OUT = 224
R256 = {"pick": 28.0, "place": 32.0, "ee": 40.0}
GRAY = 127
RING = 2.0
RING_COLORS = {"pick": (255, 0, 255), "place": (0, 255, 255)}


def project_px(M, P):
    """World point -> MODEL-VIEW pixel (x, y) of the 256 agentview."""
    h = np.asarray(M, np.float64) @ np.r_[np.asarray(P, np.float64), 1.0]
    return np.array([255.0 - h[0] / h[2], h[1] / h[2]])


def ee_uv(M, P):
    x, y = project_px(M, P)
    return np.array([(x + 0.5) / 256.0, (y + 0.5) / 256.0])


def mask(img, pick, place, ee, rings=True):

    img = np.asarray(img)
    h, w = img.shape[:2]
    assert (h, w) == (RES, RES), img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    keep = np.zeros((h, w), bool)
    dist = {}
    for role, uv in (("pick", pick), ("place", place), ("ee", ee)):
        if uv is None or not np.all(np.isfinite(uv)):
            continue
        r = R256[role] * w / 256.0
        d = np.sqrt((xx - (float(uv[0]) * w - 0.5)) ** 2 + (yy - (float(uv[1]) * h - 0.5)) ** 2)
        keep |= d <= r
        dist[role] = (d, r)
    out = np.full_like(img, GRAY)
    out[keep] = img[keep]
    if rings:
        for role in ("place", "pick"):
            if role in dist:
                d, r = dist[role]
                out[np.abs(d - r) <= RING / 2] = RING_COLORS[role]
    return out, float(keep.mean())


def crop_target(closed, pick, place):
    return ("place", place) if closed else ("pick", pick)


def crop_native(img, uv, role):

    img = np.asarray(img)
    H, W = img.shape[:2]
    side = max(8, int(round(CROP_SIDE_FRAC * W)))
    half = side / 2.0
    cx, cy = float(uv[0]) * W, float(uv[1]) * H
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    out = np.full((side, side, 3), GRAY, np.uint8)
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(W, x0 + side), min(H, y0 + side)
    if xs1 > xs0 and ys1 > ys0:
        out[ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0] = img[ys0:ys1, xs0:xs1]
    r = R256[role] / 256.0 * W
    yy, xx = np.mgrid[0:side, 0:side]
    far = (xx + x0 + 0.5 - cx) ** 2 + (yy + y0 + 0.5 - cy) ** 2 > r * r
    out[far] = GRAY
    return out, dict(
        W=W,
        side=side,
        x0=x0,
        y0=y0,
        cx=cx,
        cy=cy,
        r=r,
        clipped=bool(x0 < 0 or y0 < 0 or x0 + side > W or y0 + side > H),
    )


def bilinear(img, n):
    img = np.asarray(img)
    h, w = img.shape[:2]
    ys = (np.arange(n) + 0.5) * h / n - 0.5
    xs = (np.arange(n) + 0.5) * w / n - 0.5
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    fy = (ys - y0)[:, None, None]
    fx = (xs - x0)[None, :, None]
    ya, yb = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    xa, xb = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    f = img.astype(np.float64)
    top = f[ya][:, xa] * (1 - fx) + f[ya][:, xb] * fx
    bot = f[yb][:, xa] * (1 - fx) + f[yb][:, xb] * fx
    return np.clip(np.rint(top * (1 - fy) + bot * fy), 0, 255).astype(np.uint8)


def crop_view(img, uv, role):

    assert role in ("pick", "place"), role
    if uv is None or not np.all(np.isfinite(np.asarray(uv, np.float64))):
        return np.full((CROP_OUT, CROP_OUT, 3), GRAY, np.uint8), dict(role=role, ok=False)
    c, g = crop_native(img, uv, role)
    big = bilinear(c, CROP_OUT)
    s = CROP_OUT / g["side"]
    yy, xx = np.mgrid[0:CROP_OUT, 0:CROP_OUT].astype(np.float64)
    d = np.sqrt(((xx + 0.5) / s + g["x0"] - g["cx"]) ** 2 + ((yy + 0.5) / s + g["y0"] - g["cy"]) ** 2) * s
    big[np.abs(d - g["r"] * s) <= RING / 2] = RING_COLORS[role]
    return big, dict(
        role=role,
        ok=True,
        centre_px=[round(g["cx"] - 0.5, 2), round(g["cy"] - 0.5, 2)],
        W=g["W"],
        side=g["side"],
        clipped=g["clipped"],
    )


def closed(action):
    return bool(action[6] > 0)


def wrist(image, pick, place, ee, closed):
    """Show the wrist only when the hand and target discs strictly overlap."""
    role, target = crop_target(closed, pick, place)
    if target is not None and np.all(np.isfinite(target)):
        distance = np.linalg.norm(np.asarray(ee) - np.asarray(target)) * 256.0
        if distance < R256["ee"] + R256[role]:
            return image
    return np.full_like(image, GRAY)
