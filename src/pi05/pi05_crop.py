import numpy as np
import pi05_mask as BC2
from pi05_cache import FIXED_PROMPT, RES
from pi05_mask import GRAY, R256, RING, RING_COLORS

ABL = {
    'mask': dict(rings=True, ee=True, place=True, prompt='fixed'),
    'mask_noring': dict(rings=False, ee=True, place=True, prompt='fixed'),
    'mask_noee': dict(rings=True, ee=False, place=True, prompt='fixed'),
    'mask_lang': dict(rings=True, ee=True, place=True, prompt='instruction'),
    'mask_noplace': dict(rings=True, ee=True, place=False, prompt='fixed'),
    'mask_crop': dict(rings=True, ee=True, place=True, prompt='fixed'),
}
MASK_ARMS = tuple(ABL)
PTR_ARMS = ('point_module',) + MASK_ARMS


def apply_mask3(img, pick, place, ee, rings=True):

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
    if rings:
        for role in ('place', 'pick'):
            if role in dist:
                d, r = dist[role]
                out[np.abs(d - r) <= RING / 2] = RING_COLORS[role]
    return out, float(keep.mean())


def render_view(arm, img, pick, place, ee):

    f = ABL[arm]
    if f['rings'] and f['ee'] and f['place']:
        return BC2.apply_mask(img, pick, place, ee)
    return apply_mask3(img, pick, place if f['place'] else None, ee if f['ee'] else None, rings=f['rings'])


def policy_prompt(arm, instruction):
    return FIXED_PROMPT if ABL[arm]['prompt'] == 'fixed' else str(instruction)


def prompt_desc(arm, eval_side=False):
    if ABL[arm]['prompt'] == 'fixed':
        return FIXED_PROMPT
    return 'job instruction verbatim' if eval_side else 'episode instruction verbatim'


def mask_config(arm):
    if arm == 'mask':
        return BC2.MASK_CONFIG
    f = ABL[arm]
    c = dict(BC2.MASK_CONFIG, arm=arm, ablation=dict(f), prompt=prompt_desc(arm))
    if not f['rings']:
        c.update(ring_px=None, ring_colors=None, order=None)
    if not f['ee']:
        c['R256'] = {k: v for k, v in R256.items() if k != 'ee'}
    if not f['place']:
        c['R256'] = {k: v for k, v in R256.items() if k != 'place'}
        c['ring_colors'] = {'pick': RING_COLORS['pick']}
        c['order'] = 'pick ring'
    if arm == 'mask_crop':
        c['crop'] = CROP_CONFIG
    return c


CROP_SIDE_FRAC = 64 / 256
CROP_OUT = 224
CROP_TESTS = ('none', 'swap', 'grey')
CROP_CONFIG = dict(
    version='pi05_crop',
    design='active_point_crop',
    side_frac=CROP_SIDE_FRAC,
    radius_frac={k: R256[k] / 256.0 for k in ('pick', 'place')},
    out=CROP_OUT,
    gray=GRAY,
    ring_px=RING,
    ring_colors=RING_COLORS,
    resize='numpy bilinear, half-pixel centres, edge clamp',
    target='pick while the last executed gripper command is open, place once closed; missing point -> all grey',
    slot='right_wrist_0_rgb, image_mask True',
    source='native-resolution model-view front image',
    semantics='reference_frame.crop',
)


def crop_target(closed, pick, place):
    return ('place', place) if closed else ('pick', pick)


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

    assert role in ('pick', 'place'), role
    if uv is None or not np.all(np.isfinite(np.asarray(uv, np.float64))):
        return np.full((CROP_OUT, CROP_OUT, 3), GRAY, np.uint8), dict(role=role, ok=False)
    c, g = crop_native(img, uv, role)
    big = bilinear(c, CROP_OUT)
    s = CROP_OUT / g['side']
    yy, xx = np.mgrid[0:CROP_OUT, 0:CROP_OUT].astype(np.float64)
    d = np.sqrt(((xx + 0.5) / s + g['x0'] - g['cx']) ** 2 + ((yy + 0.5) / s + g['y0'] - g['cy']) ** 2) * s
    big[np.abs(d - g['r'] * s) <= RING / 2] = RING_COLORS[role]
    return big, dict(
        role=role,
        ok=True,
        centre_px=[round(g['cx'] - 0.5, 2), round(g['cy'] - 0.5, 2)],
        W=g['W'],
        side=g['side'],
        clipped=g['clipped'],
    )


_LCI = [None]


def libero_crop_inputs_cls():

    if _LCI[0] is None:
        import dataclasses
        from openpi.policies import libero_policy as LP

        @dataclasses.dataclass(frozen=True)
        class LiberoCropInputs(LP.LiberoInputs):
            def __call__(self, data):
                assert 'observation/crop_image' in data, 'mask_crop: observation/crop_image missing'
                out = super().__call__(data)
                c = LP._parse_image(data['observation/crop_image'])
                assert c.dtype == np.uint8 and c.shape == (CROP_OUT, CROP_OUT, 3), (c.dtype, c.shape)
                out['image']['right_wrist_0_rgb'] = c
                out['image_mask']['right_wrist_0_rgb'] = np.True_
                return out

        _LCI[0] = LiberoCropInputs
    return _LCI[0]


def openpi_crop_transform(norm_stats_path, config='pi05_libero'):

    import pi05_data
    from openpi import transforms as T
    from openpi.policies import libero_policy as LP

    steps = list(pi05_data.openpi_transform(norm_stats_path, config).transforms)
    idx = [i for i, s in enumerate(steps) if type(s) is LP.LiberoInputs]
    assert idx == [0], idx
    steps[0] = libero_crop_inputs_cls()(model_type=steps[0].model_type)
    return T.compose(steps)


def crop_policy_patch(policy):

    from openpi import transforms as T
    from openpi.policies import libero_policy as LP

    steps = list(policy._input_transform.transforms)
    idx = [i for i, s in enumerate(steps) if type(s) is LP.LiberoInputs]
    assert len(idx) == 1, idx
    steps[idx[0]] = libero_crop_inputs_cls()(model_type=steps[idx[0]].model_type)
    policy._input_transform = T.compose(steps)
    return dict(step_index=idx[0], n_steps=len(steps), cls='LiberoCropInputs')
