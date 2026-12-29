from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

S = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.'))))
DEFAULT = dict(
    version='reference_frame',
    crop_frac=64 / 256,
    mask_frac=28 / 256,
    act_frame='tgt_rel',
    uv_token='none',
    z0=None,
    grey=127,
)


CLASS_Z = dict(
    alphabet_soup=0.0381,
    cream_cheese=0.0089,
    salad_dressing=0.0915,
    bbq_sauce=0.0535,
    ketchup=0.0891,
    tomato_sauce=0.0381,
    butter=0.0087,
    milk=0.0628,
    chocolate_pudding=0.0137,
    orange_juice=0.0628,
)


def class_z(obj_name):

    n = obj_name[:-2] if obj_name[-2:] == '_1' else obj_name
    return CLASS_Z[n]


def approach_warp(prop, act, k, kc, delta):

    prop = prop.copy()
    act = act.copy()
    w = lambda t: max(0.0, 1.0 - t / float(kc))
    prop[:2] += delta * w(k)
    for i in range(len(act)):
        act[i, :2] += delta * w(k + 1 + i)
    return prop, act


def make_config(**kw):
    c = dict(DEFAULT)
    c.update({k: v for k, v in kw.items() if v is not None})
    assert c['act_frame'] in ('abs', 'tgt_rel') and c['uv_token'] in ('abs', 'none')
    return c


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
        [[M[0, 0] - col * M[2, 0], M[0, 1] - col * M[2, 1]], [M[1, 0] - row * M[2, 0], M[1, 1] - row * M[2, 1]]]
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
    side = max(8, int(round(cfg['crop_frac'] * W)))
    half = side / 2.0
    cx, cy = float(uv[0]) * W, float(uv[1]) * H
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    out = np.full((side, side, 3), cfg['grey'], np.uint8)
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(W, x0 + side), min(H, y0 + side)
    if xs1 > xs0 and ys1 > ys0:
        out[ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0] = img[ys0:ys1, xs0:xs1]
    r = cfg['mask_frac'] * W
    if r > 0:
        yy, xx = np.mgrid[0:side, 0:side]
        far = (xx + x0 + 0.5 - cx) ** 2 + (yy + y0 + 0.5 - cy) ** 2 > r * r
        out[far] = cfg['grey']
    return out


def origin(uv, grip_closed, cfg, M, z0=None):

    if cfg['act_frame'] == 'abs' or grip_closed:
        return np.zeros(3)
    o = backproject(uv, M, cfg['z0'] if z0 is None else z0)
    o[2] = 0.0
    return o


def to_frame(prop, act, o):

    prop = prop.copy()
    act = act.copy()
    prop[:3] -= o
    act[:, :3] -= o
    return prop, act


CENTRE = (0.5, 0.5)


def u1_pointer_tokens(model, Fmap, uv_cond, cfg):

    import torch

    B = Fmap.shape[0]
    Fn = model.point_module.v_norm(Fmap)
    c = torch.tensor(CENTRE, dtype=torch.float32, device=Fmap.device).expand(B, 2)
    q = model.gt_heat(c)
    zfeat = (q.to(Fn.dtype)[..., None] * Fn).sum(1)
    uv_tok = uv_cond.float() if cfg['uv_token'] == 'abs' else c
    return model.tokens(uv_tok, zfeat)


class PointInputs:
    def __init__(self, cfg, processor, M=None):
        import sys

        sys.path.insert(0, str(S / 'code'))
        import xvla_point_module_data as XB

        self.cfg = cfg
        self.proc = processor
        self.M = np.asarray(M if M is not None else XB.Policy().M, np.float64)

    def raw(self, main, wrist, instruction):
        import torch

        ids = self.proc.encode_language([instruction])
        return dict(_main=main, _wrist=np.ascontiguousarray(wrist), input_ids=ids['input_ids'].cuda())

    def build(self, inputs, uvs, grip_closed=False, z0=None):

        import torch
        from PIL import Image

        imgs, masks, props, origins = [], [], [], []
        prop0 = inputs['proprio'][0].float().cpu().numpy()
        for uv in uvs:
            cr = crop(inputs['_main'], uv, self.cfg)
            enc = self.proc.encode_image([Image.fromarray(cr), Image.fromarray(inputs['_wrist'])])
            imgs.append(enc['image_input'][0])
            masks.append(enc['image_mask'][0])
            o = origin(uv, grip_closed, self.cfg, self.M, z0)
            origins.append(o)
            p = prop0.copy()
            p[:3] -= o
            props.append(torch.from_numpy(p))
        B = len(uvs)
        return dict(
            input_ids=inputs['input_ids'].expand(B, -1).contiguous(),
            image_input=torch.stack(imgs).cuda(),
            image_mask=torch.stack(masks).cuda(),
            proprio=torch.stack(props).cuda(),
            domain_id=inputs['domain_id'].expand(B).contiguous(),
        ), np.stack(origins)

    def encode_batch(self, model, inputs, uvs, grip_closed=False, z0=None):
        import torch

        inp, origins = self.build(inputs, uvs, grip_closed, z0)
        enc, Fmap, img_tok = model.encode(model.fuse_ids(inp['input_ids']), inp['image_input'], inp['image_mask'])
        toks = u1_pointer_tokens(
            model, Fmap, torch.tensor(np.asarray(uvs), dtype=torch.float32, device='cuda'), self.cfg
        )
        return inp, enc, toks, origins
