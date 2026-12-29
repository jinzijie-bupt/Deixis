import argparse, io, json, math, os, re, sys, time, hashlib
from pathlib import Path
import numpy as np

import torch

SP = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.')) / 'spatial'))
M4B = 'Qwen/Qwen3-VL-4B-Instruct'
M8B = 'Qwen/Qwen3-VL-8B-Instruct'
RES = 512
PROMPT = 'Instruction: {}\nOutput the point (x, y) on the object to pick up, in 0-1000 normalized image coordinates.'
P0_PROMPT = (
    'The robot receives the instruction: "{}". Locate the single object the robot must pick up. '
    'Output its point coordinates in JSON format.'
)
MIX = {'official_spatial': 0.30, 'official_l90': 0.20, 'synthetic': 0.30, 'u3': 0.20}


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def to_img(png_bytes):
    from PIL import Image

    return Image.open(io.BytesIO(png_bytes)).convert('RGB').resize((RES, RES), Image.BICUBIC)


def norm(x):
    return int(np.clip(round((float(x) + 0.5) / 256.0 * 1000.0), 0, 1000))


def denorm(n):
    return float(n) / 1000.0 * 256.0 - 0.5


def parse_pt(s):
    m = re.search(r'\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)', s) or re.search(
        r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', s
    )
    return (float(m.group(1)), float(m.group(2))) if m else None


def bucket(kind, scene):
    if kind == 'official':
        return 'official_spatial' if scene.startswith('libero_spatial') else 'official_l90'
    return kind


def load(model_path, train=False):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda()
    return proc, model


def messages(text, p0=False):
    return [
        {
            'role': 'user',
            'content': [{'type': 'image'}, {'type': 'text', 'text': (P0_PROMPT if p0 else PROMPT).format(text)}],
        }
    ]


class MasterAdamW:
    def __init__(self, groups, betas=(0.9, 0.95), eps=1e-8, wd=0.0):
        self.groups = []
        for g in groups:
            ps = [p for p in g['params'] if p.requires_grad]
            self.groups.append(
                dict(
                    lr=g['lr'],
                    base_lr=g['lr'],
                    params=ps,
                    master=[p.detach().float().clone() for p in ps],
                    m=[torch.zeros_like(p, dtype=torch.bfloat16) for p in ps],
                    v=[torch.zeros_like(p, dtype=torch.bfloat16) for p in ps],
                )
            )
        self.b1, self.b2, self.eps, self.wd, self.t = betas[0], betas[1], eps, wd, 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        c1 = 1 - self.b1**self.t
        c2 = 1 - self.b2**self.t
        for g in self.groups:
            for p, w, m, v in zip(g['params'], g['master'], g['m'], g['v']):
                if p.grad is None:
                    continue
                gr = p.grad.float()
                mf = m.float().mul_(self.b1).add_(gr, alpha=1 - self.b1)
                vf = v.float().mul_(self.b2).addcmul_(gr, gr, value=1 - self.b2)
                if self.wd:
                    w.mul_(1 - g['lr'] * self.wd)
                w.addcdiv_(mf / c1, (vf / c2).sqrt_().add_(self.eps), value=-g['lr'])
                m.copy_(mf)
                v.copy_(vf)
                p.copy_(w)
                p.grad = None

    def zero_grad(self):
        for g in self.groups:
            for p in g['params']:
                p.grad = None


def backproject(M, x, y, dmm):

    col = 255.0 - x
    row = y
    z = dmm / 1000.0
    Mi = np.linalg.inv(np.asarray(M, np.float64))
    return (Mi @ np.array([col * z, row * z, z, 1.0]))[:3]


def hit(seg, depth, M, x, y):
    if not np.isfinite(x):
        return False, None
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < 256 and 0 <= yi < 256 and seg[yi, xi]:
        return True, 0.0
    xc, yc = int(np.clip(xi, 0, 255)), int(np.clip(yi, 0, 255))
    d = depth[yc, xc]
    if d == 0:
        return False, None
    P = backproject(M, xc, yc, float(d))
    ys, xs = np.nonzero(seg)
    if len(xs) == 0:
        return False, None
    sel = np.linspace(0, len(xs) - 1, min(400, len(xs))).astype(int)
    Q = np.stack([backproject(M, xs[k], ys[k], float(depth[ys[k], xs[k]])) for k in sel])
    dist = float(np.min(np.linalg.norm(Q - P, axis=1)))
    return dist <= 0.02, dist
