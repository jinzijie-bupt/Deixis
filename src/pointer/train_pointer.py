import argparse, json, math, sys, time
import os
from pathlib import Path
import numpy as np

SP = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.')) / 'spatial'))
sys.path.insert(0, str(SP / 'code'))
import point_utils as PC
import torch

RES = PC.RES
M4B = PC.M4B
PROMPT_PICK = PC.PROMPT
PROMPT_PLACE = 'Instruction: {}\nOutput the point (x, y) where the picked object must be placed, in 0-1000 normalized image coordinates.'
MIX_D = {
    'layout_pick': 0.38,
    'layout_place': 0.07,
    'demo': 0.05,
    'official_spatial': 0.13,
    'official_l90': 0.08,
    'synthetic': 0.10,
    'place_official': 0.04,
    'u3': 0.15,
}
PDD = SP / 'pointer_data_d'
now, sha, to_img, norm, denorm, parse_pt, load, hit = (
    PC.now,
    PC.sha,
    PC.to_img,
    PC.norm,
    PC.denorm,
    PC.parse_pt,
    PC.load,
    PC.hit,
)


def messages(text, role='pick'):
    return [
        {
            'role': 'user',
            'content': [
                {'type': 'image'},
                {'type': 'text', 'text': (PROMPT_PLACE if role == 'place' else PROMPT_PICK).format(text)},
            ],
        }
    ]


class SplitAdamW(PC.MasterAdamW):
    def __init__(self, groups, dev, betas=(0.9, 0.95), eps=1e-8, wd=0.0):
        self.groups = []
        for g in groups:
            ps = [p for p in g['params'] if p.requires_grad]
            self.groups.append(
                dict(
                    lr=g['lr'],
                    base_lr=g['lr'],
                    params=ps,
                    master=[p.detach().to(dev).float() for p in ps],
                    m=[torch.zeros(p.shape, dtype=torch.bfloat16, device=dev) for p in ps],
                    v=[torch.zeros(p.shape, dtype=torch.bfloat16, device=dev) for p in ps],
                )
            )
        self.b1, self.b2, self.eps, self.wd, self.t, self.dev = betas[0], betas[1], eps, wd, 0, dev

    @torch.no_grad()
    def step(self):
        self.t += 1
        c1 = 1 - self.b1**self.t
        c2 = 1 - self.b2**self.t
        for g in self.groups:
            for p, w, m, v in zip(g['params'], g['master'], g['m'], g['v']):
                if p.grad is None:
                    continue
                gr = p.grad.to(self.dev).float()
                mf = m.float().mul_(self.b1).add_(gr, alpha=1 - self.b1)
                vf = v.float().mul_(self.b2).addcmul_(gr, gr, value=1 - self.b2)
                if self.wd:
                    w.mul_(1 - g['lr'] * self.wd)
                w.addcdiv_(mf / c1, (vf / c2).sqrt_().add_(self.eps), value=-g['lr'])
                m.copy_(mf)
                v.copy_(vf)
                p.copy_(w.to(p.device))
                p.grad = None


def load_train():
    C = np.load(Path(os.environ['DEIXIS_BASE']), allow_pickle=True)
    E = np.load(Path(os.environ['DEIXIS_EXTRA']), allow_pickle=True)
    fc = C['frames_png']
    fe = E['frames_png']
    frames = np.concatenate([fc, fe])
    off = len(fc)
    bc = np.array([PC.bucket(k, s) for k, s in zip(C['kind'], C['scene'])])
    D = dict(
        frames=frames,
        f=np.concatenate([C['f'], E['f'] + off]),
        text=np.concatenate([C['text'].astype(str), E['text'].astype(str)]),
        x=np.concatenate([C['x'], E['x']]),
        y=np.concatenate([C['y'], E['y']]),
        role=np.concatenate([np.array(['pick'] * len(C['x'])), E['role'].astype(str)]),
        bucket=np.concatenate([bc, E['bucket'].astype(str)]),
    )
    return D


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'final' / 'config.json').exists():
        print('final exists; refusing to retrain')
        return
    if a.reserve_gib > 0:
        blk = torch.empty(int(a.reserve_gib * 2**30), dtype=torch.uint8, device='cuda')
        del blk
    D = load_train()
    bk = D['bucket']
    pools = {b: np.nonzero(bk == b)[0] for b in MIX_D}
    w = {b: MIX_D[b] for b in MIX_D if len(pools[b])}
    tot = sum(w.values())
    proc, model = load(a.model, train=True)
    proc.tokenizer.padding_side = 'right'
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    vis = [p for n, p in model.named_parameters() if n.startswith('model.visual')]
    oth = [p for n, p in model.named_parameters() if not n.startswith('model.visual')]
    groups = [dict(params=oth, lr=a.lr), dict(params=vis, lr=a.lr * a.vis_lr_mult)]
    opt = SplitAdamW(groups, f'cuda:{a.opt_gpu}', wd=0.0) if a.opt_gpu >= 0 else PC.MasterAdamW(groups, wd=0.0)
    dm = json.loads((Path(os.environ['DEIXIS_MANIFEST'])).read_text())
    meta = dict(
        time_utc=now(),
        args=vars(a),
        code_sha256=sha(__file__),
        base_code_sha256=sha(PC.__file__),
        data=dict(
            base=str(Path(os.environ['DEIXIS_BASE'])),
            base_sha256=dm['base_train']['sha256'],
            extra=str(Path(os.environ['DEIXIS_EXTRA'])),
            extra_sha256=dm['files']['train_extra']['sha256'],
            manifest_sha256=sha(Path(os.environ['DEIXIS_MANIFEST'])),
        ),
        pools={b: int(len(pools[b])) for b in pools},
        mix=w,
        res=RES,
        prompt_pick=PROMPT_PICK,
        prompt_place=PROMPT_PLACE,
        optimizer='SplitAdamW' if a.opt_gpu >= 0 else 'MasterAdamW',
        n_params=sum(p.numel() for p in model.parameters()),
    )
    (out / 'train_meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
    rng = np.random.default_rng(a.seed)
    bnames = list(w)
    bp = np.array([w[b] / tot for b in bnames])
    model.train()
    t0 = time.time()
    logf = open(out / 'metrics.jsonl', 'a')
    for step in range(1, a.steps + 1):
        lr_f = (
            step / a.warmup
            if step <= a.warmup
            else 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup)))
        )
        for g in opt.groups:
            g['lr'] = g['base_lr'] * lr_f
        tl = 0.0
        for _mb in range(a.accum):
            idx = [int(rng.choice(pools[bnames[int(rng.choice(len(bnames), p=bp))]])) for _ in range(a.micro)]
            imgs = [to_img(D['frames'][D['f'][i]]) for i in idx]
            prompts = [
                proc.apply_chat_template(
                    messages(str(D['text'][i]), str(D['role'][i])), tokenize=False, add_generation_prompt=True
                )
                for i in idx
            ]
            full = [p + f'({norm(D["x"][i])}, {norm(D["y"][i])})<|im_end|>' for p, i in zip(prompts, idx)]
            b = proc(text=full, images=imgs, padding=True, return_tensors='pt')
            ids = b['input_ids']
            lab = ids.clone()
            lab[b['attention_mask'] == 0] = -100
            for r in range(ids.shape[0]):
                st = (ids[r] == 151644).nonzero()[-1].item() + 3
                lab[r, :st] = -100
            b = {k: v.cuda() for k, v in b.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**b, labels=lab.cuda()).loss / a.accum
            loss.backward()
            tl += float(loss)
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.groups for p in g['params']], 1.0)
        opt.step()
        if step % 10 == 0 or step == 1:
            r = dict(
                step=step,
                loss=round(tl, 5),
                gnorm=round(float(gn), 3),
                lr=opt.groups[0]['lr'],
                sec=round(time.time() - t0, 1),
                mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
            )
            logf.write(json.dumps(r) + '\n')
            logf.flush()
            print(json.dumps(r), flush=True)
    model.config.use_cache = True
    model.save_pretrained(out / 'final', safe_serialization=True)
    proc.save_pretrained(out / 'final')
    (out / 'final' / 'p2_meta.json').write_text(
        json.dumps(dict(meta, finished_utc=now(), seconds=round(time.time() - t0)), indent=1)
    )
    sums = {p.name: sha(p) for p in sorted((out / 'final').glob('*.safetensors'))}
    (out / 'final' / 'WEIGHTS_SHA256.json').write_text(json.dumps(sums, indent=1))
    print('saved', sums, flush=True)


@torch.no_grad()
def infer(proc, model, imgs, texts, roles=None, max_new=24):
    proc.tokenizer.padding_side = 'left'
    roles = roles or ['pick'] * len(texts)
    prompts = [
        proc.apply_chat_template(messages(t, r), tokenize=False, add_generation_prompt=True)
        for t, r in zip(texts, roles)
    ]
    b = proc(text=prompts, images=imgs, padding=True, return_tensors='pt')
    b = {k: v.cuda() for k, v in b.items()}
    o = model.generate(**b, max_new_tokens=max_new, do_sample=False)
    outs = proc.batch_decode(o[:, b['input_ids'].shape[1] :], skip_special_tokens=True)
    pts = []
    for s in outs:
        p = parse_pt(s)
        pts.append((denorm(p[0]), denorm(p[1])) if p else (np.nan, np.nan))
    return pts, outs


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['train'])
    p.add_argument('--model', default=M4B)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--micro', type=int, default=16)
    p.add_argument('--accum', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--vis_lr_mult', type=float, default=0.2)
    p.add_argument('--bs', type=int, default=32)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--opt_gpu', type=int, default=-1)
    p.add_argument('--reserve_gib', type=float, default=0)
    a = p.parse_args()
    torch.set_num_threads(4)
    train(a)
