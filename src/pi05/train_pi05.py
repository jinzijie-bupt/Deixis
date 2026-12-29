import argparse, dataclasses, fcntl, hashlib, json, math, os, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, Path(str(Path(__file__).resolve().parent))):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
import pi05_cache as BC
import pi05_mask as BC2
import pi05_crop as BC3

FLAG = Path(os.environ.get('DEIXIS_WORK_ROOT', '.')) / 'pause.json'
H = 10


def authorized():
    if not FLAG.exists():
        return True
    try:
        return json.loads(FLAG.read_text())['status'] == 'authorized'
    except Exception:
        return False


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def ledger(**k):
    Path(a.out).mkdir(exist_ok=True, parents=True)
    with open(Path(a.out) / 'events.jsonl', 'a') as f:
        f.write(json.dumps(dict(time_utc=now(), src='train_pi05', **k)) + '\n')


p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['point_module', 'lang'] + list(BC3.MASK_ARMS))
p.add_argument('--out', required=True)
p.add_argument('--weights', default=str(BC.PI05_TORCH))
p.add_argument('--steps', type=int, default=3000)
p.add_argument('--global_bs', type=int, default=32)
p.add_argument('--micro_bs', type=int, default=8)
p.add_argument('--lr', type=float, default=5e-5)
p.add_argument('--warmup_steps', type=int, default=300)
p.add_argument('--min_lr_ratio', type=float, default=0.1)
p.add_argument('--precision', default='fp32m', choices=['fp32m', 'bf16', 'fp32'])
p.add_argument('--save_dtype', default='bf16', choices=['bf16', 'fp32'])
p.add_argument('--save', type=int, default=1)
p.add_argument('--mem_cap_mib', type=float, default=60000)
p.add_argument('--num_workers', type=int, default=6)
p.add_argument('--episode_uses', type=int, default=8)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--log_every', type=int, default=10)
p.add_argument('--dump_first', type=int, default=8, help='write the first N agentview inputs (after marker) as PNG')
p.add_argument(
    '--data_only', type=int, default=0, help='CPU check: build sources, iterate N samples, dump, exit (no GPU)'
)
p.add_argument('--wrist_drop', type=float, default=0.0)
p.add_argument('--wrist_gate', default='none', choices=['none', 'overlap'])
p.add_argument('--reserve_mib', type=float, default=0)
a = p.parse_args()
WD_RNG = [None]
NS = os.path.join(a.weights, 'assets/physical-intelligence/libero/norm_stats.json')


NEED = (
    'agentview_rgb',
    'wrist_rgb',
    'ee_pos',
    'ee_rot6d',
    'raw_actions',
    'scripted_delta_action',
    'image_stride',
    'cam_M',
    'camera_matrix_256',
)


def load_episode(path):
    with np.load(path, allow_pickle=False) as zf:
        return {k: zf[k] for k in NEED if k in zf.files}


def episode_frames(e, z):

    import pi05_data

    if 'raw_actions' in z:
        act = z['raw_actions'].astype(np.float32)
    elif 'scripted_delta_action' in z:
        act = z['scripted_delta_action'][:-1].astype(np.float32)
    else:
        raise ValueError('no delta action stream')
    stride = int(z['image_stride']) if 'image_stride' in z else int(e.get('image_stride', 1))
    n_img = len(z['agentview_rgb'])
    keep = pi05_data.keep_mask(act, True)
    kidx = np.nonzero(keep)[0]
    ka = act[keep]
    out = []
    for i, k in enumerate(kidx):
        if k % stride or k // stride >= n_img:
            continue
        ch = ka[i : i + H]
        if len(ch) < H:
            ch = np.concatenate([ch, np.repeat(ch[-1:], H - len(ch), 0)])
        out.append((int(k), ch.astype(np.float32)))
    return out, stride


def make_raw(e, z, k, stride, chunk, cache, arm, img_tools):
    import pi05_data

    j = k // stride
    ag = np.ascontiguousarray(z['agentview_rgb'][j][::-1, ::-1])
    wr = np.ascontiguousarray(z['wrist_rgb'][j][::-1, ::-1])
    ag_native = ag
    ag = img_tools.convert_to_uint8(img_tools.resize_with_pad(ag, BC.RES, BC.RES))
    wr = img_tools.convert_to_uint8(img_tools.resize_with_pad(wr, BC.RES, BC.RES))
    if a.wrist_drop > 0 and arm in BC3.MASK_ARMS:
        if WD_RNG[0] is None:
            WD_RNG[0] = random.Random(hash((a.seed, os.getpid(), time.time_ns())))
        if WD_RNG[0].random() < a.wrist_drop:
            wr = np.full_like(wr, BC2.GRAY)
    role, uv = None, None
    if arm == 'point_module':
        role, uv = cache.lookup(e['_path'], k)
        ag = BC.draw_marker(ag, uv, role)
    elif arm in BC3.MASK_ARMS:
        pk, pl = cache.both(e['_path'], k)
        ee = BC2.ee_uv(BC2.train_cam(e, z), z['ee_pos'][k])
        ag, _ = BC3.render_view(arm, ag, pk, pl, ee)
        role, uv = 'mask', pk
        if a.wrist_gate == 'overlap':
            wr = gate_wrist(wr, z, k, pk, pl, ee)
        if arm == 'mask_crop':
            crop, ci = crop_for(ag_native, z, k, pk, pl)
    st = np.concatenate(
        [z['ee_pos'][k], pi05_data.rot6d_to_axisangle(z['ee_rot6d'][k]), np.zeros(2, np.float32)]
    ).astype(np.float32)
    raw = {
        'observation/image': ag,
        'observation/wrist_image': wr,
        'observation/state': st,
        'actions': chunk,
        'prompt': BC.FIXED_PROMPT
        if arm == 'point_module'
        else (BC3.policy_prompt(arm, e['instruction']) if arm in BC3.MASK_ARMS else e['instruction']),
    }
    if arm == 'mask_crop':
        raw['observation/crop_image'] = crop
        CROPLOG.append(ci)
    return raw, role, uv is not None


GATE = [0, 0]


def gate_wrist(wr, z, k, pk, pl, ee):

    act = z['raw_actions'] if 'raw_actions' in z else z['scripted_delta_action'][:-1]
    closed = bool(k > 0 and act[min(k - 1, len(act) - 1), -1] > 0)
    tgt, rt = (pl, BC2.R256['place']) if closed else (pk, BC2.R256['pick'])
    if (
        tgt is None
        or not np.all(np.isfinite(tgt))
        or np.linalg.norm(np.asarray(ee) - np.asarray(tgt)) * 256.0 >= BC2.R256['ee'] + rt
    ):
        GATE[0] += 1
        return np.full_like(wr, BC2.GRAY)
    GATE[1] += 1
    return wr


CROPN = {'pick': 0, 'place': 0, 'none': 0}
CROPLOG = []


def crop_for(ag_native, z, k, pk, pl):

    act = z['raw_actions'] if 'raw_actions' in z else z['scripted_delta_action'][:-1]
    closed = bool(k > 0 and act[min(k - 1, len(act) - 1), -1] > 0)
    role, tgt = BC3.crop_target(closed, pk, pl)
    c, ci = BC3.crop_view(ag_native, tgt, role)
    CROPN[role if ci['ok'] else 'none'] += 1
    return c, dict(ci, closed=closed)


def build_sources():
    import xvla_dataset as xd

    specs, initials, want = BC.xvla_primary_specs()
    src = xd.build_sources(specs, initials=xd.parse_initials(initials), seed=0)
    for s in src:
        assert s['episode_list_sha256'] == want[s['spec']], ('episode list differs from xvla_initial', s['spec'])
    return src, specs, initials


def stream_factory(sources, seed, arm):
    import torch
    from torch.utils.data import IterableDataset, get_worker_info

    class Stream(IterableDataset):
        def __iter__(self):
            torch.set_num_threads(1)
            import pi05_data
            from openpi_client import image_tools as IT

            wi = get_worker_info()
            wid = wi.id if wi else 0
            rng = random.Random((seed * 1000003 + wid * 7919) & 0xFFFFFFFF)
            tf = BC3.openpi_crop_transform(NS) if arm == 'mask_crop' else pi05_data.openpi_transform(NS)
            cache = BC.PtrCache() if arm == 'point_module' else (BC2.PtrCache2() if arm in BC3.MASK_ARMS else None)
            cyc = [list(s['entries']) for s in sources]
            for c in cyc:
                rng.shuffle(c)
            pos = [wid * 997 % max(1, len(c)) for c in cyc]
            ws = [s['weight'] for s in sources]
            cur = [None] * len(cyc)
            while True:
                i = rng.choices(range(len(cyc)), weights=ws, k=1)[0]
                if cur[i] is None or cur[i][2] <= 0:
                    e = cyc[i][pos[i] % len(cyc[i])]
                    pos[i] += 1
                    if pos[i] % len(cyc[i]) == 0:
                        rng.shuffle(cyc[i])
                    try:
                        z = load_episode(e['_path'])
                        fr, stride = episode_frames(e, z)
                    except Exception as ex:
                        print('skip episode', e['_path'], repr(ex)[:200], flush=True)
                        continue
                    if not fr:
                        continue
                    cur[i] = [(e, z, stride), fr, a.episode_uses]
                (e, z, stride), fr, _ = cur[i]
                cur[i][2] -= 1
                k, ch = fr[rng.randrange(len(fr))]
                raw, role, has = make_raw(e, z, k, stride, ch, cache, arm, IT)
                d = tf(raw)
                yield dict(
                    image={kk: v.astype(np.uint8) for kk, v in d['image'].items()},
                    image_mask={kk: bool(v) for kk, v in d['image_mask'].items()},
                    state=d['state'].astype(np.float32),
                    tokenized_prompt=d['tokenized_prompt'].astype(np.int64),
                    tokenized_prompt_mask=d['tokenized_prompt_mask'].astype(bool),
                    actions=d['actions'].astype(np.float32),
                    src=i,
                    role=(0 if role is None else {'pick': 1, 'place': 2, 'mask': 3}[role]),
                    has_marker=bool(has),
                    raw_img=raw['observation/image'],
                    raw_crop=raw.get('observation/crop_image', np.zeros((BC.RES, BC.RES, 3), np.uint8)),
                )

    return Stream()


def collate(b):
    import torch

    t = lambda xs: torch.as_tensor(np.stack(xs))
    return dict(
        image={k: t([x['image'][k] for x in b]) for k in b[0]['image']},
        image_mask={k: torch.as_tensor([x['image_mask'][k] for x in b]) for k in b[0]['image_mask']},
        state=t([x['state'] for x in b]),
        tokenized_prompt=t([x['tokenized_prompt'] for x in b]),
        tokenized_prompt_mask=t([x['tokenized_prompt_mask'] for x in b]),
        actions=t([x['actions'] for x in b]),
        src=torch.as_tensor([x['src'] for x in b]),
        role=torch.as_tensor([x['role'] for x in b]),
        has_marker=torch.as_tensor([x['has_marker'] for x in b]),
        raw_img=t([x['raw_img'] for x in b]),
        raw_crop=t([x['raw_crop'] for x in b]),
    )


def dump_imgs(out, imgs, tag):
    from PIL import Image

    d = out / 'first_inputs'
    d.mkdir(exist_ok=True)
    for i, im in enumerate(imgs):
        Image.fromarray(np.asarray(im, np.uint8)).save(d / f'{tag}_{i:02d}.png')


class AdamWbf16:
    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8, wd=1e-10):
        import torch

        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = wd
        self.t = 0
        self.m = [torch.zeros_like(q, dtype=torch.bfloat16) for q in self.params]
        self.v = [torch.zeros_like(q, dtype=torch.bfloat16) for q in self.params]

    def step(self):
        import torch

        self.t += 1
        c1 = 1 - self.b1**self.t
        c2 = 1 - self.b2**self.t
        CH = 1 << 24
        with torch.no_grad():
            for q, m, v in zip(self.params, self.m, self.v):
                if q.grad is None:
                    continue
                qf, gf, mfl, vfl = q.view(-1), q.grad.view(-1), m.view(-1), v.view(-1)
                for s in range(0, qf.numel(), CH):
                    sl = slice(s, s + CH)
                    g = gf[sl].float()
                    mf = mfl[sl].float().mul_(self.b1).add_(g, alpha=1 - self.b1)
                    vf = vfl[sl].float().mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                    mfl[sl].copy_(mf)
                    vfl[sl].copy_(vf)
                    qs = qf[sl]
                    qs.mul_(1 - self.lr * self.wd)
                    qs.addcdiv_(mf.div_(c1), vf.div_(c2).sqrt_().add_(self.eps), value=-self.lr)
                    del g, mf, vf

    def zero_grad(self):
        for q in self.params:
            q.grad = None


def main():
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lk = open(out / 'train.lock', 'a')
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another trainer holds this out dir')
    if (out / 'run_end.json').exists():
        raise SystemExit('run already finished')
    assert authorized(), 'GPU pause flag not authorized'
    import torch

    torch.set_num_threads(4)
    sources, specs, initials = build_sources()
    src_sha = BC.sha(__file__)
    vis = a.arm in BC3.PTR_ARMS
    info = dict(
        arm=a.arm,
        args=vars(a),
        prompt=(BC.FIXED_PROMPT if a.arm == 'point_module' else BC3.prompt_desc(a.arm))
        if vis
        else 'episode instruction verbatim',
        marker=dict(R_PX=BC.R_PX, LINE=BC.LINE, OUTL=BC.OUTL, COLORS=BC.COLORS, res=BC.RES)
        if a.arm == 'point_module'
        else None,
        mask=dict(BC3.mask_config(a.arm), cam_cache=str(BC2.CAM_CACHE), cam_cache_sha256=BC2.CAM_CACHE_SHA)
        if a.arm in BC3.MASK_ARMS
        else None,
        ptr_cache=str(BC.PTR_CACHE) if vis else None,
        ptr_cache_sha256=BC.sha(BC.PTR_CACHE) if vis else None,
        data_specs=specs,
        initials=initials,
        sources=[
            {k: s[k] for k in ('spec', 'weight', 'n_index', 'dropped', 'episode_list_sha256')}
            | {'n_episodes': len(s['entries'])}
            for s in sources
        ],
        code_sha256={
            Path(f).name: BC.sha(f)
            for f in (
                __file__,
                BC.__file__,
                BC2.__file__,
                BC3.__file__,
                str(Path(__file__).resolve().parent / 'pi05_data.py'),
                str(Path(__file__).resolve().parents[1] / 'xvla/xvla_dataset.py'),
            )
        },
        weights=a.weights,
        weights_sha256_file=(Path(a.weights) / 'model.safetensors.sha256').read_text().split()[0]
        if (Path(a.weights) / 'model.safetensors.sha256').exists()
        else None,
        pid=os.getpid(),
        host_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        started_utc=now(),
    )
    (out / 'run_info.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info['sources']), flush=True)
    from torch.utils.data import DataLoader

    nw = 0 if a.data_only else a.num_workers
    loader = DataLoader(
        stream_factory(sources, a.seed, a.arm),
        batch_size=a.micro_bs,
        num_workers=nw,
        collate_fn=collate,
        prefetch_factor=4 if nw else None,
        persistent_workers=bool(nw),
    )
    it = iter(loader)
    if a.data_only:
        n, t0, roles, has, srcs, imgs = 0, time.time(), [], [], [], []
        SLOT, EQ, crops = [], [], []
        while n < a.data_only:
            b = next(it)
            n += len(b['src'])
            roles += b['role'].tolist()
            has += b['has_marker'].tolist()
            srcs += b['src'].tolist()
            imgs += list(b['raw_img'].numpy())
            SLOT += b['image_mask']['right_wrist_0_rgb'].tolist()
            EQ.append(bool((b['image']['right_wrist_0_rgb'] == b['raw_crop']).all()))
            crops += list(b['raw_crop'].numpy())
        dump_imgs(out, imgs[: max(a.dump_first, 0)], a.arm)
        r = dict(
            n=n,
            sec_per_sample=(time.time() - t0) / n,
            role_counts={k: roles.count(v) for k, v in (('none', 0), ('pick', 1), ('place', 2), ('mask', 3))},
            has_marker=float(np.mean(has)),
            src_counts={i: srcs.count(i) for i in range(len(sources))},
            shapes={k: list(v.shape) for k, v in b['image'].items()},
            actions_shape=list(b['actions'].shape),
            tok_len=int(b['tokenized_prompt_mask'][0].sum()),
            wrist_gate_counts=dict(grey=GATE[0], open=GATE[1]),
            actions_abs_max=float(b['actions'][..., :7].abs().max()),
        )
        if a.arm == 'mask_crop':
            L = CROPLOG[: len(crops)]
            r['crop'] = dict(
                counts=dict(CROPN),
                slot_mask_true_frac=float(np.mean(SLOT)),
                slot_equals_crop_all_batches=bool(all(EQ)),
                role_closed_consistent=bool(all((q['role'] == 'place') == q['closed'] for q in L)),
                n_logged=len(L),
                clipped_frac=float(np.mean([bool(q.get('clipped')) for q in L if q['ok']]))
                if any(q['ok'] for q in L)
                else None,
                native_W=sorted({int(q['W']) for q in L if q['ok']}),
                side_px=sorted({int(q['side']) for q in L if q['ok']}),
            )
            for role in ('pick', 'place'):
                sel = [crops[i] for i, q in enumerate(L) if q['role'] == role][:12]
                dump_imgs(out, sel, f'crop_{role}')
        (out / 'data_check.json').write_text(json.dumps(r, indent=1))
        print(json.dumps(r), flush=True)
        return

    g = 0
    dev = torch.device('cuda', g)
    torch.cuda.set_device(dev)
    tot = torch.cuda.get_device_properties(dev).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_mib / tot), dev)
    if a.reserve_mib > 0:
        _r = torch.empty(int(a.reserve_mib * 2**20), dtype=torch.uint8, device=dev)
        del _r
    (out / 'train.pid').write_text(str(os.getpid()))
    ledger(
        event='train_start',
        arm=a.arm,
        out=str(out),
        pid=os.getpid(),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        steps=a.steps,
        precision=a.precision,
        micro_bs=a.micro_bs,
        global_bs=a.global_bs,
        sha256=src_sha,
    )
    import safetensors.torch
    from openpi.models import model as _model
    from openpi.models_pytorch import pi0_pytorch
    from openpi.training import config as _config

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    cfg = _config.get_config('pi05_libero')
    mdt = 'bfloat16' if a.precision == 'bf16' else 'float32'
    model = pi0_pytorch.PI0Pytorch(dataclasses.replace(cfg.model, pytorch_compile_mode=None, dtype=mdt))
    safetensors.torch.load_model(model, os.path.join(a.weights, 'model.safetensors'), strict=False)
    pg = model.paligemma_with_expert
    pg.paligemma.lm_head = torch.nn.Identity()
    pg.gemma_expert.lm_head = torch.nn.Identity()
    model.to(dev)
    model.gradient_checkpointing_enable()
    model.train()
    params = [q for q in model.parameters() if q.requires_grad]
    n_params = sum(q.numel() for q in params)
    if a.precision == 'fp32m':
        opt = AdamWbf16(params, a.lr)
    else:
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10, foreach=False)
    autocast = a.precision in ('fp32m', 'fp32')
    accum = a.global_bs // a.micro_bs
    assert accum * a.micro_bs == a.global_bs

    def lr_at(s):
        if s < a.warmup_steps:
            return a.lr * (s + 1) / a.warmup_steps
        t = (s - a.warmup_steps) / max(1, a.steps - a.warmup_steps)
        return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t)))

    log = (out / 'metrics.jsonl').open('a')
    t_start = time.time()
    tl = time.time()
    acc = []
    tw = 0.0
    dumped = False
    stop = None
    for step in range(a.steps):
        if step % 25 == 0:
            if not authorized():
                stop = 'pause_flag'
                break
            if (out / 'STOP').exists():
                stop = 'stop_file'
                break
        lr = lr_at(step)
        if isinstance(opt, AdamWbf16):
            opt.lr = lr
        else:
            for gg in opt.param_groups:
                gg['lr'] = lr
        for _ in range(accum):
            t0 = time.time()
            b = next(it)
            tw += time.time() - t0
            if not dumped and a.dump_first:
                dump_imgs(out, list(b['raw_img'].numpy())[: a.dump_first], a.arm)
                dumped = True
                if a.arm == 'mask_crop':
                    dump_imgs(out, list(b['raw_crop'].numpy())[: a.dump_first], 'crop')
            obs = _model.Observation.from_dict(
                {
                    k: (
                        {kk: vv.to(dev, non_blocking=True) for kk, vv in v.items()}
                        if isinstance(v, dict)
                        else v.to(dev, non_blocking=True)
                    )
                    for k, v in b.items()
                    if k not in ('actions', 'src', 'role', 'has_marker', 'raw_img', 'raw_crop')
                }
            )
            act = b['actions'].to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=autocast):
                loss = model(obs, act).float().mean() / accum
            loss.backward()
            acc.append(float(loss.detach()) * accum)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        opt.zero_grad() if isinstance(opt, AdamWbf16) else opt.zero_grad(set_to_none=True)
        if (step + 1) % a.log_every == 0 or step < 3:
            torch.cuda.synchronize()
            k = a.log_every if (step + 1) % a.log_every == 0 else 1
            r = dict(
                step=step + 1,
                loss=float(np.mean(acc)),
                grad_norm=gn,
                lr=lr,
                sec_per_step=(time.time() - tl) / k,
                data_wait_s=tw / k,
                max_alloc_mib=torch.cuda.max_memory_allocated(dev) / 2**20,
                max_reserved_mib=torch.cuda.max_memory_reserved(dev) / 2**20,
                elapsed_min=(time.time() - t_start) / 60,
                time_utc=now(),
            )
            log.write(json.dumps(r) + '\n')
            log.flush()
            print(json.dumps(r), flush=True)
            acc = []
            tl = time.time()
            tw = 0.0
    end = dict(
        step=step + 1 if stop is None else step,
        stop_reason=stop,
        n_trainable_params=n_params,
        minutes=(time.time() - t_start) / 60,
        max_reserved_mib=torch.cuda.max_memory_reserved(dev) / 2**20,
        finished_utc=now(),
    )
    if stop is None and a.save:
        from safetensors import safe_open
        from safetensors.torch import save_file
        import shutil

        sd = {n: q.detach() for n, q in model.named_parameters()}
        dt = torch.bfloat16 if a.save_dtype == 'bf16' else torch.float32
        src = safe_open(os.path.join(a.weights, 'model.safetensors'), 'pt')
        emb = [k for k in sd if k.endswith('embed_tokens.weight') and 'gemma_expert' not in k]
        assert len(emb) == 1
        outd = {}
        for k in src.keys():
            if k in sd:
                outd[k] = sd[k].to('cpu', dt).contiguous()
            elif k == 'paligemma_with_expert.paligemma.lm_head.weight':
                outd[k] = sd[emb[0]].to('cpu', dt).contiguous()
            else:
                outd[k] = src.get_tensor(k).to(dt).contiguous()
        unused = sorted(set(sd) - set(outd) - set(emb))
        assert not unused, unused[:5]
        fd = out / 'final.tmp'
        fd.mkdir(exist_ok=True)
        save_file(outd, str(fd / 'model.safetensors'))
        shutil.copytree(os.path.join(a.weights, 'assets'), fd / 'assets', dirs_exist_ok=True)
        shutil.copy(os.path.join(a.weights, 'config.json'), fd / 'config.json')
        (fd / 'BPI_CONFIG.json').write_text(
            json.dumps(
                dict(
                    arm=a.arm,
                    prompt=info['prompt'],
                    marker=info['marker'],
                    mask=info['mask'],
                    trainer_sha256=src_sha,
                    crop=(BC3.CROP_CONFIG if a.arm == 'mask_crop' else None),
                    common_v5_sha256=BC.sha(BC3.__file__),
                    common_sha256=BC.sha(BC.__file__),
                    common_v2_sha256=BC.sha(BC2.__file__),
                    common_v3_sha256=BC.sha(BC3.__file__),
                    steps=end['step'],
                    save_dtype=a.save_dtype,
                ),
                indent=1,
            )
        )
        (fd / 'model.safetensors.sha256').write_text(BC.sha(fd / 'model.safetensors') + '  model.safetensors\n')
        fd.rename(out / 'final')
        end['final_sha256'] = (out / 'final' / 'model.safetensors.sha256').read_text().split()[0]
    (out / 'run_end.json').write_text(json.dumps(end, indent=1))
    ledger(
        event='train_end',
        arm=a.arm,
        out=str(out),
        **{k: end[k] for k in ('step', 'stop_reason', 'minutes', 'max_reserved_mib')},
    )
    os._exit(0)


if __name__ == '__main__':
    main()
