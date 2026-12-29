import json, os, random, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


EXACT = os.environ.get('RESUME_EXACT') == '1'
_PENDING_RNG = {}
if EXACT:
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def peek(out):
    f = Path(out) / 'resume' / 'info.json'
    return int(json.loads(f.read_text())['step']) if f.exists() and (Path(out) / 'resume' / 'state.pt').exists() else 0


def stream_seed(seed, resume_step):
    return seed if (not resume_step or EXACT) else seed + 104729 * int(resume_step)


def _cfgs():
    from torch.distributed.fsdp import StateDictType, FullStateDictConfig, FullOptimStateDictConfig

    return (
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False),
    )


def save(model, optim, step, out, dev, extra=None):
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    assert (not dist.is_initialized()) or dist.get_world_size() == 1, 'resume supports a single process only'
    t0 = time.time()
    sdt, mcfg, ocfg = _cfgs()
    with FSDP.state_dict_type(model, sdt, mcfg, ocfg):
        msd = model.state_dict()
        osd = FSDP.optim_state_dict(model, optim)
    st = dict(
        model=msd,
        optim=osd,
        step=int(step),
        rng=dict(
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(dev),
            numpy=np.random.get_state(),
            python=random.getstate(),
        ),
        extra=extra or {},
    )
    d = Path(out) / 'resume'
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / 'state.pt.tmp'
    torch.save(st, tmp)
    os.replace(tmp, d / 'state.pt')
    info = dict(step=int(step), time=time.time(), save_seconds=time.time() - t0, **(extra or {}))
    (d / 'info.json.tmp').write_text(json.dumps(info))
    os.replace(d / 'info.json.tmp', d / 'info.json')
    print(json.dumps({'resume_util_saved': int(step), 'seconds': round(time.time() - t0, 1)}), flush=True)


def restore_rng(dev):
    r = _PENDING_RNG.pop('rng')
    torch.set_rng_state(r['torch'])
    torch.cuda.set_rng_state(r['cuda'], dev)
    np.random.set_state(r['numpy'])
    random.setstate(r['python'])


def load(model, optim, out, dev, defer_rng=False):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    st = torch.load(Path(out) / 'resume' / 'state.pt', map_location='cpu', weights_only=False)
    sdt, mcfg, ocfg = _cfgs()
    with FSDP.state_dict_type(model, sdt, mcfg, ocfg):
        model.load_state_dict(st['model'])
        optim.load_state_dict(FSDP.optim_state_dict_to_load(model, optim, st['optim']))
    _PENDING_RNG['rng'] = st['rng']
    if not defer_rng:
        restore_rng(dev)
    with open(Path(out) / 'resume' / 'resumes.jsonl', 'a') as f:
        f.write(json.dumps(dict(step=st['step'], time=time.time())) + '\n')
    print(json.dumps({'resume_utild_from_step': st['step']}), flush=True)
    return int(st['step'])


def window_low(margin_s):
    if os.environ.get('RESUME_TEST_FORCE_STOP') == '1':
        return True
    return False


def window_exit(out, step):
    import torch.distributed as dist

    (Path(out) / 'WINDOW_STOP.json').write_text(
        json.dumps(dict(step=int(step), time=time.time(), reason='stop request'))
    )
    print(json.dumps({'window_stop_at_step': int(step)}), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()
    sys.exit(3)


def cleanup(out):

    p = Path(out) / 'resume' / 'state.pt'
    if p.exists() and (Path(out) / 'final').exists():
        p.unlink()
    w = Path(out) / 'WINDOW_STOP.json'
    if w.exists():
        w.rename(Path(out) / 'WINDOW_STOP.last.json')
