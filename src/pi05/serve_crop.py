import argparse, hashlib, json, logging, os, threading, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--config', default='pi05_libero')
p.add_argument('--checkpoint', required=True)
p.add_argument('--port', type=int, required=True)
p.add_argument('--out', required=True)
p.add_argument('--max_seconds', type=int, default=4 * 3600)
p.add_argument('--stop_file', default='')
p.add_argument('--warmup', action='store_true', help='run one dummy LIBERO inference before reporting ready')
p.add_argument(
    '--no_compile', action='store_true', help='PyTorch path: disable torch.compile(max-autotune) of sample_actions'
)
a = p.parse_args()
logging.basicConfig(level=logging.INFO, force=True)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def watchdog():
    t0 = time.time()
    while True:
        time.sleep(15)
        reason = None
        if time.time() - t0 > a.max_seconds:
            reason = 'max_seconds'
        elif a.stop_file and os.path.exists(a.stop_file):
            reason = 'stop_file'
        if reason:
            (out / 'server_exit.json').write_text(json.dumps(dict(reason=reason, t=time.time())))
            os._exit(0)


threading.Thread(target=watchdog, daemon=True).start()

import numpy as np
from openpi.policies import policy_config as _policy_config
from openpi.policies import libero_policy
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

t = time.time()
if os.path.exists(os.path.join(a.checkpoint, 'model.safetensors')):
    import torch

    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.25')), 0)
cfg = _config.get_config(a.config)
if a.no_compile:
    import dataclasses

    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
policy = _policy_config.create_trained_policy(cfg, a.checkpoint)
import sys

import pi05_crop as BC5

_bc = json.loads((Path(a.checkpoint) / 'BPI_CONFIG.json').read_text())
assert _bc['arm'] == 'mask_crop', ('crop server: not a mask_crop checkpoint', _bc['arm'])
CROP_PATCH = BC5.crop_policy_patch(policy)
load_s = time.time() - t
model = policy._model
if policy._is_pytorch_model:
    named = {n: int(v.numel()) for n, v in model.named_parameters()}
    total = sum(named.values())
    uniq = sum({v.data_ptr(): v.numel() for v in model.parameters()}.values())
else:
    from flax import nnx
    import jax

    st = nnx.state(model, nnx.Param)
    named = {jax.tree_util.keystr(k): int(np.prod(v.shape)) for k, v in jax.tree_util.tree_flatten_with_path(st)[0]}
    total = uniq = sum(named.values())
groups = {}
for n, c in named.items():
    key = (
        'action_expert(llm *_1)'
        if ('_1' in n and 'llm' in n) or 'gemma_expert' in n
        else (
            'siglip(img)'
            if 'img' in n or 'vision' in n
            else ('paligemma_llm' if 'llm' in n or 'language_model' in n else 'other(projections/time_mlp)')
        )
    )
    groups[key] = groups.get(key, 0) + c
if a.warmup:
    ex = libero_policy.make_libero_example()
    ex['prompt'] = 'pick up the ketchup and place it in the basket'
    ex['observation/crop_image'] = np.random.randint(256, size=(224, 224, 3), dtype=np.uint8)
    try:
        policy.infer(libero_policy.make_libero_example())
        raise SystemExit('crop server accepted a request without observation/crop_image')
    except AssertionError:
        pass
    for _ in range(2):
        r = policy.infer(ex)
    assert r['actions'].shape[-1] == 7, r['actions'].shape
ns = Path(a.checkpoint) / 'assets' / 'physical-intelligence' / 'libero' / 'norm_stats.json'
ready = dict(
    config=a.config,
    checkpoint=a.checkpoint,
    is_pytorch=bool(policy._is_pytorch_model),
    load_seconds=load_s,
    param_count_total=int(total),
    param_count_unique_storage=int(uniq),
    param_groups=groups,
    action_horizon=cfg.model.action_horizon,
    norm_stats_sha256=hashlib.sha256(ns.read_bytes()).hexdigest() if ns.exists() else None,
    pid=os.getpid(),
    port=a.port,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    crop_slot=True,
    crop_patch=CROP_PATCH,
    bpi_arm=_bc['arm'],
    common_v5_sha256=hashlib.sha256(Path(BC5.__file__).read_bytes()).hexdigest(),
    env={
        k: os.environ.get(k)
        for k in [
            'XLA_PYTHON_CLIENT_PREALLOCATE',
            'XLA_PYTHON_CLIENT_MEM_FRACTION',
            'CUDA_VISIBLE_DEVICES',
            'OPENPI_DATA_HOME',
        ]
    },
)
(out / 'server_ready.json').write_text(json.dumps(ready, indent=1))
logging.info('ready %s', json.dumps(ready)[:400])
server = websocket_policy_server.WebsocketPolicyServer(
    policy=policy, host='localhost', port=a.port, metadata=policy.metadata
)
server.serve_forever()
