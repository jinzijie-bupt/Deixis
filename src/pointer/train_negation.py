import argparse, hashlib, json, sys, time
import os
from pathlib import Path
import numpy as np

SP = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.')) / 'spatial'))
P = SP / 'negation_pointer'
sys.path.insert(0, str(SP / 'code_v2'))
sys.path.insert(0, str(SP / 'code'))
import train_pointer as PD
import torch

ARGS = None
FREEZE = Path(os.environ['DEIXIS_SHARDS'])
DROPS = Path(os.environ.get('DEIXIS_DROPS', 'frame_exclusions.json'))
MIX_D = dict(PD.MIX_D)
MIX_E = {**{k: round(0.82 * v, 6) for k, v in MIX_D.items()}, 'neg_pick': 0.12, 'neg_contrast': 0.04, 'neg_place': 0.02}
assert abs(sum(MIX_E.values()) - 1.0) < 1e-6, sum(MIX_E.values())
TRAIN_SHARDS = [Path(os.environ['DEIXIS_NEGATION']) / f'train_w0{k}.npz' for k in (1, 2, 3, 4)]
_load_train_d = PD.load_train
INFO = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_train_e():
    F = json.loads(FREEZE.read_text())['files']
    for f in TRAIN_SHARDS:
        assert sha(f) == F[f'train/{f.name}']['sha256'], ('frozen shard changed', f)
    D = _load_train_d()
    fr, ff, tx, xs, ys, ro, bu = [D['frames']], [D['f']], [D['text']], [D['x']], [D['y']], [D['role']], [D['bucket']]
    off = len(D['frames'])
    n_neg = {}
    for f in TRAIN_SHARDS:
        z = np.load(f, allow_pickle=True)
        fr.append(z['frames_png'])
        ff.append(z['f'] + off)
        off += len(z['frames_png'])
        tx.append(z['text'].astype(str))
        xs.append(z['x'])
        ys.append(z['y'])
        ro.append(z['role'].astype(str))
        bu.append(z['bucket'].astype(str))
        for b in z['bucket'].astype(str):
            n_neg[b] = n_neg.get(b, 0) + 1
    D = dict(
        frames=np.concatenate(fr),
        f=np.concatenate(ff),
        text=np.concatenate(tx),
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        role=np.concatenate(ro),
        bucket=np.concatenate(bu).astype(object),
    )
    n_drop_rows = 0
    n_drop_frames = 0
    drop_sha = None
    if DROPS.exists():
        drop_sha = sha(DROPS)
        H = {d['frame_png_sha256'] for d in json.loads(DROPS.read_text())['drops'] if d.get('frame_png_sha256')}
        bad = np.array([hashlib.sha256(bytes(b)).hexdigest() in H for b in D['frames']])
        n_drop_frames = int(bad.sum())
        m = bad[D['f']]
        n_drop_rows = int(m.sum())
        D['bucket'][m] = 'dropped'
    D['bucket'] = D['bucket'].astype(str)
    INFO.update(
        negation_pointer_shards={f.name: sha(f) for f in TRAIN_SHARDS},
        negation_pointer_rows_by_bucket=n_neg,
        freeze_sha256=sha(FREEZE),
        drop_manifest=str(DROPS) if drop_sha else None,
        drop_manifest_sha256=drop_sha,
        dropped_frames=n_drop_frames,
        dropped_rows=n_drop_rows,
        n_frames_total=int(len(D['frames'])),
        n_rows_total=int(len(D['x'])),
    )
    (Path(ARGS.out) / 'negation_original_TRAIN_DATA.json').write_text(
        json.dumps(
            dict(INFO, time_utc=PD.now(), mix=MIX_E, code_sha256=sha(__file__), train_pointer_sha256=sha(PD.__file__)),
            indent=1,
        )
    )
    return D
