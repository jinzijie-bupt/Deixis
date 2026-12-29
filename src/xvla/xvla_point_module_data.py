from __future__ import annotations

import json, math, random, sys
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

ROOT = Path(str(Path(os.environ.get('DEIXIS_PROJECT_ROOT', '.'))))
R = ROOT / 'runs'
B = R / 'geometry'
CODE = R / 'code'
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'u2'))
import xvla_dataset as xd

CAMERA_JSON = Path(os.environ.get('DEIXIS_CAMERA_JSON', 'CAMERA_JSON.json'))
CF_AUDIT = Path(os.environ.get('DEIXIS_CF_AUDIT', 'CF_AUDIT.json'))
PROBE_PROTOCOL = Path(os.environ.get('DEIXIS_PROBE_PROTOCOL', 'PROBE_PROTOCOL.json'))
NATIVE_SLOT5 = {(3, 8), (4, 3), (6, 5), (7, 1), (9, 6)}
KMAX = 8
SLOTS = 'ABCDEF'
QUERY_TEMPLATE = 'pick up the {} and place it in the basket'


class Policy:
    def __init__(self):
        import leak_audit

        G = leak_audit.geometry()
        self.tol = float(leak_audit.TOL)
        self.slot_xy = {k: np.asarray(v, float) for k, v in G['slot_xy'].items()}
        self.obj_of_task = {int(t): o for t, o in G['obj'].items()}
        self.task_of_obj = {o: t for t, o in self.obj_of_task.items()}
        self.held = {tuple(map(int, c)) for c in G['held']}
        HELD_PLACEMENTS = sorted(self.held - NATIVE_SLOT5)
        assert len(HELD_PLACEMENTS) == 20
        self.HELD_PLACEMENTS = set(HELD_PLACEMENTS)
        self.held_placements_place = {}
        for pl, pairs in G['HP'].items():
            for p in pairs:
                if p in self.HELD_PLACEMENTS:
                    self.held_placements_place[pl] = p
        assert len(self.held_placements_place) == 20
        prot = json.loads(PROBE_PROTOCOL.read_text())['HELD_PLACEMENTS']
        assert {tuple(p) for p in prot['pairs']} == self.HELD_PLACEMENTS
        assert {tuple(k.split('@')) for k in prot['placements']} == set(self.held_placements_place), (
            'HELD_PLACEMENTS placements differ from probe protocol'
        )
        self.all25_place = set(G['HP'])
        cf = json.loads(CF_AUDIT.read_text())
        self.cf = {tuple(map(int, v['combo_scene_word'])) for v in cf['cf_object_split1'].values()}
        assert len(self.cf) == 10
        cam = json.loads(CAMERA_JSON.read_text())
        self.M = np.asarray(cam['camera_matrix_256'], np.float64)
        self.obj_off = {k: np.asarray(v['mean_off'], np.float64) for k, v in cam['object_offsets'].items()}
        self.phrases = [self.obj_of_task[t][:-2].replace('_', ' ') for t in range(10)]
        self.queries = [QUERY_TEMPLATE.format(p) for p in self.phrases]

    def slot_code(self, xy):
        for i, k in enumerate(SLOTS):
            c = self.slot_xy[k]
            if abs(xy[0] - c[0]) <= self.tol and abs(xy[1] - c[1]) <= self.tol:
                return i
        return 6

    def reasons(self, s, task, slot_code):
        r = []
        if (s, task) in self.held:
            r.append('excluded_combo')
        if (s, task) in self.cf:
            r.append('cf_pair')
        if slot_code < 6 and (self.obj_of_task[task], SLOTS[slot_code]) in self.held_placements_place:
            r.append('HELD_PLACEMENTS_placement')
        return r

    def project(self, P):

        P = np.asarray(P, np.float64)
        h = np.concatenate([P, np.ones(P.shape[:-1] + (1,))], -1) @ self.M.T
        col = h[..., 0] / h[..., 2]
        row = h[..., 1] / h[..., 2]
        x256 = 255.0 - col
        y256 = row
        x224 = (x256 + 0.5) * 224.0 / 256.0 - 0.5
        y224 = (y256 + 0.5) * 224.0 / 256.0 - 0.5
        u = (x224 + 0.5) / 224.0
        v = (y224 + 0.5) / 224.0
        inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1) & (h[..., 2] > 0)
        return np.stack([u, v], -1), inside


def episode_labels(pol: Policy, P, names, s, target_task):

    T, K = P.shape[:2]
    assert K <= KMAX, K
    uv = np.zeros((T, KMAX, 2), np.float32)
    task = -np.ones((T, KMAX), np.int64)
    slot = -np.ones((T, KMAX), np.int64)
    legal = np.zeros((T, KMAX), bool)
    inside = np.zeros((T, KMAX), bool)
    rmask = np.zeros((T, KMAX, 3), bool)
    tgt = -1
    for j, n in enumerate(names):
        if n.startswith('basket') or n not in pol.task_of_obj:
            continue
        t = pol.task_of_obj[n]
        if t == target_task:
            tgt = j
        Pc = P[:, j] + pol.obj_off.get(n, 0.0)
        uvj, ins = pol.project(Pc)
        uv[:, j] = uvj
        inside[:, j] = ins
        task[:, j] = t
        for k in range(T):
            sc = pol.slot_code(P[k, j, :2])
            slot[k, j] = sc
            rs = pol.reasons(s, t, sc)
            rmask[k, j] = ['excluded_combo' in rs, 'cf_pair' in rs, 'HELD_PLACEMENTS_placement' in rs]
            legal[k, j] = (not rs) and bool(ins[k])
    assert tgt >= 0, ('target object not in episode', target_task, names)
    return dict(uv=uv, task=task, slot=slot, legal=legal, inside=inside, reasons=rmask, tgt=tgt)


def load_positions(path):
    with np.load(path, allow_pickle=False) as z:
        key = 'object_pos' if 'object_pos' in z.files else 'object_positions'
        return np.asarray(z[key], np.float64), [str(v) for v in z['object_names']]


def entry_target_task(e):
    return int(e.get('target_task', e.get('target', e.get('source_task'))))


class PointEpisode(xd.Episode):
    def __init__(self, entry, pol: Policy, label_source='auto'):
        super().__init__(entry, label_source)
        P, names = load_positions(entry['_path'])
        self.lab = episode_labels(pol, P, names, int(entry['source_task']), entry_target_task(entry))
        self.scene = int(entry['source_task'])


def label_tensors(ep: PointEpisode, k: int, pol: Policy):
    L = ep.lab
    kk = min(k, len(L['uv']) - 1)
    leg = L['legal'][kk].copy()

    for j in np.nonzero(leg)[0]:
        assert not pol.reasons(ep.scene, int(L['task'][kk, j]), int(L['slot'][kk, j])), 'illegal pointer supervision'
    t = L['tgt']
    return {
        'ptr_uv': torch.from_numpy(L['uv'][kk]),
        'ptr_task': torch.from_numpy(L['task'][kk]),
        'ptr_legal': torch.from_numpy(leg),
        'ptr_tgt': torch.tensor(t, dtype=torch.long),
        'ptr_tgt_legal': torch.tensor(bool(leg[t])),
        'ptr_tgt_uv': torch.from_numpy(L['uv'][kk, t]),
        'ptr_tgt_inside': torch.tensor(bool(L['inside'][kk, t])),
        'ptr_slot': torch.from_numpy(L['slot'][kk]),
        'scene': torch.tensor(ep.scene, dtype=torch.long),
    }


class PointMixtureStream(xd.MixtureStream):
    def __init__(self, sources, pol: Policy, *args, **kw):
        super().__init__(sources, *args, **kw)
        self.pol = pol

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = random.Random(self.seed * 1000003 + self.rank * 1009 + wid)
        codec = xd.ImageCodec(self.model_dir, self.color_jitter)
        ws = [s['weight'] for s in self.sources]
        orders = [[] for _ in self.sources]
        pools = [[] for _ in self.sources]

        def next_entry(i):
            if not orders[i]:
                o = list(range(len(self.sources[i]['entries'])))
                rng.shuffle(o)
                orders[i] = o
            return self.sources[i]['entries'][orders[i].pop()]

        while True:
            i = rng.choices(range(len(self.sources)), weights=ws, k=1)[0]
            pool = pools[i]
            while len(pool) < self.pool:
                try:
                    ep = PointEpisode(next_entry(i), self.pol, self.label_source)
                except Exception as exc:
                    if isinstance(exc, AssertionError) and 'illegal' in str(exc):
                        raise
                    print(f'[xvla_point_module_data] skip episode: {exc!r}', flush=True)
                    continue
                if ep.frames:
                    pool.append([ep, max(1, int(math.ceil(len(ep.frames) * self.uses_per_frame)))])
            j = rng.randrange(len(pool))
            ep, budget = pool[j]
            k = rng.choice(ep.frames)
            sample, static = xd.make_sample(ep, k, codec, train=True)
            pool[j][1] -= 1
            if pool[j][1] <= 0:
                pool.pop(j)
            if static:
                continue
            sample.update(label_tensors(ep, k, self.pol))
            yield sample


LABEL_KEYS = (
    'ptr_uv',
    'ptr_task',
    'ptr_legal',
    'ptr_tgt',
    'ptr_tgt_legal',
    'ptr_tgt_uv',
    'ptr_tgt_inside',
    'ptr_slot',
    'scene',
)


def collate(batch):
    out = xd.collate(batch)
    if all(k in batch[0] for k in LABEL_KEYS):
        for k in LABEL_KEYS:
            out[k] = torch.stack([b[k] for b in batch])
    return out


# LIBERO-Object targets in task order.
OBJECTS = (
    'alphabet soup',
    'cream cheese',
    'salad dressing',
    'bbq sauce',
    'ketchup',
    'tomato sauce',
    'butter',
    'milk',
    'chocolate pudding',
    'orange juice',
)


def query_texts():
    return [QUERY_TEMPLATE.format(name) for name in OBJECTS]
