from __future__ import annotations

import bisect, glob, hashlib, json, math, os, random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

MODEL_DIR = str(Path(os.environ.get('DEIXIS_CKPT_ROOT', '.')) / 'xvla_libero')
NUM_ACTIONS = 30
DOMAIN_ID = 3
TEST_INITIALS = set(range(40, 50))
POS_SCALE, ROT_SCALE = 0.05, 0.5


def rot6d_to_mat(r6: np.ndarray) -> np.ndarray:

    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-12)
    v = a2 - np.sum(b1 * a2, -1, keepdims=True) * b1
    b2 = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-1)


def mat_to_rot6d(m: np.ndarray) -> np.ndarray:
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def axisangle_to_mat(aa: np.ndarray) -> np.ndarray:

    aa = np.asarray(aa, np.float64)
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = np.where(th > 1e-12, aa / np.maximum(th, 1e-12), 0.0)
    K = np.zeros(aa.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


DELTA_KEYS = ('scripted_delta_action', 'raw_actions', 'delta_actions', 'delta_action', 'actions')


def build_trajectory(z, entry: dict, label_source: str = 'auto'):

    pos = np.asarray(z['ee_pos'], np.float64)
    r6 = np.asarray(z['ee_rot6d'], np.float64)
    grip = (np.asarray(z['gripper'], np.float64) > 0).astype(np.float64)
    keys = set(z.files)
    src = label_source
    if src == 'auto':
        if 'env_actions' in keys:
            src = 'absolute'
        elif any(k in keys for k in DELTA_KEYS):
            src = 'delta'
        else:
            src = 'state'
    if src == 'absolute':
        a = np.asarray(z['env_actions'], np.float64)
        M = min(len(a), int(entry.get('steps', len(a))))
        a = a[:M]
        tgt = np.concatenate([a[:, :3], mat_to_rot6d(axisangle_to_mat(a[:, 3:6])), (a[:, 6:7] > 0)], -1)
    elif src == 'delta':
        key = next(k for k in DELTA_KEYS if k in keys)
        a = np.clip(np.asarray(z[key], np.float64), -1.0, 1.0)

        M = min(len(a), len(pos), int(entry.get('steps', len(pos) - 1)))
        R = rot6d_to_mat(r6[:M])
        gp = pos[:M] + POS_SCALE * a[:M, :3]
        gR = axisangle_to_mat(ROT_SCALE * a[:M, 3:6]) @ R
        tgt = np.concatenate([gp, mat_to_rot6d(gR), (a[:M, 6:7] > 0)], -1)
    elif src == 'state':
        M = len(pos) - 1
        tgt = np.concatenate([pos[1:], r6[1:], grip[:M, None]], -1)
    else:
        raise ValueError(label_source)
    s0 = np.concatenate([pos[0], r6[0], grip[:1]])[None]
    return np.concatenate([s0, tgt], 0), src


def interp_rows(S: np.ndarray, q: np.ndarray) -> np.ndarray:

    q = np.clip(q, 0, len(S) - 1)
    i0 = np.floor(q).astype(int)
    i1 = np.minimum(i0 + 1, len(S) - 1)
    w = (q - i0)[:, None]
    return S[i0] * (1 - w) + S[i1] * w


def make_chunk(S: np.ndarray, k: int, num_actions: int = NUM_ACTIONS):

    M = len(S) - 1
    q = np.linspace(k, min(k + num_actions, M), num_actions + 1)
    rows = interp_rows(S, q)
    prop = np.zeros(20, np.float32)
    prop[:10] = rows[0]
    act = np.zeros((num_actions, 20), np.float32)
    act[:, :10] = rows[1:]
    static = bool(np.abs(rows[1] - rows[0]).max() < 1e-5)
    return prop, act, static


def load_index(root: Path) -> List[dict]:
    f = root / 'index.json'
    if f.exists():
        d = json.loads(f.read_text())
        entries = d['episodes'] if isinstance(d, dict) else d
    else:
        entries = []
        for s in (
            sorted(root.glob('*/summary.json')) + sorted(root.glob('_meta/*/*.json')) + sorted(root.glob('meta/*.json'))
        ):
            try:
                e = json.loads(s.read_text())
            except Exception:
                continue
            if isinstance(e, dict):
                entries.append(e)
    out = []
    for e in entries:
        fn = next((e[k] for k in ('episode_file', 'episode', 'file', 'npz', 'path') if k in e and e[k]), None)
        if fn is None:
            continue
        path = Path(fn) if os.path.isabs(fn) else root / fn
        if not path.exists():
            for alt in ([root / e['suite'] / fn] if e.get('suite') else []) + [root / 'episodes' / fn]:
                if alt.exists():
                    path = alt
                    break
        if not path.exists():
            continue
        e = dict(e)
        e['_path'] = str(path)
        out.append(e)
    return out


def parse_filter(spec: str):

    k, v = spec.split('=', 1)
    return k, set(v.split('|'))


def norm_val(x):
    if isinstance(x, bool):
        return 'true' if x else 'false'
    return str(x)


def load_combos(spec: Optional[str]):

    if not spec:
        return None
    path, _, keys = spec.partition(':')
    d = json.loads(Path(path).read_text())
    pairs = []
    if keys:
        for k in keys.split('+'):
            pairs += d[k]
    else:
        pairs = d
    return {(int(a), int(b)) for a, b in pairs}


def select_entries(entries, filters=(), combos=None, require_success=True, initials=None, limit=None, seed=0):
    sel, dropped = [], {'test_initial': 0, 'filter': 0, 'combo': 0, 'failure': 0, 'initial': 0}
    for e in entries:
        ini = e.get('initial')
        if ini is not None and int(ini) in TEST_INITIALS:
            dropped['test_initial'] += 1
            continue
        if initials is not None and ini is not None and int(ini) not in initials:
            dropped['initial'] += 1
            continue
        if require_success and not e.get('success', e.get('target_success', False)):
            dropped['failure'] += 1
            continue
        if any(norm_val(e.get(k)) not in vs for k, vs in filters):
            dropped['filter'] += 1
            continue
        if combos is not None:
            tt = e.get('target_task', e.get('target'))
            if tt is None or (int(e['source_task']), int(tt)) not in combos:
                dropped['combo'] += 1
                continue
        sel.append(e)
    sel.sort(key=lambda e: e['_path'])
    if limit is not None and limit < len(sel):
        rng = random.Random(seed)
        rng.shuffle(sel)
        sel = sorted(sel[:limit], key=lambda e: e['_path'])
    return sel, dropped


def parse_initials(spec: Optional[str]):
    if not spec:
        return None
    out = set()
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out |= set(range(int(a), int(b or a) + 1))
    assert not (out & TEST_INITIALS), 'initials 40-49 are test'
    return out


class Episode:
    def __init__(self, entry: dict, label_source='auto', min_future=10, load_images=True):
        self.entry = entry
        with np.load(entry['_path'], allow_pickle=False) as z:
            self.S, self.label_source = build_trajectory(z, entry, label_source)
            stride = int(z['image_stride']) if 'image_stride' in z.files else int(entry.get('image_stride', 1))
            if load_images:
                self.main = z['agentview_rgb']
                self.wrist = z['wrist_rgb']
                n_img = len(self.main)
            else:
                n_img = int(z['agentview_rgb'].shape[0]) if 'agentview_rgb' in z.files else 0
        self.stride = stride
        M = len(self.S) - 1
        last = M - min_future
        self.frames = [k for k in range(0, last + 1) if k % stride == 0 and k // stride < n_img]
        self.instruction = entry['instruction']

    def sample(self, k: int):
        prop, act, static = make_chunk(self.S, k)
        return prop, act, static


class ImageCodec:
    def __init__(self, model_dir=MODEL_DIR, color_jitter=0.2):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        self.jitter = None
        if color_jitter and color_jitter > 0:
            from torchvision import transforms

            self.jitter = transforms.ColorJitter(
                brightness=color_jitter, contrast=color_jitter, saturation=color_jitter, hue=0.0
            )

    def __call__(self, main_raw: np.ndarray, wrist_raw: np.ndarray, train=True):
        from PIL import Image

        main = Image.fromarray(np.flip(np.flip(main_raw, 0), 1).copy())
        wrist = Image.fromarray(np.ascontiguousarray(wrist_raw))
        if train and self.jitter is not None:
            main, wrist = self.jitter(main), self.jitter(wrist)
        enc = self.processor.encode_image([main, wrist])
        return enc['image_input'][0], enc['image_mask'][0]


def make_sample(ep: Episode, k: int, codec: ImageCodec, train=True):
    prop, act, static = ep.sample(k)
    img, mask = codec(ep.main[k // ep.stride], ep.wrist[k // ep.stride], train=train)
    return {
        'image_input': img,
        'image_mask': mask,
        'proprio': torch.from_numpy(prop),
        'action': torch.from_numpy(act),
        'domain_id': torch.tensor(DOMAIN_ID, dtype=torch.long),
        'language_instruction': ep.instruction,
    }, static


class SourceSpec:
    def __init__(
        self, root, weight=1.0, limit=None, filters=(), combos=None, max_steps=None, episodes=None, episodes_file=None
    ):
        self.root = Path(root)
        self.weight = float(weight)
        self.limit = limit
        self.filters = list(filters)
        self.combos = combos
        self.max_steps = max_steps
        self.episodes = episodes
        self.episodes_file = episodes_file

    @staticmethod
    def parse(s: str) -> 'SourceSpec':

        head, *opts = s.split('#')
        parts = head.split('@')
        filters, combos, max_steps, episodes, ef = [], None, None, None, None
        for o in opts:
            if o.startswith('combos='):
                combos = load_combos(o[len('combos=') :])
            elif o.startswith('max_steps='):
                max_steps = int(o[len('max_steps=') :])
            elif o.startswith('episodes='):
                ef = o[len('episodes=') :]
                episodes = set(json.loads(Path(ef).read_text())['episodes'])
            else:
                filters.append(parse_filter(o))
        return SourceSpec(
            parts[0],
            float(parts[1]) if len(parts) > 1 and parts[1] else 1.0,
            int(parts[2]) if len(parts) > 2 and parts[2] else None,
            filters,
            combos,
            max_steps,
            episodes,
            ef,
        )


def build_sources(specs: Sequence[str], filters=(), combos=None, require_success=True, initials=None, seed=0):
    sources = []
    for s in specs:
        sp = SourceSpec.parse(s)
        entries = load_index(sp.root)
        cmb = combos if sp.combos is None else (sp.combos if combos is None else combos & sp.combos)
        if sp.max_steps is not None:
            n0 = len(entries)
            entries = [e for e in entries if int(e.get('steps', 0)) <= sp.max_steps]
        sel, dropped = select_entries(
            entries, list(filters) + sp.filters, cmb, require_success, initials, sp.limit, seed
        )
        if sp.max_steps is not None:
            dropped['max_steps'] = n0 - len(entries)
        if sp.episodes is not None:
            n1 = len(sel)
            sel = [e for e in sel if e.get('id') in sp.episodes]
            dropped['not_in_episodes_manifest'] = n1 - len(sel)
            got = {e.get('id') for e in sel}
            assert got == sp.episodes and len(sel) == len(sp.episodes), (
                f'episodes manifest {sp.episodes_file}: {len(sp.episodes - got)} listed ids not eligible / duplicate ids'
            )
        sources.append(
            {
                'root': str(sp.root),
                'spec': s,
                'weight': sp.weight,
                'entries': sel,
                'n_index': len(entries),
                'dropped': dropped,
                'n_combos': len({(e.get('source_task'), e.get('target_task')) for e in sel}),
                'episode_list_sha256': hashlib.sha256(chr(10).join(e['_path'] for e in sel).encode()).hexdigest(),
            }
        )
    return sources


class MixtureStream(IterableDataset):
    def __init__(
        self,
        sources,
        rank=0,
        world=1,
        seed=0,
        pool=4,
        uses_per_frame=0.5,
        label_source='auto',
        color_jitter=0.2,
        model_dir=MODEL_DIR,
    ):
        self.sources = [s for s in sources if s['entries'] and s['weight'] > 0]
        assert self.sources, 'no training episodes selected'
        self.rank, self.world, self.seed, self.pool = rank, world, seed, pool
        self.uses_per_frame, self.label_source = uses_per_frame, label_source
        self.color_jitter, self.model_dir = color_jitter, model_dir

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = random.Random(self.seed * 1000003 + self.rank * 1009 + wid)
        codec = ImageCodec(self.model_dir, self.color_jitter)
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
                    ep = Episode(next_entry(i), self.label_source)
                except Exception as exc:
                    print(f'[xvla_dataset] skip episode: {exc!r}', flush=True)
                    continue
                if ep.frames:
                    pool.append([ep, max(1, int(math.ceil(len(ep.frames) * self.uses_per_frame)))])
            j = rng.randrange(len(pool))
            ep, budget = pool[j]
            k = rng.choice(ep.frames)
            sample, static = make_sample(ep, k, codec, train=True)
            pool[j][1] -= 1
            if pool[j][1] <= 0:
                pool.pop(j)
            if static:
                continue
            yield sample


def collate(batch):
    out = {
        k: torch.stack([b[k] for b in batch]) for k in ('image_input', 'image_mask', 'proprio', 'action', 'domain_id')
    }
    out['language_instruction'] = [b['language_instruction'] for b in batch]
    return out


class SyntheticStream(IterableDataset):
    def __iter__(self):
        g = torch.Generator().manual_seed(0)
        while True:
            prop = torch.zeros(20)
            prop[:3] = torch.tensor([-0.1, 0.0, 0.25])
            prop[3:9] = torch.tensor([1.0, 0, 0, 0, -1, 0])
            act = prop[None].repeat(NUM_ACTIONS, 1) + 0.01 * torch.randn(NUM_ACTIONS, 20, generator=g)
            act[:, 10:] = 0
            act[:, 9] = (torch.rand(1, generator=g) > 0.5).float()
            img = torch.randn(3, 3, 224, 224, generator=g)
            img[2] = 0
            yield {
                'image_input': img,
                'image_mask': torch.tensor([True, True, False]),
                'proprio': prop,
                'action': act,
                'domain_id': torch.tensor(DOMAIN_ID),
                'language_instruction': 'pick up the ketchup and place it in the basket',
            }


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(description='Inspect the sample pipeline on a common-format dataset (CPU only).')
    p.add_argument('--data', action='append', required=True)
    p.add_argument('--label_source', default='auto')
    p.add_argument('--n', type=int, default=3)
    a = p.parse_args()
    srcs = build_sources(a.data, require_success=False)
    for s in srcs:
        print(json.dumps({k: v for k, v in s.items() if k != 'entries'}))
        for e in s['entries'][: a.n]:
            ep = Episode(e, a.label_source)
            k = ep.frames[len(ep.frames) // 2]
            prop, act, static = ep.sample(k)
            st = Episode(e, 'state')
            ps, as_, _ = st.sample(k)
            print(
                json.dumps(
                    {
                        'file': e['_path'],
                        'label_source': ep.label_source,
                        'n_frames': len(ep.frames),
                        'k': k,
                        'proprio': np.round(prop[:10], 4).tolist(),
                        'act0': np.round(act[0, :10], 4).tolist(),
                        'act_last': np.round(act[-1, :10], 4).tolist(),
                        'target_vs_state_pos_mm_mean': float(
                            np.linalg.norm(act[:, :3] - as_[:, :3], axis=-1).mean() * 1000
                        ),
                    }
                )
            )
