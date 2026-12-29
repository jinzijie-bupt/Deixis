import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

H = 10


def load_index(d):
    d = Path(d)
    idx = json.loads((d / 'index.json').read_text())
    eps = idx['episodes'] if isinstance(idx, dict) else idx
    out = []
    for e in eps:
        if not e.get('success', False):
            continue
        sub = e['suite'] if (d / e['suite'] / e['episode']).exists() else 'episodes'
        out.append(dict(e, path=str(d / sub / e['episode'])))
    return out


def episode_actions(z):
    if 'raw_actions' in z.files:
        return z['raw_actions'].astype(np.float32), 'raw_actions'
    if 'scripted_delta_action' in z.files:
        return z['scripted_delta_action'][:-1].astype(np.float32), 'scripted_delta_action'
    raise ValueError('no delta action in npz (xvla_rollout data is not usable for pi0.5 imitation)')


def keep_mask(a, drop_noops):
    keep = np.ones(len(a), bool)
    if drop_noops:
        for t in range(len(a)):
            prev_g = a[t - 1, 6] if t else None
            if np.linalg.norm(a[t, :6]) < 1e-4 and (prev_g is None or a[t, 6] == prev_g):
                keep[t] = False
    return keep


def rot6d_to_axisangle(r6):

    c0 = r6[:3] / np.linalg.norm(r6[:3])
    c1 = r6[3:] - np.dot(c0, r6[3:]) * c0
    c1 /= np.linalg.norm(c1)
    R = np.stack([c0, c1, np.cross(c0, c1)], 1)
    ang = math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-8:
        return np.zeros(3, np.float32)
    if abs(ang - math.pi) < 1e-4:
        w, v = np.linalg.eigh((R + R.T) / 2)
        ax = v[:, np.argmax(w)]
        return (ax * ang).astype(np.float32)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return (ax * ang).astype(np.float32)


def episode_samples(e, drop_noops=True, with_images=True):

    z = np.load(e['path'])
    a, src = episode_actions(z)
    T = len(a)
    keep = keep_mask(a, drop_noops)
    ka = a[keep]
    frames = np.nonzero(keep)[0]
    stride = int(e.get('image_stride', 1))
    assert stride == 1, 'image_stride>1 not supported for pi0.5 imitation'
    ag = z['agentview_rgb'] if with_images else None
    wr = z['wrist_rgb'] if with_images else None
    ee_pos, ee6 = z['ee_pos'], z['ee_rot6d']
    for i, t in enumerate(frames):
        chunk = ka[i : i + H]
        if len(chunk) < H:
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], H - len(chunk), 0)])
        s = dict(
            actions=chunk.astype(np.float32),
            prompt=e['instruction'],
            state=np.concatenate([ee_pos[t], rot6d_to_axisangle(ee6[t]), np.zeros(2, np.float32)]).astype(np.float32),
        )
        if with_images:
            s['image'] = np.ascontiguousarray(ag[t][::-1, ::-1])
            s['wrist_image'] = np.ascontiguousarray(wr[t][::-1, ::-1])
        yield s, src


def to_openpi(s):
    return {
        'observation/image': s['image'],
        'observation/wrist_image': s['wrist_image'],
        'observation/state': s['state'],
        'actions': s['actions'],
        'prompt': s['prompt'],
    }


def openpi_transform(norm_stats_path, config='pi05_libero'):
    from openpi import transforms as T
    from openpi.policies import libero_policy
    from openpi.shared import normalize
    from openpi.training import config as _config

    cfg = _config.get_config(config)
    ns = normalize.deserialize_json(Path(norm_stats_path).read_text())
    steps = [
        libero_policy.LiberoInputs(model_type=cfg.model.model_type),
        T.Normalize(ns, use_quantiles=True),
        *_config.ModelTransformFactory()(cfg.model).inputs,
    ]
    return T.compose(steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['stats', 'check'])
    p.add_argument('--data', required=True)
    p.add_argument('--norm_stats', required=True)
    p.add_argument('--max_eps', type=int, default=0)
    p.add_argument('--keep_noops', action='store_true')
    p.add_argument('--suite', default='libero_object')
    p.add_argument('--out', default='')
    a = p.parse_args()
    official = json.loads(Path(a.norm_stats).read_text())['norm_stats']['actions']
    q01, q99 = np.array(official['q01']), np.array(official['q99'])
    if a.mode == 'check':
        e = [x for x in load_index(a.data.split(',')[0]) if x['suite'] == a.suite][0]
        s, src = next(episode_samples(e, not a.keep_noops))
        out = openpi_transform(a.norm_stats)(to_openpi(s))
        print(
            src,
            {
                k: (np.shape(v), str(np.asarray(v).dtype))
                if not isinstance(v, dict)
                else {kk: np.shape(vv) for kk, vv in v.items()}
                for k, v in out.items()
            },
        )
        print('normalized action[0]', np.round(out['actions'][0][:8], 3))
        return
    res = {}
    for d in a.data.split(','):
        eps = [x for x in load_index(d) if x['suite'] == a.suite]
        if a.max_eps:
            eps = eps[:: max(1, len(eps) // a.max_eps)][: a.max_eps]
        acts, n_raw, n_noop = [], 0, 0
        for e in eps:
            z = np.load(e['path'])
            act, src = episode_actions(z)
            k = keep_mask(act, True)
            n_raw += len(act)
            n_noop += int((~k).sum())
            acts.append(act if a.keep_noops else act[k])
        A = np.concatenate(acts)
        norm = (A - q01) / (q99 - q01 + 1e-6) * 2 - 1
        res[Path(d).name] = dict(
            action_source=src,
            episodes=len(eps),
            frames=n_raw,
            noop_frames=n_noop,
            kept=len(A),
            mean=A.mean(0).tolist(),
            std=A.std(0).tolist(),
            q01=np.quantile(A, 0.01, 0).tolist(),
            q99=np.quantile(A, 0.99, 0).tolist(),
            min=A.min(0).tolist(),
            max=A.max(0).tolist(),
            frac_outside_official_q01_q99=((A < q01) | (A > q99)).mean(0).tolist(),
            normalized_abs_max=np.abs(norm).max(0).tolist(),
            gripper_values=np.unique(A[:, 6]).tolist()[:6],
        )
    res['official_pi05_libero_actions'] = official
    res['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == '__main__':
    main()
