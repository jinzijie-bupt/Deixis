import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.'))))
sys.path.insert(0, str(S / 'code'))
sys.path.insert(0, str(S / 'u1' / 'code'))
sys.path.insert(0, str(HERE))
import policy_common as SC
import reference_frame as U

LIBERO90 = Path('libero90')
Z0 = 0.0458114250759321


def _merge_z0(parts):
    z = {}
    for p in parts:
        for k, v in p.get('z0', {}).items():
            z[k] = z.get(k, 0) + v
    return z


def warp_summary(parts):

    c = {}
    for p in parts:
        for k, v in p['c'].items():
            c[k] = c.get(k, 0) + v
    R = np.array([r for p in parts for r in p['rows']], np.float64).reshape(-1, 8)
    o = dict(counters=c, n_open_rows=int(len(R)))
    if not len(R):
        return o
    for nm, m in (('obj', R[:, 0] == 0), ('l90', R[:, 0] == 1)):
        X = R[m]
        if not len(X):
            continue
        ap = X[:, 1] == 1
        d = X[:, 2]
        s = dict(
            n_open=int(len(X)),
            warp_applied_frac=round(float(ap.mean()), 4),
            far30_frac=round(float((d >= 0.30).mean()), 4),
            far25_frac=round(float((d >= 0.25).mean()), 4),
            dist_p50=round(float(np.median(d)), 4),
            dist_p90=round(float(np.quantile(d, 0.9)), 4),
        )
        if ap.sum() > 2:
            W = X[ap]
            s['r_mean'] = round(float(W[:, 3].mean()), 4)
            s['D_mean'] = round(float(W[:, 4].mean()), 2)
            cs = W[:, 5]
            ok = cs >= 0
            if ok.sum() > 2 and np.std(W[ok, 3]) > 0 and np.std(cs[ok]) > 0:
                s['corr_close_step_vs_r'] = round(float(np.corrcoef(W[ok, 3], cs[ok])[0, 1]), 4)
            s['close_step_by_r'] = {
                f'{lo:.2f}-{hi:.2f}': dict(
                    n=int(((W[:, 3] >= lo) & (W[:, 3] < hi) & ok).sum()),
                    p50=float(np.median(cs[(W[:, 3] >= lo) & (W[:, 3] < hi) & ok]))
                    if ((W[:, 3] >= lo) & (W[:, 3] < hi) & ok).any()
                    else None,
                )
                for lo, hi in ((0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.25))
            }
        un = X[~ap]
        cs0 = un[:, 5]
        if len(un):
            s['close_step_unwarped_p50'] = float(np.median(cs0[cs0 >= 0])) if (cs0 >= 0).any() else None

        cic = X[:, 7] == 1
        if cic.any():
            s['close_in_chunk_dist_p50_p90'] = [
                round(float(np.median(d[cic])), 4),
                round(float(np.quantile(d[cic], 0.9)), 4),
            ]

        stc = X[:, 5] - X[:, 6]
        okk = (X[:, 5] >= 0) & (X[:, 6] >= 0)
        if okk.sum() > 10:
            ra = np.argsort(np.argsort(d[okk]))
            rb = np.argsort(np.argsort(stc[okk]))
            s['spearman_dist_vs_steps_to_close'] = round(float(np.corrcoef(ra, rb)[0, 1]), 4)
        o[nm] = s
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--u1', type=int, default=0, help='condition the policy on points')
    p.add_argument('--u2', type=int, default=0, help='add LIBERO-90 data')
    p.add_argument('--crop_frac', type=float, default=None)
    p.add_argument('--mask_frac', type=float, default=None)
    p.add_argument('--act_frame', default=None)
    p.add_argument('--uv_token', default=None)
    p.add_argument(
        '--u2_weight', type=float, default=0.5, help='mixture weight of the LIBERO-90 source (Object = 1 - w)'
    )
    p.add_argument('--u2_jitter_cells', type=float, default=0.5)
    p.add_argument(
        '--u2_spec_extra', default='', help='extra #opts for the LIBERO-90 source (e.g. #episodes=MANIFEST for dryrun)'
    )
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--out', default=None)
    p.add_argument('--dry_run', type=int, default=0)
    p.add_argument(
        '--class_plane',
        type=int,
        default=0,
        help='Object frames back-project on their class plane (reference_frame.CLASS_Z)',
    )
    p.add_argument('--warp_p', type=float, default=0.0, help='probability of the approach warp on an open-phase sample')
    p.add_argument('--warp_rmax', type=float, default=0.12, help='warp radius ~ U(0, rmax) m, outward (target -> EE)')
    p.add_argument(
        '--wrist_drop_warp', type=int, default=0, help='grey wrist image on warped samples with |w(k)| >= 2 cm'
    )
    p.add_argument('--u2_root', default=None, help='LIBERO-90 data root')
    p.add_argument(
        '--base_off',
        type=int,
        default=0,
        help='instruction baseline (point_module off, no pointer) + the LIBERO-90 data; requires --u1 0',
    )
    p.add_argument(
        '--warp_mode',
        default='u8',
        choices=['u8', 'u8b'],
        help='u8 = approach warp (close time unchanged); u8b = speed adjustment',
    )
    p.add_argument(
        '--v_demo', type=float, default=None, help='net approach speed of the Object demos (m / step), fixed at launch'
    )
    p.add_argument(
        '--warp_open_dup',
        type=int,
        default=1,
        help='open-phase frames (k < first close) appear N times in the frame list',
    )
    p.add_argument('--ext_cache_path', default=None, help='cached ExtPointer predictions on the Object frames')
    p.add_argument(
        '--ptr_cache',
        required=True,
        help='S: own-pointer cache npz (+ .json manifest with index {abs path: [off, n, stride]})',
    )
    p.add_argument('--depth_z', type=int, default=1)
    p.add_argument('--depth_sidecar', default=str(S / 'spatial/data/depth_sidecar'))
    p.add_argument(
        '--s_data', action='append', default=[], help='S: extra source root@weight (spatial / relational replays)'
    )
    p.add_argument('--obj_weight', type=float, default=None)
    p.add_argument('--u9_p', type=float, default=0.0)
    p.add_argument('--u9_audit', type=int, default=0)
    p.add_argument(
        '--place_frame',
        type=int,
        default=0,
        help='W: closed-gripper frames in the place frame (needs a cache with uvp)',
    )
    a, extra = p.parse_known_args()
    global LIBERO90
    if a.u2_root:
        LIBERO90 = Path(a.u2_root)
    out = Path(a.out or (S / 'train_u' / f'{a.arm}_s{a.seed}'))
    out.mkdir(parents=True, exist_ok=True)
    assert not (a.base_off and a.u1), 'base_off has no pointer path'
    argv = SC.train_args(a.base_off, a.seed, out)
    EXTC = Path(a.ext_cache_path) if a.ext_cache_path else Path(a.ptr_cache)

    def setv(name, val):
        if name in argv:
            argv[argv.index(name) + 1] = str(val)
        else:
            argv.extend([name, str(val)])

    setv('--out', out)
    setv('--steps', a.steps)
    if a.u1:
        setv('--lam_ptr', 0.0)
    obj_w = 1.0 - a.u2_weight if a.u2 else 1.0
    di = argv.index('--data')
    assert '@1.0#' in argv[di + 1], argv[di + 1]
    if a.u2:
        argv[di + 1] = argv[di + 1].replace('@1.0#', f'@{obj_w}#', 1)
        assert (LIBERO90 / 'index.json').exists(), 'missing LIBERO-90 index.json'
        argv.extend(['--data', f'{LIBERO90}@{a.u2_weight}{a.u2_spec_extra}'])
    if a.obj_weight is not None:
        argv[di + 1] = argv[di + 1].replace(f'@{obj_w}#', f'@{a.obj_weight}#', 1)
        assert f'@{a.obj_weight}#' in argv[di + 1]
    for sd in a.s_data:
        argv.extend(['--data', sd])
    argv += extra
    cfg = U.make_config(crop_frac=a.crop_frac, mask_frac=a.mask_frac, act_frame=a.act_frame, uv_token=a.uv_token, z0=Z0)
    if not a.u1:
        cfg = dict(cfg, act_frame='abs', uv_token='abs', crop_frac=None, mask_frac=None)
    cfg.update(
        u1=bool(a.u1), u2=bool(a.u2), u2_jitter_cells=a.u2_jitter_cells, base_off=bool(a.base_off), ext_cache=str(EXTC)
    )
    if a.u2_root and not a.u1:
        assert (
            a.base_off
            and not a.class_plane
            and a.warp_p == 0
            and not a.place_frame
            and a.u9_p == 0
            and not a.depth_z
            and a.warp_mode == 'u8'
        ), (
            '--u2_root without --u1 only for the no-pointer recipe (--base_off 1; no warp / class plane / place frame / U9 / depth_z)'
        )
        cfg.update(
            class_plane=False,
            class_z=None,
            warp_p=0.0,
            warp_rmax=a.warp_rmax,
            wrist_drop_warp=False,
            u2_root=str(LIBERO90),
            noptr_u2_root_data_only=True,
        )
    elif a.class_plane or a.warp_p > 0 or a.u2_root:
        assert a.u1, 'these options need --u1 1'
        cfg.update(
            class_plane=bool(a.class_plane),
            class_z=U.CLASS_Z if a.class_plane else None,
            warp_p=a.warp_p,
            warp_rmax=a.warp_rmax,
            wrist_drop_warp=bool(a.wrist_drop_warp),
            u2_root=str(LIBERO90),
        )
    if a.warp_mode == 'u8b':
        assert a.u1 and a.warp_p > 0 and a.v_demo and a.v_demo > 0, 'u8b needs --u1 1, --warp_p > 0 and --v_demo'
    cfg.update(warp_mode=a.warp_mode, v_demo=a.v_demo, warp_open_dup=a.warp_open_dup)

    import torch
    import xvla_point_module as XBM
    import xvla_point_module_data as XB
    import xvla_dataset as xd

    tr = SC.CODE / 'xvla_train_point_module.py'
    XB.Policy = SC.TrainedPolicy
    POL = SC.TrainedPolicy()
    PC = Path(a.ptr_cache)
    man = json.loads(PC.with_suffix('.json').read_text())
    assert SC.sha(PC) == man['sha256'], 'pointer cache sha'
    with np.load(PC) as z:
        UVC = z['uv']
        UVP = z['uvp'] if 'uvp' in z.files else None
    assert not a.place_frame or UVP is not None, '--place_frame needs a base_pointer cache (uvp)'
    INDEX = man['index']
    cfg.update(
        ext_cache=str(PC),
        ptr_cache=str(PC),
        ptr_cache_sha256=man['sha256'],
        ptr_model=man.get('model'),
        depth_z=bool(a.depth_z),
        u9_p=a.u9_p,
        place_frame=bool(a.place_frame),
        ptr_cache_roles=('pick', 'place') if UVP is not None else ('pick',),
    )
    SCNT = dict(nan_prev=0, nan_gt=0, depth_ok=0, depth_fallback=0, u9=0, u9_grey=0)
    import sys as _sys

    _sys.path.insert(0, str(S / 'spatial/code'))
    import pointer_data as PDV

    G = 14
    sig = a.u2_jitter_cells / G

    def is_sp(entry):
        path = Path(entry['_path']).resolve()
        return any(path.is_relative_to(Path(spec.split('@')[0]).resolve()) for spec in a.s_data)

    def place_uv(ep, k):

        off, n, stride = INDEX[ep.entry['_path']][:3]
        j = min(k // stride, n - 1)
        for jj in range(j, -1, -1):
            v = UVP[off + jj]
            if np.isfinite(v).all():
                if jj != j:
                    SCNT['place_prev'] = SCNT.get('place_prev', 0) + 1
                else:
                    SCNT['place_ok'] = SCNT.get('place_ok', 0) + 1
                return np.clip(v.astype(np.float64), 0.0, 1.0)
        SCNT['place_fallback_pick'] = SCNT.get('place_fallback_pick', 0) + 1
        return cond_uv(ep, k)

    def is_u2(entry):
        return entry.get('suite') == 'libero_90' and not is_sp(entry)

    def gt_uv(ep, k):
        if hasattr(ep, 'u2_uv'):
            return ep.u2_uv[min(k, len(ep.u2_uv) - 1)]
        return np.asarray(ep.lab['uv'][min(k, len(ep.lab['uv']) - 1), ep.lab['tgt']], np.float64)

    def cond_uv(ep, k):
        off, n, stride = INDEX[ep.entry['_path']][:3]
        j = min(k // stride, n - 1)
        for jj in range(j, -1, -1):
            v = UVC[off + jj]
            if np.isfinite(v).all():
                if jj != j:
                    SCNT['nan_prev'] += 1
                return np.clip(v.astype(np.float64), 0.0, 1.0)
        SCNT['nan_gt'] += 1
        return np.clip(np.asarray(gt_uv(ep, k), np.float64), 0.0, 1.0)

    def _depth(ep):
        if getattr(ep, '_dep', None) is None:
            if is_sp(ep.entry):
                with np.load(ep.entry['_path']) as z:
                    ep._dep = (z['depth_mm'], int(z['depth_stride']) if 'depth_stride' in z.files else 1)
            else:
                rel = ep.entry.get('path') or ep.entry['episode']
                ds = 'libero_replay_v0' if not is_u2(ep.entry) else 'libero90_u2_v1_cf6'
                f = Path(a.depth_sidecar) / ds / rel
                if f.exists():
                    with np.load(f) as z:
                        ep._dep = (z['depth_mm'], int(z['stride']))
                else:
                    ep._dep = (None, 1)
        return ep._dep

    def z0_at(ep, k, uv):
        if not a.depth_z:
            return ep.z0
        D, st = _depth(ep)
        if D is not None:
            x = float(uv[0]) * 256 - 0.5
            y = float(uv[1]) * 256 - 0.5
            col, row_raw = int(np.clip(round(255 - x), 1, 254)), int(np.clip(round(255 - y), 1, 254))
            win = D[min(k // st, len(D) - 1), row_raw - 1 : row_raw + 2, col - 1 : col + 2].astype(np.float64)
            win = win[win > 0]
            if len(win):
                P = np.linalg.inv(ep.M) @ np.array(
                    [(255 - x) * np.median(win) / 1000, y * np.median(win) / 1000, np.median(win) / 1000, 1.0]
                )
                SCNT['depth_ok'] += 1
                if len(SCNT.setdefault('dz', [])) < 3000:
                    SCNT['dz'].append(
                        (int(is_sp(ep.entry)) * 2 + int(is_u2(ep.entry)), round(float(P[2]) - float(ep.z0), 4))
                    )
                return float(P[2])
        SCNT['depth_fallback'] += 1
        return ep.z0

    BaseEp = XB.PointEpisode

    def _kc(ep):
        if getattr(ep, '_kc', None) is None:
            cl = np.nonzero(ep.S[:, 9] > 0.5)[0]
            ep._kc = int(cl[0]) if len(cl) else -1
        return ep._kc

    class UEpisode(BaseEp):
        def __init__(self, entry, pol, label_source='auto'):
            if is_sp(entry):
                xd.Episode.__init__(self, entry, label_source)
                with np.load(entry['_path'], allow_pickle=False) as z:
                    nm = [str(v) for v in z['object_names']]
                    P = np.asarray(z['object_pos'], np.float64)
                    self.M = np.asarray(z['cam_M'], np.float64)
                if entry['suite'] == 'libero_gen':
                    ref = entry['referent']
                elif entry['suite'] == 'libero_spatial':
                    ref = PDV.goal_referent(PDV.LIB / 'libero_spatial' / f"{entry['task_name']}.bddl")
                else:
                    lift = [
                        (
                            (
                                int(np.argmax(P[:, i, 2] - P[0, i, 2] > 0.03))
                                if (P[:, i, 2] - P[0, i, 2] > 0.03).any()
                                else 10**6
                            ),
                            n,
                        )
                        for i, n in enumerate(nm)
                        if PDV.noun(n) == 'black bowl'
                    ]
                    ref = min(lift)[1]
                ri = nm.index(ref)
                h_ = np.concatenate([P[:, ri], np.ones((len(P), 1))], 1) @ self.M.T
                col = h_[:, 0] / h_[:, 2]
                row = h_[:, 1] / h_[:, 2]
                self.u2_uv = np.stack([(255.0 - col + 0.5) / 256.0, (row + 0.5) / 256.0], 1)
                ins = (self.u2_uv >= 0).all(1) & (self.u2_uv < 1).all(1)
                self.z0 = float(P[0, ri, 2])
                self.ref = ref
                T = len(self.u2_uv)
                K = XB.KMAX
                uv = np.zeros((T, K, 2), np.float32)
                uv[:, 0] = self.u2_uv
                self.lab = dict(
                    uv=uv,
                    task=-np.ones((T, K), np.int64),
                    slot=np.full((T, K), 6, np.int64),
                    legal=np.zeros((T, K), bool),
                    inside=np.concatenate([ins[:, None], np.zeros((T, K - 1), bool)], 1),
                    reasons=np.zeros((T, K, 3), bool),
                    tgt=0,
                )
                self.scene = {'libero_spatial': 200, 'libero_gen': 400}.get(entry['suite'], 300) + int(
                    entry['source_task']
                )
                self._dup_open()
                return
            if not is_u2(entry):
                super().__init__(entry, pol, label_source)
                self.M = POL.M
                self.z0 = U.class_z(POL.obj_of_task[int(entry['source_task'])])
                self._dup_open()
                return
            xd.Episode.__init__(self, entry, label_source)
            with np.load(entry['_path'], allow_pickle=False) as z:
                self.u2_uv = np.asarray(z['tgt_uv'], np.float64)
                ins = np.asarray(z['tgt_inside'], bool)
                self.M = np.asarray(z['camera_matrix_256'], np.float64)
                tname = str(z['target_object'])
                nm = [str(v) for v in z['object_names']]
                self.z0 = float(z['object_pos'][0, nm.index(tname), 2] + POL.obj_off.get(tname, np.zeros(3))[2])
            T = len(self.u2_uv)
            K = XB.KMAX
            uv = np.zeros((T, K, 2), np.float32)
            uv[:, 0] = self.u2_uv
            task = -np.ones((T, K), np.int64)
            task[:, 0] = POL.task_of_obj.get(tname, -1)
            inside = np.zeros((T, K), bool)
            inside[:, 0] = ins
            self.lab = dict(
                uv=uv,
                task=task,
                slot=np.full((T, K), 6, np.int64),
                legal=np.zeros((T, K), bool),
                inside=inside,
                reasons=np.zeros((T, K, 3), bool),
                tgt=0,
            )
            self.scene = int(entry['source_task'])
            self._dup_open()

        def _dup_open(self):
            if a.warp_open_dup > 1:
                kc = _kc(self)
                if kc > 0:
                    self.frames = list(self.frames) + [f for f in self.frames if f < kc] * (a.warp_open_dup - 1)

    XB.PointEpisode = UEpisode

    orig_lt = XB.label_tensors

    def label_tensors(ep, k, pol):
        kb = getattr(ep, '_u_base', None)
        ep._u_base = None
        if kb is not None and kb[0] == k:
            k = kb[1]
        d = orig_lt(ep, k, pol)
        d['ptr_cond_uv'] = torch.from_numpy(cond_uv(ep, k).astype(np.float32))
        return d

    XB.label_tensors = label_tensors
    XB.LABEL_KEYS = tuple(XB.LABEL_KEYS) + ('ptr_cond_uv',)

    orig_ms = xd.make_sample
    _RG = {}

    def _rng():
        import os as _os

        if _os.getpid() not in _RG:
            _RG.clear()
            _RG[_os.getpid()] = np.random.default_rng()
        return _RG[_os.getpid()]

    rotation_audit = []
    WSD = out / 'warp_stats'
    WS = dict(c=dict(n=0, obj=0, obj_open=0, obj_applied=0, l90=0, l90_open=0, l90_applied=0, grey=0), rows=[], z0={})

    def _stat(u2, open_, applied, dist, r=0.0, D=0, close_step=None, t=None, z0=None, grey=False, cic=False):
        c = WS['c']
        c['n'] += 1
        src_ = 'l90' if u2 else 'obj'
        c[src_] += 1
        if open_:
            c[src_ + '_open'] += 1
        if applied:
            c[src_ + '_applied'] += 1
        if grey:
            c['grey'] += 1
        if not u2 and z0 is not None:
            WS['z0'][f'{z0:.4f}'] = WS['z0'].get(f'{z0:.4f}', 0) + 1
        if open_ and len(WS['rows']) < (10**6 if a.dry_run else 20000):
            WS['rows'].append(
                (
                    int(u2),
                    int(applied),
                    round(float(dist), 4),
                    round(float(r), 4),
                    int(D),
                    -1 if close_step is None else int(close_step),
                    -1 if t is None else int(t),
                    int(cic),
                )
            )
        if c['n'] % 1000 == 0 or a.dry_run:
            _dump(c['n'] % 5000 == 0)

    def _dump(echo):
        try:
            WSD.mkdir(exist_ok=True)
            f = WSD / f'{os.getpid()}.json'
            if a.dry_run and WS['c']['n'] % 500:
                return
            tmp = f.with_suffix('.tmp')
            tmp.write_text(
                json.dumps(
                    dict(
                        pid=os.getpid(),
                        time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        s_counts=SCNT,
                        **WS,
                    )
                )
            )
            os.replace(tmp, f)
            if echo:
                print('[warp_stats] ' + json.dumps(dict(pid=os.getpid(), **warp_summary([WS]))), flush=True)
        except Exception as exc:
            print(f'[warp_stats] write failed {exc!r}', flush=True)

    def _u8b(ep, k, codec):
        kc = _kc(ep)
        if not (0 <= k < kc):
            return None
        R = _rng()
        if R.random() >= a.warp_p:
            return None
        r = R.uniform(0.0, a.warp_rmax)
        D = int(np.ceil(r / a.v_demo))
        KV = kc + D
        t = min(KV - 1, int(np.floor(k * KV / kc)))
        b = max(0, t - D)
        uv = cond_uv(ep, b)
        o = U.origin(uv, False, cfg, ep.M, z0_at(ep, b, uv))
        u = (ep.S[0, :2] - o[:2]).astype(np.float64)
        nu = float(np.linalg.norm(u))
        if nu < 0.01:
            u = (ep.S[b, :2] - o[:2]).astype(np.float64)
            nu = float(np.linalg.norm(u))
        if nu < 1e-3:
            return None
        delta = u / nu * r
        Sv = np.concatenate([np.repeat(ep.S[:1], D, 0), ep.S], 0).copy()
        w = np.clip(1.0 - np.arange(len(Sv)) / float(KV), 0.0, None)
        Sv[:, :2] += (w[:, None] * delta[None]).astype(Sv.dtype)
        prop, act, static = xd.make_chunk(Sv, t)
        prop, act = U.to_frame(prop, act, o)
        mv = np.flip(np.flip(ep.main[b // ep.stride], 0), 1)
        cr = U.crop(np.ascontiguousarray(mv), uv, cfg)
        wrist = ep.wrist[b // ep.stride]
        grey = bool(a.wrist_drop_warp and r * w[t] >= 0.02)
        if grey:
            wrist = np.full_like(wrist, 127)
        ep._u_base = (k, b)
        _stat(
            is_u2(ep.entry),
            True,
            True,
            float(np.linalg.norm(prop[:2])),
            r,
            D,
            KV,
            t,
            ep.z0,
            grey,
            bool((act[:, 9] > 0.5).any()),
        )
        img, mask = codec(np.ascontiguousarray(np.flip(np.flip(cr, 0), 1)), wrist, train=True)
        return {
            'image_input': img,
            'image_mask': mask,
            'proprio': torch.from_numpy(prop),
            'action': torch.from_numpy(act),
            'domain_id': torch.tensor(xd.DOMAIN_ID, dtype=torch.long),
            'language_instruction': ep.instruction,
        }, static

    def make_sample(ep, k, codec, train=True):
        if not cfg['u1']:
            return orig_ms(ep, k, codec, train)
        ep._u_base = None
        if a.warp_mode == 'u8b' and train:
            r8 = _u8b(ep, k, codec)
            if r8 is not None:
                return r8
        prop, act, static = ep.sample(k)
        uv = cond_uv(ep, k)
        mv = np.flip(np.flip(ep.main[k // ep.stride], 0), 1)
        closed = bool(ep.S[k, 9] > 0.5)
        if closed and a.place_frame:
            uvp = place_uv(ep, k)
            cr = U.crop(np.ascontiguousarray(mv), uvp, cfg)
            o = U.origin(uvp, False, cfg, ep.M, z0_at(ep, k, uvp))
        else:
            cr = U.crop(np.ascontiguousarray(mv), uv, cfg)
            z0k = z0_at(ep, k, uv) if not closed else None
            o = U.origin(uv, closed, cfg, ep.M, z0k)
        prop, act = U.to_frame(prop, act, o)
        wrist = ep.wrist[k // ep.stride]
        _ap = [False, 0.0]
        if a.warp_p > 0 and a.warp_mode == 'u8' and train and not closed:
            if getattr(ep, '_kc', None) is None:
                cl = np.nonzero(ep.S[:, 9] > 0.5)[0]
                ep._kc = int(cl[0]) if len(cl) else -1
            R = _rng()
            if 0 < k < ep._kc and R.random() < a.warp_p:
                u = prop[:2].astype(np.float64)
                nu = float(np.linalg.norm(u))
                if nu > 1e-3:
                    r = R.uniform(0.0, a.warp_rmax)
                    delta = (u / nu * r).astype(prop.dtype)
                    prop, act = U.approach_warp(prop, act, k, ep._kc, delta)
                    _ap[:] = [True, r]
                    if a.wrist_drop_warp and r * max(0.0, 1.0 - k / ep._kc) >= 0.02:
                        wrist = np.full_like(wrist, 127)
        if a.u9_p > 0 and train and not closed and _rng().random() < a.u9_p:
            th = _rng().uniform(-np.pi, np.pi)
            c_, s_ = np.cos(th), np.sin(th)
            Rm = np.array([[c_, -s_], [s_, c_]], prop.dtype)
            p0_, a0_ = prop.copy(), act.copy()
            prop[:2] = Rm @ prop[:2]
            act[:, :2] = act[:, :2] @ Rm.T
            for c0 in (3, 6):
                prop[c0 : c0 + 2] = Rm @ prop[c0 : c0 + 2]
                act[:, c0 : c0 + 2] = act[:, c0 : c0 + 2] @ Rm.T
            disp = float(np.linalg.norm(p0_[:2])) * 2 * abs(np.sin(th / 2))
            SCNT['u9'] += 1
            if a.wrist_drop_warp and disp >= 0.02:
                wrist = np.full_like(wrist, 127)
                SCNT['u9_grey'] += 1
            if a.u9_audit and len(rotation_audit) < a.u9_audit:
                rotation_audit.append(
                    dict(
                        path=ep.entry['_path'],
                        k=int(k),
                        theta_deg=float(np.degrees(th)),
                        prop0=p0_.tolist(),
                        act0=a0_.tolist(),
                        prop1=prop.tolist(),
                        act1=act.tolist(),
                        disp_m=disp,
                        grey=bool(a.wrist_drop_warp and disp >= 0.02),
                    )
                )
        if train:
            kc_ = _kc(ep)
            _stat(
                is_u2(ep.entry),
                not closed,
                _ap[0],
                float(np.linalg.norm(prop[:2])),
                _ap[1],
                0,
                kc_ if kc_ > 0 else None,
                k,
                ep.z0,
                bool(_ap[0] and a.wrist_drop_warp and _ap[1] * max(0.0, 1.0 - k / max(kc_, 1)) >= 0.02),
                bool((act[:, 9] > 0.5).any()),
            )
        img, mask = codec(np.ascontiguousarray(np.flip(np.flip(cr, 0), 1)), wrist, train=train)
        return {
            'image_input': img,
            'image_mask': mask,
            'proprio': torch.from_numpy(prop),
            'action': torch.from_numpy(act),
            'domain_id': torch.tensor(xd.DOMAIN_ID, dtype=torch.long),
            'language_instruction': ep.instruction,
        }, static

    xd.make_sample = make_sample

    fwd, ptr = XBM.PointXVLA.forward, XBM.PointXVLA.pointer

    def forward(self, *args, **lab):
        cu = lab.pop('ptr_cond_uv', None)
        if a.base_off:
            return fwd(self, *args, **lab)
        assert cu is not None, 'ptr_cond_uv missing from the batch'
        self._u_cond_uv = cu
        fb = out / 'u_first_batch.json'
        if not fb.exists():
            d = ((cu.float() - lab['ptr_tgt_uv'].float().to(cu.device)) * 14).norm(dim=-1)
            fb.write_text(
                json.dumps(
                    dict(
                        n=int(len(d)),
                        mean_cells_cond_vs_gt=float(d.mean()),
                        max_cells=float(d.max()),
                        proprio_xyz_mean=[float(v) for v in lab['proprio'][:, :3].float().mean(0)],
                    )
                )
            )
        try:
            return fwd(self, *args, **lab)
        finally:
            self._u_cond_uv = None

    def pointer(self, Fmap, img_tok, instr_ids, oracle_uv=None):
        cu = getattr(self, '_u_cond_uv', None)
        if oracle_uv is not None and self.training and cu is not None:
            oracle_uv = cu.to(oracle_uv.device).float()
        o = ptr(self, Fmap, img_tok, instr_ids, oracle_uv=oracle_uv)
        if cfg['u1'] and oracle_uv is not None:
            o['tokens'] = U.u1_pointer_tokens(self, Fmap, oracle_uv, cfg)
        return o

    XBM.PointXVLA.forward, XBM.PointXVLA.pointer = forward, pointer

    (out / 'u1_config.json').write_text(json.dumps(cfg, indent=1))
    meta = dict(
        time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        arm=a.arm,
        seed=a.seed,
        u_config=cfg,
        trainer='xvla_train_point_module.py',
        recipe=('instruction_only' if a.base_off else 'point_conditioned'),
        argv=argv,
        wrapper_sha256=SC.sha(__file__),
        u1_module_sha256=SC.sha(U.__file__),
        common_sha256=SC.sha(SC.__file__),
        trainer_sha256=SC.sha(tr),
        point_module_model_sha256=SC.sha(SC.CODE / 'xvla_point_module.py'),
        point_module_data_sha256=SC.sha(SC.CODE / 'xvla_point_module_data.py'),
        ext_cache_sha256=man['sha256'],
        u2_index_sha256=SC.sha(LIBERO90 / 'index.json') if a.u2 else None,
    )
    f = out / 'u_train_meta.json'
    if not f.exists():
        f.write_text(json.dumps(meta, indent=1))
    if a.dry_run:
        TRA = __import__('xvla_train_point_module').get_args(argv)
        srcs = xd.build_sources(TRA.data, [], None, True, xd.parse_initials(TRA.initials), a.seed)
        st = XB.PointMixtureStream(srcs, XB.Policy(), 0, 1, a.seed, 4, 0.5, 'auto', 0.2, TRA.model_dir)
        rows = []
        for i, smp in zip(range(a.dry_run), iter(st)):
            rows.append(
                dict(
                    scene=int(smp['scene']),
                    lang=str(smp.get('language_instruction', ''))[:80],
                    prop_xyz=[round(float(v), 4) for v in smp['proprio'][:3]],
                    act_end_xyz=[round(float(v), 4) for v in smp['action'][-1, :3]],
                    cond_uv=[round(float(v), 3) for v in smp['ptr_cond_uv']],
                    tgt_uv=[round(float(v), 3) for v in smp['ptr_tgt_uv']],
                    img=list(smp['image_input'].shape),
                    mask=smp['image_mask'].tolist(),
                )
            )
        (out / 'dry_run.json').write_text(
            json.dumps(
                dict(
                    sources=[{k: v for k, v in s.items() if k != 'entries'} | {'n': len(s['entries'])} for s in srcs],
                    rows=rows,
                ),
                indent=1,
            )
        )
        _dump(False)
        (out / 'WARP_AUDIT.json').write_text(
            json.dumps(
                dict(summary=warp_summary([WS]), z0=WS['z0'], counters=WS['c'], s_counts=SCNT, cfg=cfg), indent=1
            )
        )
        if a.u9_audit:
            (out / 'ROTATION_SAMPLES.json').write_text(json.dumps(rotation_audit))
        print(json.dumps(warp_summary([WS]), indent=0))
        return 0
    sys.argv = [str(tr)] + argv
    import xvla_train_point_module as TR

    r = TR.main()
    fin = out / 'final'
    if fin.exists():
        shutil.copy2(out / 'u1_config.json', fin / 'u1_config.json')
    try:
        P_ = [json.loads(f.read_text()) for f in sorted(WSD.glob('*.json'))]
        (out / 'WARP_STATS.json').write_text(
            json.dumps(dict(summary=warp_summary(P_), n_processes=len(P_), z0=_merge_z0(P_), cfg=cfg), indent=1)
        )
    except Exception as exc:
        print(f'[warp_stats] aggregate failed {exc!r}', flush=True)
    return r


if __name__ == '__main__':
    sys.exit(main())
