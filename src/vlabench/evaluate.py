import argparse, collections, hashlib, io, json, os, queue, struct, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OFF = np.array([0, -0.4, 0.78])
MAX_WORKERS, MAX_THREADS = 8, 2
CTX = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_stream(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def cpu_render_env(threads):
    e = {'CUDA_VISIBLE_DEVICES': '', 'MUJOCO_GL': 'egl'}
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'LP_NUM_THREADS'):
        e[key] = str(threads)
    return e


class PipeServer:
    def __init__(self, argv, log, py, extra_env=None):
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',
            PYTHONUNBUFFERED='1',
            CUDA_VISIBLE_DEVICES='0',
            OMP_NUM_THREADS='4',
        )
        for k in ('MUJOCO_EGL_DEVICE_ID', '__EGL_VENDOR_LIBRARY_FILENAMES', 'MUJOCO_GL', 'LP_NUM_THREADS'):
            env.pop(k, None)
        env.update(extra_env or {})
        self.p = subprocess.Popen([py] + argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        assert 'ready' in self._recv().files, 'server not ready'

    def _recv(self):
        h = self.p.stdout.read(4)
        if len(h) < 4:
            raise RuntimeError('server died')
        n = struct.unpack('>I', h)[0]
        buf = b''
        while len(buf) < n:
            c = self.p.stdout.read(n - len(buf))
            if not c:
                raise RuntimeError('server died')
            buf += c
        return np.load(io.BytesIO(buf), allow_pickle=False)

    def call(self, **obj):
        bio = io.BytesIO()
        np.savez(bio, **obj)
        d = bio.getvalue()
        self.p.stdin.write(struct.pack('>I', len(d)) + d)
        self.p.stdin.flush()
        r = self._recv()
        return {k: r[k] for k in r.files}

    def close(self):
        try:
            bio = io.BytesIO()
            np.savez(bio, quit=np.array(1))
            d = bio.getvalue()
            self.p.stdin.write(struct.pack('>I', len(d)) + d)
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


class Servers:
    def __init__(self, A, log):
        self.s = {}
        env = {"CUDA_VISIBLE_DEVICES": str(A.policy_gpu)}
        server = str(HERE / "servers.py")
        if A.client == "xvla_ptr":
            self.s["xvla2"] = PipeServer([server, "xvla2", A.model_dir, str(A.frac)], log, A.policy_python, env)
        else:
            self.s["pi05v2"] = PipeServer(
                [str(A.helpers / "vlb_servers_v3.py"), "pi05v2", A.model_dir, str(A.frac)],
                log,
                A.policy_python,
                dict(env, XLA_PYTHON_CLIENT_PREALLOCATE="false"),
            )
        if A.ptr_source == "model":
            self.s["pointer"] = PipeServer([server, "pointer", A.ptr_ckpt], log, A.pointer_python, env)

    def query(self, req):
        kind = req.pop('kind')
        if kind == 'xvla2':
            ims = {f'img{i}': np.ascontiguousarray(im, np.uint8) for i, im in enumerate(req['images'])}
            return dict(
                action=self.s['xvla2'].call(
                    n_images=np.array(len(req['images'])),
                    proprio=np.asarray(req['proprio'], np.float32),
                    instruction=np.array(req['instruction']),
                    seed=np.array(int(req['seed'])),
                    steps=np.array(10),
                    domain_id=np.array(8),
                    **ims,
                )['action']
            )
        if kind == 'pointer':
            r = self.s['pointer'].call(
                image=np.ascontiguousarray(req['image'], np.uint8),
                text=np.array(req['text']),
                role=np.array(req['role']),
            )
            return dict(xy256=r['xy256'], raw=str(r['raw']))
        if kind == 'pi05v2':
            return dict(
                action=self.s['pi05v2'].call(
                    image=req['image'],
                    second_image=req['second_image'],
                    wrist_image=req['wrist_image'],
                    state=np.asarray(req['state'], np.float32),
                    prompt=np.array(req['prompt']),
                    seed=np.array(int(req['seed'])),
                )['action']
            )

        raise KeyError(kind)

    def close(self):
        for s in self.s.values():
            s.close()


class Proxy:
    def __init__(self, wid, req_q, resp_q):
        self.wid, self.req_q, self.resp_q = wid, req_q, resp_q

    def query(self, **req):
        self.req_q.put(('q', self.wid, req))
        r = self.resp_q.get()
        if isinstance(r, dict) and r.get('_error'):
            raise RuntimeError('server: ' + r['_error'])
        return r


def quat_to_rotate6d(q, scalar_first=False):
    from scipy.spatial.transform import Rotation as R

    return R.from_quat(q, scalar_first=scalar_first).as_matrix()[..., :, :2].reshape(q.shape[:-1] + (6,))


def rotate6D_to_euler(v6):
    from scipy.spatial.transform import Rotation as R

    v6 = np.asarray(v6)
    a1 = v6[..., 0:5:2]
    a2 = v6[..., 1:6:2]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return R.from_matrix(np.stack((b1, b2, b3), axis=-1)).as_euler('xyz', degrees=False)


def to224(img):
    from PIL import Image

    return np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((224, 224), Image.BILINEAR))


class XVLAClient:
    def __init__(self, pol, job, env_ctx):
        self.pol, self.seed, self.plan, self.q = pol, int(job['seed']), collections.deque(), 0

    def proprio(self, obs):
        ee = np.array(obs['ee_state'], dtype=np.float64).copy()
        ee_state = np.concatenate([ee[:3] - OFF, np.array(quat_to_rotate6d(ee[3:7])), ee[7:8]], axis=0)
        return np.concatenate([ee_state, np.zeros_like(ee_state)], axis=0)

    def predict(self, obs):
        if not self.plan:
            mv = obs['rgb']
            act = self.pol.query(
                kind='xvla',
                images=[mv[0], mv[2], mv[-1]],
                proprio=self.proprio(obs),
                instruction=obs['instruction'],
                seed=self.seed * 1000 + self.q,
            )['action']
            self.q += 1
            fa = np.concatenate([act[:, :3], rotate6D_to_euler(act[:, 3:9]), act[:, 9:10]], axis=-1)
            for row in fa.tolist():
                self.plan.append(row)
        a = np.array(self.plan.popleft())
        pos, euler, oc = a[:3], a[3:-1], float(a[-1])
        return np.array(pos) + OFF, np.array(euler), (np.ones(2) * 0.04 if oc <= 0.5 else np.zeros(2))

    def extra(self):
        return {}


class PointerMixin:
    def init_pointer(self, job, env_ctx):
        import geometry as G

        self.G = G
        self.prim = job['task']
        self.cam = CTX['cams'][self.prim]
        self.ptr = None
        self.ptr_raw = {}
        self.env_ctx = env_ctx
        self.place_on = self.prim in CTX['place_prims']
        self.tags = collections.Counter()
        self.last_close = False
        self.ptr_hist = []

    def get_pointer(self, obs):
        if self.ptr is not None and CTX.get('repoint', 'first') == 'first':
            return self.ptr
        f224 = to224(obs['rgb'][self.env_ctx['fwd']])
        P = {}
        roles = ['pick'] + (['place'] if self.place_on else [])
        for role in roles:
            if CTX['ptr_source'] == 'gt':
                pw = self.env_ctx['gt'].get(role)
                if pw is None:
                    P[role] = None
                    continue
                uv = self.G.project01(pw, self.env_ctx['K'], self.env_ctx['E'])
                P[role] = uv
                self.ptr_raw[role] = 'gt'
            else:
                r = self.pol.query(kind='pointer', image=f224, text=obs['instruction'], role=role)
                xy = np.asarray(r['xy256'], np.float64)
                self.ptr_raw[role] = r['raw']
                P[role] = xy / 256.0 if np.all(np.isfinite(xy)) else None
        self.ptr = P
        self.ptr_hist.append({k: (None if v is None else [round(float(x), 4) for x in v]) for k, v in P.items()})
        return P

    def xprompt(self, obs):
        self.prompt_sent = obs['instruction'] if CTX['prompt_mode'] == 'verbatim' else self.G.NEUTRAL[self.prim]
        return self.prompt_sent

    def pointer_extra(self):
        return dict(
            pointer={k: (None if v is None else [round(float(x), 4) for x in v]) for k, v in (self.ptr or {}).items()},
            pointer_raw=self.ptr_raw,
            frame_tags=dict(self.tags),
            ptr_source=CTX['ptr_source'],
            live_cam_max_abs_diff=self.env_ctx.get('cam_diff'),
            repoint=CTX.get('repoint', 'first'),
            pointer_calls=len(self.ptr_hist),
            chunk_queries=getattr(self, 'q', None),
            pointer_hist=(self.ptr_hist if CTX.get('repoint') == 'chunk' else None),
            prompt_sent=getattr(self, 'prompt_sent', None),
        )


class XVLAPtrClient(XVLAClient, PointerMixin):
    def __init__(self, pol, job, env_ctx):
        XVLAClient.__init__(self, pol, job, env_ctx)
        self.init_pointer(job, env_ctx)

    def predict(self, obs):
        if not self.plan:
            P = self.get_pointer(obs)
            pick = P.get('pick')
            if pick is None:
                pick = np.array([0.5, 0.5])
                self.tags['no_pick_pointer_centre'] += 1
            uvc, o, tag = self.G.frame_choice(self.last_close, pick, P.get('place'), self.cam)
            self.tags[tag] += 1
            prop = self.proprio(obs)
            prop[:3] -= o
            crop = self.G.crop224(to224(obs['rgb'][self.env_ctx['fwd']]), uvc)
            act = self.pol.query(
                kind='xvla2',
                images=[obs['rgb'][0], crop, obs['rgb'][-1]],
                proprio=prop,
                instruction=self.xprompt(obs),
                seed=self.seed * 1000 + self.q,
            )['action']
            self.q += 1
            fa = np.concatenate([act[:, :3] + o, rotate6D_to_euler(act[:, 3:9]), act[:, 9:10]], axis=-1)
            for row in fa.tolist():
                self.plan.append(row)
            self.last_close = bool(fa[-1, -1] > 0.5)
        a = np.array(self.plan.popleft())
        pos, euler, oc = a[:3], a[3:-1], float(a[-1])
        return np.array(pos) + OFF, np.array(euler), (np.ones(2) * 0.04 if oc <= 0.5 else np.zeros(2))

    def extra(self):
        return self.pointer_extra()


class PI05V2Client(PointerMixin):
    def __init__(self, pol, job, env_ctx):
        self.pol, self.seed, self.plan, self.q, self.env_ctx = pol, int(job['seed']), collections.deque(), 0, env_ctx
        self.rp = CTX['second_view'] != 'raw'
        if self.rp:
            self.init_pointer(job, env_ctx)
        self.last_close = False
        self.wlog = []
        self.croles = []

    def predict(self, obs):
        if not self.plan:
            import vlb_official_v1 as VO

            second_image, _, image, image_wrist = obs['rgb']
            img, sv, wr = to224(image), to224(second_image), to224(image_wrist)
            prompt = obs['instruction']
            state = VO.state7_from_obs(obs['ee_state'])
            if self.rp:
                import mask_views as PM
                import wrist_gate as WG

                P = self.get_pointer(obs)
                pk, pl = P.get('pick'), P.get('place')
                to_uv = lambda u: None if u is None else np.array([u[0] + 0.5 / 256.0, u[1] + 0.5 / 256.0])
                ee = np.array(obs['ee_state'], dtype=np.float64)
                eeuv = PM.uv_world(ee[:3], self.env_ctx['K'], self.env_ctx['E'])
                f224 = img
                img, kf = PM.apply_mask(f224, to_uv(pk), to_uv(pl), eeuv, CTX['R256'])
                self.tags['chunks'] += 1
                prompt = (
                    obs['instruction']
                    if CTX['prompt_mode'] == 'verbatim'
                    else (self.G.NEUTRAL[self.prim] if CTX['prompt_mode'] == 'neutral' else PM.FIXED_PROMPT)
                )
                self.prompt_sent = prompt
                if CTX.get('wrist', 'raw') == 'gate':
                    op, role, d = WG.wrist_open(
                        eeuv,
                        to_uv(pk),
                        to_uv(pl) if self.place_on else None,
                        self.last_close,
                        self.place_on,
                        CTX['R256'],
                    )
                    wr = WG.gate_image(wr, op, PM.GRAY)
                    self.wlog.append((int(op), int(self.last_close), role, None if d is None else round(d, 2)))
                if CTX['second_view'] == 'grey':
                    sv = np.full_like(sv, PM.GRAY)
                elif CTX['second_view'] == 'cam':
                    pass
                else:
                    crole = WG.target_of(self.last_close, self.place_on)
                    sv = VO.crop_view(f224, to_uv(pk) if crole == 'pick' else to_uv(pl), crole, CTX['R256'])[0]
                    self.croles.append(crole)
            act = self.pol.query(
                kind='pi05v2',
                image=np.ascontiguousarray(img, np.uint8),
                second_image=np.ascontiguousarray(sv, np.uint8),
                wrist_image=np.ascontiguousarray(wr, np.uint8),
                state=state,
                prompt=prompt,
                seed=self.seed * 1000 + self.q,
            )['action']
            self.q += 1
            for row in np.asarray(act)[: VO.REPLAN].tolist():
                self.plan.append(row)
        import vlb_official_v1 as VO

        a = np.array(self.plan.popleft())
        pos, euler, g = a[:3].copy(), a[3:6], float(a[-1])
        op = VO.grip_open(g)
        self.last_close = not op
        return pos + self.env_ctx['robot_frame'], euler, (np.ones(2) * 0.04 if op else np.zeros(2))

    def extra(self):
        r = self.pointer_extra() if self.rp else {}
        r.update(
            second_view=CTX['second_view'],
            queries=self.q,
            robot_frame=[round(float(x), 4) for x in self.env_ctx['robot_frame']],
        )
        if self.croles:
            r['crop_roles'] = self.croles
        if self.rp and CTX.get('wrist', 'raw') == 'gate':
            r.update(
                wrist='gate',
                wrist_open=[w[0] for w in self.wlog],
                wrist_open_frac=(round(float(np.mean([w[0] for w in self.wlog])), 4) if self.wlog else None),
                wrist_closed_cmd=[w[1] for w in self.wlog],
                wrist_target=[w[2] for w in self.wlog],
                wrist_dist256=[w[3] for w in self.wlog],
            )
        return r


CLIENTS = {'xvla_ptr': XVLAPtrClient, 'pi05_v2': PI05V2Client}


def names_of(g):
    if g is None:
        return []
    if isinstance(g, tuple):
        g = g[0]
    return sorted(str(x) for x in (list(g) if not isinstance(g, str) else [g]))


def fsg(grasp_log):
    cur, run = None, 0
    for t, names in enumerate(grasp_log):
        nm = names[0] if len(names) == 1 else None
        if nm is not None and nm == cur:
            run += 1
        else:
            cur, run = nm, (1 if nm is not None else 0)
        if run >= 3:
            return dict(obj=nm, step=t - 2)
    return None


def rle(grasp_log):
    out = []
    for t, names in enumerate(grasp_log):
        if out and out[-1][0] == list(names):
            out[-1][2] += 1
        else:
            out.append([list(names), t, 1])
    return out


def env_context(env, job):

    cams = [env.physics.model.id2name(c, 'camera') for c in range(env.physics.model.ncam)]
    fwd = cams.index('forward')
    K, E = env.get_camera_matrix(fwd, 480, 480)
    K, E = np.asarray(K, np.float64), np.asarray(E, np.float64)
    ctx = dict(
        fwd=fwd, K=K, E=E, gt={}, robot_frame=np.asarray(env.get_robot_frame_position(), np.float64).reshape(-1)[:3]
    )
    if CTX.get('cams') and job['task'] in CTX['cams']:
        c = CTX['cams'][job['task']]
        ctx['cam_diff'] = float(max(np.abs(c['K'] - K).max(), np.abs(c['E'] - E).max()))
    if CTX.get('ptr_source') == 'gt':
        m = job.get('meta', {})
        tgt = m.get('target') or env.task.config_manager.target_entity
        cont = m.get('container')
        if not cont:
            try:
                for v in (((env.save() or {}).get('task') or {}).get('conditions') or {}).values():
                    if isinstance(v, dict) and 'container' in v:
                        cont = v['container']
                    if isinstance(v, dict) and 'platform' in v:
                        cont = v['platform']
            except Exception:
                pass
        for role, nm in (('pick', tgt), ('place', cont)):
            if nm and nm in env.task.entities:
                try:
                    ctx['gt'][role] = np.array(env.task.entities[nm].get_xpos(env.physics), dtype=float)
                except Exception:
                    pass
    return ctx


def run_episode(job, pol, client_cls):
    from VLABench.envs import load_env
    from VLABench.utils.utils import euler_to_quaternion

    max_len, max_sub, tol = int(job['max_episode_length']), 10, 1e-2
    t0 = time.time()
    env = load_env(job['task'], episode_config=job['config'], random_init=False, eval=False, run_mode='eval')
    env.reset()
    success = False
    i = 0
    cl = client_cls(pol, job, env_context(env, job))
    grasp_log = []
    t_pol = 0.0
    from VLABench.tasks.components.container import ContainerWithDoor

    ALWAYS = sorted(nm for nm, e in env.task.entities.items() if isinstance(e, ContainerWithDoor))
    instr = env.task.get_instruction()

    def is_physics_error(e):
        if type(e).__name__ == 'PhysicsError':
            return True
        try:
            from dm_control.rl.control import PhysicsError

            return isinstance(e, PhysicsError)
        except Exception:
            return False

    perr = None
    while i < max_len:
        try:
            obs = env.get_observation(require_pcd=False)
            obs['instruction'] = env.task.get_instruction()
            grasp_log.append([n for n in names_of(obs.get('grasped_obj_name')) if n not in ALWAYS])
            tp = time.time()
            pos, euler, gs = cl.predict(obs)
            t_pol += time.time() - tp
            quat = euler_to_quaternion(*euler)
            _, action = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=pos, quat=quat)
            action = np.concatenate([action, gs])
            for _ in range(max_sub):
                ts = env.step(action)
                if ts.last():
                    success = True
                    break
                cq = np.array(env.task.robot.get_qpos(env.physics)).reshape(-1)
                if np.max(cq - np.array(action)[:7]) < tol and np.min(cq - np.array(action)[:7]) > -tol:
                    break
        except Exception as e:
            if not is_physics_error(e):
                raise
            perr = dict(step=i, error=repr(e)[:300])
            success = False
            break
        if success:
            break
        i += 1
    if perr is None:
        intention = env.get_intention_score(threshold=0.1)
        progress = env.get_task_progress()
        env.close()
    else:

        def safe(fn):
            try:
                v = float(fn())
                return v if np.isfinite(v) else None
            except Exception:
                return None

        intention = safe(lambda: env.get_intention_score(threshold=0.1))
        progress = safe(env.get_task_progress)
        try:
            env.close()
        except Exception:
            pass
    m = job.get('meta', {})
    tgt, pri = m.get('target'), m.get('prior')
    f = fsg(grasp_log)
    fo = f['obj'] if f else None
    r = dict(
        status='complete',
        success=bool(success),
        steps=i,
        max_episode_length=max_len,
        progress=(None if progress is None else float(progress)),
        intention=(None if intention is None else float(intention)),
        instruction=instr if isinstance(instr, str) else str(instr),
        target=tgt,
        prior=pri,
        fsg=f,
        crfg=bool(fo is not None and fo == tgt),
        biased=bool(fo is not None and pri is not None and fo == pri),
        grasped_any=sorted({n for g in grasp_log for n in g}),
        policy_sec=round(t_pol, 1),
        wall_sec=round(time.time() - t0, 1),
        grasp_ignored=ALWAYS,
        grasp_rle=rle(grasp_log),
    )
    r.update(physics_error=perr is not None)
    if perr is not None:
        r.update(physics_error_step=perr['step'], physics_error_msg=perr['error'])
    r.update(cl.extra())
    return r


def worker(wid, client, out, job_q, req_q, resp_q, model_dir, ctx):
    sys.path.insert(0, str(HERE))
    import VLABench.robots
    import VLABench.tasks

    exec('from VLABench.tasks import *\nfrom VLABench.robots import *', {})
    CTX.update(ctx)
    if ctx.get('cams_path'):
        import geometry as G

        CTX['cams'] = G.load_cams(ctx['cams_path'])
    if ctx.get('radii_path'):
        import mask_views as PM

        CTX['R256'] = PM.load_radii(ctx['radii_path'])[0]
    pol = Proxy(wid, req_q, resp_q)
    cls = CLIENTS[client]
    while True:
        try:
            j = job_q.get(timeout=10)
        except queue.Empty:
            break
        f = out / 'results' / f"{j['id']}.json"
        if f.exists():
            continue
        t0 = time.time()
        try:
            r = run_episode(j, pol, cls)
        except Exception as e:
            r = dict(status='error', error=repr(e)[:500], tb=traceback.format_exc()[-1500:])
        r.update(
            id=j['id'],
            task=j['task'],
            meta=j.get('meta', {}),
            seed=j['seed'],
            elapsed_s=round(time.time() - t0, 1),
            model_dir=model_dir,
            model_sha256=ctx.get('model_sha256'),
            worker=wid,
            client=client,
            finished_utc=now(),
        )
        tmp = f.with_suffix('.tmp')
        tmp.write_text(json.dumps(r, indent=1))
        tmp.rename(f)
        print(
            json.dumps(
                dict(
                    w=wid,
                    id=j['id'],
                    status=r.get('status'),
                    success=r.get('success'),
                    crfg=r.get('crfg'),
                    steps=r.get('steps'),
                    sec=r['elapsed_s'],
                    pol=r.get('policy_sec'),
                    ptr=r.get('pointer'),
                )
            ),
            flush=True,
        )
    req_q.put(('done', wid, None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--client', default='xvla_ptr', choices=list(CLIENTS))
    ap.add_argument('--ptr_ckpt', default=None)
    ap.add_argument('--ptr_manifest', default=None)
    ap.add_argument('--ptr_source', default='model', choices=['model', 'gt'])
    ap.add_argument('--cams', default=None)
    ap.add_argument('--radii', default=None)
    ap.add_argument('--prompt_mode', default='neutral', choices=['neutral', 'fixed', 'verbatim'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--policy_gpu', default='0')
    ap.add_argument('--frac', type=float, default=0.12)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--wrist', default='raw', choices=['raw', 'gate'])
    ap.add_argument('--second_view', default='raw', choices=['raw', 'grey', 'crop', 'cam'])
    ap.add_argument('--repoint', default='first', choices=['first', 'chunk'])
    ap.add_argument("--policy-python", default=sys.executable)
    ap.add_argument("--pointer-python", default=sys.executable)
    ap.add_argument("--helpers", type=Path, help="VLABench pi0.5 adapter directory")
    ap.add_argument("--assets", type=Path, required=True, help="VLABench package root")
    A = ap.parse_args()
    os.environ["VLABENCH_ROOT"] = str(A.assets.resolve())
    if A.client == "pi05_v2":
        for name in ("vlb_servers_v3.py", "vlb_official_v1.py"):
            if not A.helpers or not (A.helpers / name).is_file():
                ap.error(f"--helpers must contain {name} for pi0.5")
        sys.path.insert(0, str(A.helpers.resolve()))
    if not (1 <= A.workers <= MAX_WORKERS and 1 <= A.threads <= MAX_THREADS):
        ap.error("Use 1 to 8 workers and 1 to 2 threads")
    ptr = A.client in ('xvla_ptr', 'pi05_mask') or (A.client == 'pi05_v2' and A.second_view != 'raw')
    if ptr:
        assert A.cams and A.ptr_manifest and (A.ptr_ckpt or A.ptr_source == 'gt'), (
            'pointer arms need --cams --ptr_manifest (--ptr_ckpt)'
        )
    if A.client == 'pi05_mask' or (A.client == 'pi05_v2' and A.second_view != 'raw'):
        assert A.radii, '--radii (mask radii) required'
    out = Path(A.out)
    (out / 'results').mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(exist_ok=True)
    J = json.loads(Path(A.jobs).read_text())
    jobs = J['jobs'] if isinstance(J, dict) else J
    if A.limit:
        jobs = jobs[: A.limit]
    todo = [j for j in jobs if not (out / 'results' / f"{j['id']}.json").exists()]
    man = json.loads(Path(A.ptr_manifest).read_text()) if A.ptr_manifest else {}
    ctx = dict(
        ptr_source=A.ptr_source,
        prompt_mode=A.prompt_mode,
        place_prims=list(man.get('place_primitives', [])),
        cams_path=A.cams,
        radii_path=A.radii,
        wrist=A.wrist,
        second_view=A.second_view,
        repoint=A.repoint,
        model_sha256=sha_stream(Path(A.model_dir) / 'model.safetensors'),
    )
    info = dict(
        client=A.client,
        jobs_sha256=sha(A.jobs),
        model_dir=A.model_dir,
        ctx=ctx,
        workers=A.workers,
        threads=A.threads,
        n_jobs=len(jobs),
    )
    (out / f'run_info_{int(time.time())}.json').write_text(json.dumps(info, indent=1))
    if not todo:
        print('nothing to do', flush=True)
        return
    log = open(out / 'logs' / f'server_{os.getpid()}.log', 'ab')
    srv = Servers(A, log)
    import multiprocessing as mp

    mpx = mp.get_context('spawn')
    os.environ.update(cpu_render_env(A.threads))
    os.environ.pop('MUJOCO_EGL_DEVICE_ID', None)
    job_q, req_q = mpx.Queue(), mpx.Queue()
    for j in todo:
        job_q.put(j)
    nw = min(A.workers, len(todo))
    resp = [mpx.Queue() for _ in range(nw)]
    W = [
        mpx.Process(target=worker, args=(w, A.client, out, job_q, req_q, resp[w], A.model_dir, ctx), daemon=False)
        for w in range(nw)
    ]
    t0 = time.time()
    nq = collections.Counter()
    tq = 0.0
    for p in W:
        p.start()
    alive = set(range(nw))
    try:
        while alive:
            try:
                kind, wid, req = req_q.get(timeout=30)
            except queue.Empty:
                for w in list(alive):
                    if not W[w].is_alive():
                        alive.discard(w)
                        print(f'[main] worker {w} exited rc={W[w].exitcode}', flush=True)
                continue
            if kind == 'done':
                alive.discard(wid)
                continue
            ts = time.time()
            k = req.get('kind')
            try:
                resp[wid].put(srv.query(req))
            except Exception as e:
                resp[wid].put({'_error': repr(e)[:300]})
                raise
            nq[k] += 1
            tq += time.time() - ts
    finally:
        for p in W:
            p.join(timeout=60)
        srv.close()
    if any(w.exitcode != 0 for w in W):
        raise RuntimeError("A VLABench worker failed")
    wall = time.time() - t0
    ids = {j['id'] for j in todo}
    mine = [
        r
        for r in (json.loads(f.read_text()) for f in sorted((out / 'results').glob('*.json')))
        if r.get('status') == 'complete' and r.get('id') in ids
    ]
    thr = dict(
        time_utc=now(),
        code_sha256=sha(__file__),
        jobs_sha256=sha(A.jobs),
        client=A.client,
        workers=nw,
        threads=A.threads,
        wall_s=round(wall, 1),
        n_complete_this_run=len(mine),
        eps_per_h=round(len(mine) / wall * 3600, 2) if wall > 0 else None,
        mean_episode_wall_s=round(float(np.mean([r['wall_sec'] for r in mine])), 1) if mine else None,
        mean_policy_s_per_episode=round(float(np.mean([r['policy_sec'] for r in mine])), 1) if mine else None,
        mean_steps=round(float(np.mean([r['steps'] for r in mine])), 1) if mine else None,
        success=sum(r['success'] for r in mine),
        server_queries=dict(nq),
        server_busy_s=round(tq, 1),
        server_busy_frac=round(tq / wall, 3) if wall > 0 else None,
        decide13_floor_eps_per_h=20,
    )
    (out / 'throughput.json').write_text(json.dumps(thr, indent=1))
    print(json.dumps(thr), flush=True)


if __name__ == '__main__':
    main()
