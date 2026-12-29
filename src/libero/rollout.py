import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import decisions
import environment as C


def xvla_policy(args, PCL):
    import torch
    import robosuite.utils.camera_utils as CU
    import reference_frame as U
    import xvla_point_module as XBM

    model, processor, config = XBM.load_policy(args.checkpoint)
    x = model.xvla
    UC = json.loads((args.checkpoint / "u1_config.json").read_text()) if PCL else {}
    UCFG = U.make_config(**UC)
    DEPTH_Z, PLACE = UC.get("depth_z"), UC.get("place_frame")
    if PCL and not (PLACE and DEPTH_Z):
        raise ValueError("Expected a Deixis checkpoint with depth_z and place_frame enabled")
    CAG_W = None
    UNCOND = ""

    def render_depth_seg(env, names_bid):
        sim = env.sim
        m = sim.model
        _r, d = sim.render(width=256, height=256, camera_name='agentview', depth=True)
        dep = (CU.get_real_depth_map(sim, d) * 1000.0)[::-1, ::-1]
        s = sim.render(width=256, height=256, camera_name='agentview', segmentation=True)[::-1, ::-1]
        gid = s[..., 1]
        isg = (s[..., 0] == 5) & (gid >= 0) & (gid < m.ngeom)
        root = np.where(isg, m.body_rootid[m.geom_bodyid[np.clip(gid, 0, m.ngeom - 1)]], -1)
        return dep, root

    class Client(C.XVLAClient):
        def begin(self, env, instruction, referent, dest=None):
            self.rec = []
            self.last_grip = 0.0
            self.ref = referent
            self.dest = dest
            self.last_uvp = None
            self.ref_root = (
                int(env.sim.model.body_rootid[env.env.obj_body_id[referent]])
                if referent in env.env.obj_body_id
                else None
            )
            self.M = np.asarray(CU.get_camera_transform_matrix(env.sim, 'agentview', 256, 256), np.float64)
            self.UI = U.PointInputs(UCFG, processor, self.M)
            self.last_uv = None
            self.roots = {int(env.sim.model.body_rootid[b]): n for n, b in env.env.obj_body_id.items()}

        def gt_px(self, env):
            P = env.sim.data.body_xpos[env.env.obj_body_id[self.ref]]
            h = self.M @ np.r_[P, 1.0]
            return np.array([255.0 - h[0] / h[2], h[1] / h[2]])

        def act(self, env, obs, instruction):
            import robosuite.utils.transform_utils as T

            if not self.queue:
                c = env.env.robots[0].controller
                rot = c.ee_ori_mat
                prop = np.r_[c.ee_pos, rot[:, 0], rot[:, 1], 0.0, np.zeros(10)].astype('float32')
                if self.previous_plan is not None:
                    prop[:9] = self.previous_plan
                main = np.flip(np.flip(obs['agentview_image'], 0), 1).copy()
                wrist = obs['robot0_eye_in_hand_image'].copy()
                dep, root = render_depth_seg(env, None)
                gpx = self.gt_px(env)
                t0 = time.time()
                closed = self.last_grip > 0.5
                role = 'place' if (closed and PLACE) else 'pick'
                if PCL is not None:
                    px, py, raw = PCL(main, instruction, role)
                else:
                    px, py, raw = float(gpx[0]), float(gpx[1]), 'gt'
                ok = np.isfinite(px) and np.isfinite(py)
                if ok:
                    uv = np.array([(px + 0.5) / 256.0, (py + 0.5) / 256.0])
                else:
                    uv = (
                        (self.last_uvp if role == 'place' and self.last_uvp is not None else self.last_uv)
                        if self.last_uv is not None
                        else np.array([0.5, 0.5])
                    )
                uv = np.clip(uv, 0.0, 1.0)
                if role == 'place':
                    self.last_uvp = uv
                else:
                    self.last_uv = uv
                xi, yi = int(np.clip(round(uv[0] * 256 - 0.5), 0, 255)), int(np.clip(round(uv[1] * 256 - 0.5), 0, 255))
                hit_obj = self.roots.get(int(root[yi, xi]))
                z0 = None
                zsrc = 'none'
                if DEPTH_Z:
                    w = dep[max(0, yi - 1) : yi + 2, max(0, xi - 1) : xi + 2]
                    w = w[w > 0]
                    if len(w):
                        dm = float(np.median(w)) / 1000.0
                        z0 = float(
                            (
                                np.linalg.inv(self.M)
                                @ np.array([(255 - (uv[0] * 256 - 0.5)) * dm, (uv[1] * 256 - 0.5) * dm, dm, 1.0])
                            )[2]
                        )
                        zsrc = 'depth'
                r = dict(
                    px=[float(px), float(py)],
                    raw=str(raw)[:80],
                    parsed=bool(ok),
                    gt_px=[float(gpx[0]), float(gpx[1])],
                    err_px=float(np.hypot(uv[0] * 256 - 0.5 - gpx[0], uv[1] * 256 - 0.5 - gpx[1])),
                    hit_obj=hit_obj,
                    ref_hit=bool(hit_obj == self.ref),
                    role=role,
                    dest_hit=bool(self.dest is not None and hit_obj == self.dest),
                    z0=z0,
                    z_src=zsrc,
                    ptr_ms=round(1000 * (time.time() - t0), 1),
                )
                with torch.inference_mode():
                    raw_in = self.UI.raw(main, wrist, instruction)
                    raw_in.update(
                        proprio=torch.tensor(prop)[None].cuda(), domain_id=torch.tensor([self.domain_id], device='cuda')
                    )
                    inp, enc, toks, origins = self.UI.encode_batch(
                        model, raw_in, [list(map(float, uv))], closed and not PLACE, z0
                    )
                    o = origins[0]
                    x1 = torch.randn(1, x.num_actions, x.action_space.dim_action, device='cuda')
                    action = torch.zeros_like(x1)
                    for i in range(self.denoise_steps, 0, -1):
                        tt = torch.full((1,), i / self.denoise_steps, device='cuda')
                        x_t = x1 * tt.view(-1, 1, 1) + action * (1 - tt).view(-1, 1, 1)
                        pm, xm = x.action_space.preprocess(inp['proprio'], x_t)
                        action = model.head(enc, toks, inp['domain_id'], xm, tt, pm)
                    chunk = x.action_space.postprocess(action)[0].float().cpu().numpy()
                    chunk[:, :3] += o
                r.update(origin=[float(v) for v in o], closed=bool(closed))
                self.rec.append(r)
                assert np.isfinite(chunk).all()
                self.previous_plan = chunk[-1, :9].copy()
                self.last_grip = float(chunk[-1, 9])
                self.n_queries += 1
                for row in chunk:
                    b1 = row[3:6] / (np.linalg.norm(row[3:6]) + 1e-6)
                    v = row[6:9] - np.dot(b1, row[6:9]) * b1
                    b2 = v / (np.linalg.norm(v) + 1e-6)
                    mat = np.stack([b1, b2, np.cross(b1, b2)], axis=-1)
                    self.queue.append(np.r_[row[:3], T.quat2axisangle(T.mat2quat(mat)), 1.0 if row[9] > 0.5 else -1.0])
            return self.queue.popleft()

    class NoPtrClient(C.XVLAClient):
        def begin(self, env, instruction, referent, dest=None):
            self.rec = []
            self.last_grip = 0.0
            self.ref = referent
            self.dest = dest

        def act(self, env, obs, instruction):
            import robosuite.utils.transform_utils as T
            from PIL import Image

            if not self.queue:
                c = env.env.robots[0].controller
                rot = c.ee_ori_mat
                prop = np.r_[c.ee_pos, rot[:, 0], rot[:, 1], 0.0, np.zeros(10)].astype('float32')
                if self.previous_plan is not None:
                    prop[:9] = self.previous_plan
                main = np.flip(np.flip(obs['agentview_image'], 0), 1).copy()
                wrist = obs['robot0_eye_in_hand_image'].copy()
                inputs = self.processor([Image.fromarray(main), Image.fromarray(wrist)], instruction)
                inputs = {k: v.cuda() for k, v in inputs.items()}
                inputs.update(
                    proprio=torch.tensor(prop)[None].cuda(), domain_id=torch.tensor([self.domain_id], device='cuda')
                )
                with torch.inference_mode():
                    if CAG_W is None:
                        chunk = (
                            self.model.generate_actions(**inputs, steps=self.denoise_steps, oracle_uv=None)[0]
                            .float()
                            .cpu()
                            .numpy()
                        )
                    else:
                        rs = torch.cuda.get_rng_state()
                        a_c = (
                            self.model.generate_actions(**inputs, steps=self.denoise_steps, oracle_uv=None)[0]
                            .float()
                            .cpu()
                            .numpy()
                        )
                        torch.cuda.set_rng_state(rs)
                        u_in = self.processor([Image.fromarray(main), Image.fromarray(wrist)], UNCOND)
                        u_in = {k: v.cuda() for k, v in u_in.items()}
                        u_in.update(proprio=inputs['proprio'], domain_id=inputs['domain_id'])
                        a_u = (
                            self.model.generate_actions(**u_in, steps=self.denoise_steps, oracle_uv=None)[0]
                            .float()
                            .cpu()
                            .numpy()
                        )
                        chunk = a_u + CAG_W * (a_c - a_u)
                assert np.isfinite(chunk).all()
                self.rec.append(dict(closed=bool(self.last_grip > 0.5)))
                self.previous_plan = chunk[-1, :9].copy()
                self.last_grip = float(chunk[-1, 9])
                self.n_queries += 1
                for row in chunk:
                    b1 = row[3:6] / (np.linalg.norm(row[3:6]) + 1e-6)
                    v = row[6:9] - np.dot(b1, row[6:9]) * b1
                    b2 = v / (np.linalg.norm(v) + 1e-6)
                    mat = np.stack([b1, b2, np.cross(b1, b2)], axis=-1)
                    self.queue.append(np.r_[row[:3], T.quat2axisangle(T.mat2quat(mat)), 1.0 if row[9] > 0.5 else -1.0])
            return self.queue.popleft()

    client = (NoPtrClient if not PCL else Client)(model, processor)
    return client


def pi05_policy(args, PCL, bench):
    import robosuite.utils.camera_utils as CU
    from openpi_client import image_tools, websocket_client_policy
    import pi05_cache as BC
    import pi05_mask as BC2
    import pi05_crop as BC3

    client = websocket_client_policy.WebsocketClientPolicy("localhost", args.port)
    arm = "mask_crop" if PCL else "lang"
    WRIST, CROP_TEST = "gate", "none"

    class Ptr:
        def __init__(self, env, job):
            self.last = {'pick': None, 'place': None}
            self.log = []
            self.M = np.asarray(CU.get_camera_transform_matrix(env.sim, 'agentview', 256, 256), np.float64)
            ref = job['faithful'].split()[1] if bench == 'cf' else job.get('referent')
            dst = job['faithful'].split()[2] if bench == 'cf' and len(job['faithful'].split()) > 2 else job.get('dest')
            self.ref_bid = env.env.obj_body_id.get(ref) if ref else None
            self.dst_bid = env.env.obj_body_id.get(dst) if dst else None

        def gt_px(self, env, bid=-1):
            bid = self.ref_bid if bid == -1 else bid
            if bid is None:
                return None
            h = self.M @ np.r_[env.sim.data.body_xpos[bid], 1.0]
            return [255.0 - h[0] / h[2], h[1] / h[2]]

        def both(self, env, mv, instruction, eef_pos):
            t0 = time.time()
            out = {}
            rec = {}
            for role in ('pick', 'place'):
                px, py, raw = PCL(mv, instruction, role)
                ok = bool(np.isfinite(px) and np.isfinite(py))
                if ok:
                    self.last[role] = np.clip(np.array([(px + 0.5) / 256.0, (py + 0.5) / 256.0]), 0.0, 1.0)
                out[role] = self.last[role]
                gp = self.gt_px(env, self.ref_bid if role == 'pick' else self.dst_bid)
                uv = out[role]
                rec[role] = dict(
                    px=[float(px), float(py)],
                    parsed=ok,
                    raw=str(raw)[:60],
                    err_body_px=(
                        float(np.hypot(uv[0] * 256 - 0.5 - gp[0], uv[1] * 256 - 0.5 - gp[1]))
                        if (gp is not None and uv is not None)
                        else None
                    ),
                )
            ee = BC2.ee_uv(self.M, eef_pos)
            self.log.append(
                dict(
                    role='both',
                    pick=rec['pick'],
                    place=rec['place'],
                    ee_uv=[float(ee[0]), float(ee[1])],
                    parsed=rec['pick']['parsed'] and rec['place']['parsed'],
                    ms=round(1000 * (time.time() - t0), 1),
                )
            )
            return out['pick'], out['place'], ee

        def __call__(self, env, mv, instruction, closed):
            role = 'place' if closed else 'pick'
            t0 = time.time()
            px, py, raw = PCL(mv, instruction, role)
            ok = bool(np.isfinite(px) and np.isfinite(py))
            if ok:
                uv = np.clip(np.array([(px + 0.5) / 256.0, (py + 0.5) / 256.0]), 0.0, 1.0)
                self.last[role] = uv
            elif self.last[role] is not None:
                uv = self.last[role]
            else:
                role, uv = 'pick', self.last['pick']
            gp = self.gt_px(env) if role == 'pick' else None
            self.log.append(
                dict(
                    role=role,
                    px=[float(px), float(py)],
                    parsed=ok,
                    raw=str(raw)[:60],
                    ms=round(1000 * (time.time() - t0), 1),
                    err_body_px=(
                        float(np.hypot(uv[0] * 256 - 0.5 - gp[0], uv[1] * 256 - 0.5 - gp[1]))
                        if (gp is not None and uv is not None)
                        else None
                    ),
                )
            )
            return role, uv

    def query(env, obs, instruction, ptr, closed):
        crop = None
        mv = np.ascontiguousarray(obs['agentview_image'][::-1, ::-1])
        wr = np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(mv, 224, 224))
        wr = image_tools.convert_to_uint8(image_tools.resize_with_pad(wr, 224, 224))
        if arm == 'point_module':
            role, uv = ptr(env, mv, instruction, closed)
            img = BC.draw_marker(img, uv, role)
            prompt = BC.FIXED_PROMPT
        elif arm in ('mask', 'mask_lang', 'mask_crop'):
            pk, pl, ee = ptr.both(env, mv, instruction, obs['robot0_eef_pos'])
            img, kf = BC3.render_view(arm, img, pk, pl, ee)
            ptr.log[-1]['keep_frac'] = round(kf, 4)
            prompt = BC3.policy_prompt(arm, instruction)
            if WRIST == 'gate':
                tgt, rt = (pl, BC2.R256['place']) if closed else (pk, BC2.R256['pick'])
                op = bool(
                    tgt is not None
                    and np.all(np.isfinite(tgt))
                    and np.linalg.norm(np.asarray(ee) - np.asarray(tgt)) * 256.0 < BC2.R256['ee'] + rt
                )
                ptr.log[-1]['wrist_open'] = op
                if not op:
                    wr = np.full_like(wr, BC2.GRAY)
            if arm == 'mask_crop':
                role_c, tgt_c = BC3.crop_target(closed, pk, pl)
                if CROP_TEST == 'swap' and not closed:
                    tgt_c = ptr.other_uv(env)  # SWAP: the other CF-Object condition object (GT, test only)
                crop, ci = BC3.crop_view(mv, tgt_c, role_c)
                if CROP_TEST == 'grey':
                    crop = np.full_like(crop, BC2.GRAY)
                ptr.log[-1]['crop'] = dict(
                    role=role_c, ok=ci['ok'], centre_px=ci.get('centre_px'), clipped=ci.get('clipped'), test=CROP_TEST
                )
                if not hasattr(ptr, 'first_crop'):
                    ptr.first_crop = crop
                if closed and not hasattr(ptr, 'carry_crop'):
                    ptr.carry_crop = crop
        else:
            prompt = str(instruction)
        el = {
            'observation/image': img,
            'observation/wrist_image': wr,
            'observation/state': np.concatenate(
                (obs['robot0_eef_pos'], C.quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos'])
            ),
            'prompt': prompt,
        }
        if arm == 'mask_crop':
            assert crop is not None
            el['observation/crop_image'] = crop
        acts = np.asarray(client.infer(el)['actions'])
        assert acts.ndim == 2 and acts.shape[1] == 7 and len(acts) >= 5 and np.isfinite(acts).all(), acts.shape
        return acts[:5], img

    def play(env, obs, job, hook, stop):
        ptr = Ptr(env, job) if PCL else None
        plan = collections.deque()
        closed = done = False
        for step in range(1, job["max_steps"] + 1):
            if not plan:
                acts, _ = query(env, obs, job["instruction"], ptr, closed)
                plan.extend(acts)
            action = plan.popleft()
            closed = bool(action[6] > 0)
            obs, _, done, _ = env.step(action.tolist())
            hook(env, step)
            if done or (stop and stop(env)):
                break
        return {"steps": step, "done": bool(done), "queries_log": ptr.log if ptr else []}

    return play


def asset(root, job, key, digest):
    path = root / job[key]
    if job.get(digest) and hashlib.sha256(path.read_bytes()).hexdigest() != job[digest]:
        raise ValueError(f"Digest mismatch for {path}")
    return path


def episode(args, bench, job, policy):
    import torch
    from libero.libero.envs import OffScreenRenderEnv

    path = asset(args.assets, job, "bddl", "bddl_sha256")
    bank = asset(args.assets, job, "init_file", "init_sha256")
    initial = torch.load(io.BytesIO(bank.read_bytes()), weights_only=False)
    env = OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256, camera_widths=256)
    try:
        env.seed(job["env_seed"])
        conditions = job.get("conditions", [])
        if bench == "cf":
            env.set_success_any_conditions(conditions)
            ref = job["faithful"].split()[1]
            parts = job["faithful"].split()
            dest = parts[2] if len(parts) > 2 else None
        else:
            body = path.read_text()
            ref, dest = C.goal_subject(body), C.goal_dest(body)
        subjects = {k: C.resolve_root(env, k.split()[1]) for k in conditions}
        touched = dict.fromkeys(conditions, False)

        def hook(env, step):
            if conditions:
                names = C.gripper_contacts(env)
                for k in conditions:
                    if subjects[k] in names:
                        touched[k] = True

        stop = None
        if job.get("distractor"):

            def stop(sim):
                return bool(sim.env._eval_predicate(["on", job["distractor"], job["dest"]]))

        seed = C.job_seed(job["id"])
        torch.manual_seed(seed)
        np.random.seed(seed % 2**31)
        env.reset()
        obs = env.set_init_state(initial[job.get("init_index", job["episode"])])
        wait = job.get("num_steps_wait", 10)
        if args.policy == "xvla":
            obs = C.warmup_and_absolute(env, obs, wait)
            policy.begin(env, job["instruction"], ref, dest)
            result = C.rollout(env, obs, policy, job["instruction"], job["max_steps"], stop, hook)
            result.pop("obs")
            result["queries_log"] = policy.rec
        else:
            for _ in range(wait):
                obs, _, _, _ = env.step(C.DUMMY)
            result = policy(env, obs, job, hook, stop)
        result.update(decisions.score(env, job, bench, result["done"], touched))
        return {**job, **result}
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["libero_cf", "negation", "libero_pro"])
    p.add_argument("--policy", choices=["xvla", "pi05"], required=True)
    p.add_argument("--checkpoint", type=Path, help="X-VLA checkpoint directory")
    p.add_argument("--splits", type=Path, help="Object query definitions for X-VLA")
    p.add_argument("--pointer", type=Path, help="Omit for an instruction baseline")
    p.add_argument("--pointer-python", default=sys.executable)
    p.add_argument("--port", type=int, default=8000, help="Local openpi server")
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--jobs", type=Path, help="JSON manifest, optional for negation")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if not args.jobs:
        if args.suite != "negation":
            p.error("--jobs is required for this evaluation")
        args.jobs = args.assets / "experiments/negation_third/jobs.json"
    jobs = json.loads(args.jobs.read_text(encoding="utf8"))
    if isinstance(jobs, dict):
        jobs = jobs["jobs"]
    if args.policy == "xvla":
        if not args.checkpoint or (args.pointer and not args.splits):
            p.error("X-VLA needs --checkpoint and its point model needs --splits")
        if args.splits:
            import os

            os.environ["DEIXIS_SPLITS"] = str(args.splits.resolve())
    args.out.mkdir(exist_ok=True, parents=True)
    bench = "cf" if args.suite == "libero_cf" else "pro"
    pointer = server = None
    if args.pointer:
        from evaluate import PipeServer

        script = Path(__file__).resolve().parents[1] / "vlabench/servers.py"
        server = PipeServer([str(script), "pointer", str(args.pointer)], sys.stderr, args.pointer_python)

        def pointer(image, text, role):
            reply = server.call(image=image, text=np.array(text), role=np.array(role))
            return *reply["xy256"], str(reply["raw"])

    try:
        policy = xvla_policy(args, pointer) if args.policy == "xvla" else pi05_policy(args, pointer, bench)
        for job in jobs[: args.limit]:
            if Path(job["id"]).name != job["id"]:
                raise ValueError("Invalid episode ID")
            path = args.out / (job["id"] + ".json")
            if path.exists():
                continue
            result = episode(args, bench, job, policy)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, default=lambda x: x.tolist()), encoding="utf8")
            tmp.replace(path)
            print(job["id"], result["success"], flush=True)
    finally:
        if server:
            server.close()


if __name__ == "__main__":
    main()
