import collections, hashlib, math, re
import numpy as np

DUMMY = [0.0] * 6 + [-1.0]


def job_seed(job_id):
    return int(hashlib.sha256(job_id.encode()).hexdigest()[:8], 16)


class XVLAClient:
    """Stateful per-episode X-VLA policy (30-step open-loop chunks)."""

    def __init__(self, model, processor, denoise_steps=10, domain_id=3):
        self.model, self.processor = model, processor
        self.denoise_steps, self.domain_id = denoise_steps, domain_id
        self.reset()

    def reset(self):
        self.queue = collections.deque()
        self.previous_plan = None
        self.n_queries = 0

    def act(self, env, obs, instruction):
        import torch
        from PIL import Image
        import robosuite.utils.transform_utils as T

        if not self.queue:
            c = env.env.robots[0].controller
            rot = c.ee_ori_mat
            prop = np.r_[c.ee_pos, rot[:, 0], rot[:, 1], 0.0, np.zeros(10)].astype('float32')
            if self.previous_plan is not None:
                prop[:9] = self.previous_plan  # public client convention
            main = np.flip(np.flip(obs['agentview_image'], 0), 1).copy()
            wrist = obs['robot0_eye_in_hand_image'].copy()
            inputs = self.processor([Image.fromarray(main), Image.fromarray(wrist)], instruction)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            inputs.update(
                proprio=torch.tensor(prop)[None].cuda(), domain_id=torch.tensor([self.domain_id], device='cuda')
            )
            with torch.inference_mode():
                chunk = self.model.generate_actions(**inputs, steps=self.denoise_steps)[0].cpu().numpy()
            assert np.isfinite(chunk).all()
            self.previous_plan = chunk[-1, :9].copy()
            self.n_queries += 1
            for row in chunk:
                b1 = row[3:6] / (np.linalg.norm(row[3:6]) + 1e-6)
                v = row[6:9] - np.dot(b1, row[6:9]) * b1
                b2 = v / (np.linalg.norm(v) + 1e-6)
                mat = np.stack([b1, b2, np.cross(b1, b2)], axis=-1)
                self.queue.append(np.r_[row[:3], T.quat2axisangle(T.mat2quat(mat)), 1.0 if row[9] > 0.5 else -1.0])
        return self.queue.popleft()


def warmup_and_absolute(env, obs, n_wait=10):
    for _ in range(n_wait):
        obs, _, _, _ = env.step(DUMMY)
    for robot in env.env.robots:
        robot.controller.use_delta = False
    return obs


def rollout(env, obs, client, instruction, max_steps, done_fn=None, step_hook=None):
    """Run up to max_steps policy steps. Stops when env.step's done is True or done_fn(env) is True.
    Returns dict(steps, done, queries)."""
    client.reset()
    done = False
    step = 0
    for step in range(max_steps):
        action = client.act(env, obs, instruction)
        obs, _, d, _ = env.step(action.tolist())
        if step_hook is not None:
            step_hook(env, step)
        if d or (done_fn is not None and done_fn(env)):
            done = True
            step += 1
            break
    else:
        step = max_steps
    return dict(steps=step, done=done, queries=client.n_queries, obs=obs)


def goal_dest(bddl_text):
    m = re.search(r'\(:goal\s*\(And\s*\((?:On|In) \S+ (\S+?)\)', bddl_text) or re.search(
        r'\(:goal\s*\((?:On|In) \S+ (\S+?)\)', bddl_text
    )
    return re.sub(r'_contain_region$', '', m.group(1)) if m else None


def goal_subject(bddl_text):
    m = re.search(r'\(:goal\s*\(And\s*\((?:On|In) (\S+) ', bddl_text) or re.search(
        r'\(:goal\s*\((?:On|In) (\S+) ', bddl_text
    )
    return m.group(1) if m else None


def _root(model, bid):
    parent = int(model.body_parentid[bid])
    while parent > 0:
        bid = parent
        parent = int(model.body_parentid[bid])
    return bid


def gripper_contacts(env):
    """Root-body names in contact with gripper/finger/hand bodies (same rule as main_cf.py)."""
    m, d = env.sim.model, env.sim.data
    names = set()
    for i in range(int(d.ncon)):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        n1, n2 = m.body_id2name(b1) or '', m.body_id2name(b2) or ''
        g = lambda n: any(k in n.lower() for k in ('gripper', 'finger', 'hand'))
        if g(n1) and n2:
            names.add(m.body_id2name(_root(m, b2)))
        elif g(n2) and n1:
            names.add(m.body_id2name(_root(m, b1)))
    return names


def resolve_root(env, inst):
    """BDDL instance -> MuJoCo root body (exact name, else most common root among prefix matches; as main_cf.py)."""
    m = env.sim.model
    try:
        m.body_name2id(inst)
        return inst
    except Exception:
        pass
    roots = [_root(m, b) for b in range(int(m.nbody)) if (m.body_id2name(b) or '').startswith(inst)]
    if not roots:
        return None
    import collections

    return m.body_id2name(collections.Counter(roots).most_common(1)[0][0])


def quat2axisangle(quat):
    quat = quat.copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return [0.0, 0.0, 0.0]
    return list((quat[:3] * 2.0 * math.acos(quat[3])) / den)
