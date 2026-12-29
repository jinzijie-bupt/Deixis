import hashlib, json, re
import os
from pathlib import Path
import numpy as np

POLICY = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.'))))
SP = POLICY / 'spatial'
LIB = Path(str(Path(os.environ.get('DEIXIS_BENCH_ROOT', '.')) / 'LIBERO/libero/libero/bddl_files'))
TABLE_NAMES = ('main_table', 'kitchen_table', 'living_room_table', 'table', 'floor')
FIXTURE_CLS = {
    'flat_stove',
    'wooden_cabinet',
    'white_cabinet',
    'microwave',
    'wooden_two_layer_shelf',
    'wine_rack',
    'short_cabinet',
    'short_fridge',
    'desk_caddy',
    'basin_faucet',
    'slide_cabinet',
    'wooden_shelf',
}

WS_X, WS_Y = (-0.27, 0.20), (-0.20, 0.36)
SEP = 0.075


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def shas(s):
    return hashlib.sha256(s.encode()).hexdigest()


def cls(n):
    return re.sub(r'_\d+$', '', n)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_zaxis(q):
    w, x, y, z = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def make_env(bddl, seed=0, cam=256):
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=cam, camera_widths=cam)
    env.seed(seed)
    env.reset()
    return env


def movable(env):
    E = env.env
    return [n for n in E.objects_dict if cls(n) not in FIXTURE_CLS]


def fixtures(env):
    E = env.env
    return [n for n in E.obj_body_id if n not in E.objects_dict or cls(n) in FIXTURE_CLS]


def render_all(env):

    import robosuite.utils.camera_utils as CU

    sim = env.sim
    m = sim.model
    E = env.env
    names = sorted(E.obj_body_id)
    bids = [E.obj_body_id[n] for n in names]
    root2k = {int(m.body_rootid[b]): k + 1 for k, b in enumerate(bids)}
    geom2k = np.zeros(m.ngeom, np.uint8)
    for gi in range(m.ngeom):
        geom2k[gi] = root2k.get(int(m.body_rootid[m.geom_bodyid[gi]]), 0)
    rgb, d = sim.render(width=256, height=256, camera_name='agentview', depth=True)
    dep = np.clip(np.round(CU.get_real_depth_map(sim, d) * 1000.0), 0, 65535).astype(np.uint16)
    s = sim.render(width=256, height=256, camera_name='agentview', segmentation=True)
    gid = s[..., 1]
    geom = (s[..., 0] == 5) & (gid >= 0) & (gid < m.ngeom)
    seg = np.where(geom, geom2k[np.clip(gid, 0, m.ngeom - 1)], 0).astype(np.uint8)
    M = np.asarray(CU.get_camera_transform_matrix(sim, 'agentview', 256, 256), np.float64)
    return np.ascontiguousarray(rgb), dep, seg, names, M


def mv(a):
    return np.ascontiguousarray(a[::-1, ::-1])


def label_point(mask, min_px=15):
    ys, xs = np.nonzero(mask)
    if len(xs) < min_px:
        return None
    cx, cy = xs.mean(), ys.mean()
    if not mask[int(round(cy)), int(round(cx))]:
        k = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
        cx, cy = float(xs[k]), float(ys[k])
    return float(cx), float(cy), int(len(xs))


def project_px(M, P):
    P = np.asarray(P, np.float64)
    h = np.concatenate([P, np.ones(P.shape[:-1] + (1,))], -1) @ np.asarray(M).T
    return np.stack([255.0 - h[..., 0] / h[..., 2], h[..., 1] / h[..., 2]], -1)


def body_pos(env, n):
    return np.array(env.sim.data.body_xpos[env.env.obj_body_id[n]], np.float64)


def body_quat(env, n):
    return np.array(env.sim.data.body_xquat[env.env.obj_body_id[n]], np.float64)


def set_free(env, n, pos, quat):
    sim = env.sim
    j = f'{n}_joint0'
    sim.data.set_joint_qpos(j, np.r_[pos, quat])
    sim.data.set_joint_qvel(j, np.zeros(6))


def settle(env, n=30):

    a = np.zeros(7)
    a[-1] = -1.0
    for _ in range(n):
        env.step(a)
    env.sim.forward()


def contacts(env):

    sim = env.sim
    m = sim.model
    d = sim.data
    E = env.env
    r2n = {int(m.body_rootid[b]): n for n, b in E.obj_body_id.items()}
    out = set()
    for i in range(int(d.ncon)):
        c = d.contact[i]
        ra, rb = int(m.body_rootid[m.geom_bodyid[c.geom1]]), int(m.body_rootid[m.geom_bodyid[c.geom2]])
        na = r2n.get(ra, m.body_id2name(ra) or '')
        nb = r2n.get(rb, m.body_id2name(rb) or '')
        out.add((na, nb))
        out.add((nb, na))
    return out


def support_facts(env, cab_top_z, mov):

    C = contacts(env)
    F = []
    for x in mov:
        px = body_pos(env, x)
        partners = [y for (a, y) in C if a == x and y in env.env.obj_body_id and y != x]
        for y in partners:
            py = body_pos(env, y)
            if cls(y) == 'wooden_cabinet':
                if px[2] >= cab_top_z - 0.01:
                    F.append(('On', x, y))
                else:
                    F.append(('In', x, f'{y}_top_region'))
            elif px[2] > py[2] + 0.005:
                F.append(('On', x, y))
    return F


def table_contact(env, x):
    return any(a == x and any(t in b for t in TABLE_NAMES) for (a, b) in contacts(env))


def upright(env, n, q_ref):
    z0 = quat_zaxis(q_ref)
    z1 = quat_zaxis(body_quat(env, n))
    return float(np.degrees(np.arccos(np.clip(z0 @ z1, -1, 1)))) < 25.0


def finger_axis(env):

    sim = env.sim
    m = sim.model
    ids = [
        i
        for i in range(m.nbody)
        if 'finger' in (m.body_id2name(i) or '')
        and (
            'left' in m.body_id2name(i)
            or 'right' in m.body_id2name(i)
            or 'finger1' in m.body_id2name(i)
            or 'finger2' in m.body_id2name(i)
        )
    ]
    P = [sim.data.body_xpos[i] for i in ids]
    if len(P) < 2:
        return None
    v = np.asarray(P[0] - P[-1])[:2]
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def object_cloud(dep_raw, seg_raw, k, M):

    ys, xs = np.nonzero(seg_raw == k)
    if len(xs) == 0:
        return np.zeros((0, 3))
    z = dep_raw[ys, xs].astype(np.float64) / 1000.0
    ok = z > 0
    ys, xs, z = ys[ok], xs[ok], z[ok]
    Mi = np.linalg.inv(M)

    rr = 255 - ys
    H = np.stack([xs * z, rr * z, z, np.ones_like(z)], 0)
    return (Mi @ H)[:3].T
