import numpy as np


def depth_height(uv, dep, M):
    DEPTH_Z = True
    xi, yi = int(np.clip(round(uv[0] * 256 - 0.5), 0, 255)), int(np.clip(round(uv[1] * 256 - 0.5), 0, 255))
    z0 = None
    zsrc = 'none'
    if DEPTH_Z:
        w = dep[max(0, yi - 1) : yi + 2, max(0, xi - 1) : xi + 2]
        w = w[w > 0]
        if len(w):
            dm = float(np.median(w)) / 1000.0
            z0 = float(
                (np.linalg.inv(M) @ np.array([(255 - (uv[0] * 256 - 0.5)) * dm, (uv[1] * 256 - 0.5) * dm, dm, 1.0]))[2]
            )
            zsrc = 'depth'
    return z0


def role(last_grip, PLACE=True):
    closed = last_grip > 0.5
    role = 'place' if (closed and PLACE) else 'pick'
    return role


def restore(chunk, o):
    chunk[:, :3] += o
    return chunk


def score(env, job, bench, done, touched):
    rec, RUN, r = {}, {}, {'done': done}
    DIS = job.get('distractor')
    if bench == 'pro' and DIS:
        rec.update(
            success=bool(env.env._check_success()), biased=bool(env.env._eval_predicate(['on', DIS, job['dest']]))
        )
    elif bench == 'pro':
        rec['success'] = bool(r['done'])
    if bench != 'pro':
        res = env.evaluate_conditions(job['conditions'])
        others = [c for c in job['conditions'] if c != job['faithful']]
        rec.update(
            conditions=job['conditions'],
            cond_success={c: bool(v) for c, v in res.items()},
            cond_touch=touched,
            success=bool(res[job['faithful']]),
            faithful_touch=touched[job['faithful']],
            biased=any(bool(res[c]) for c in others),
        )
    return rec
