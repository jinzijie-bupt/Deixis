"""Episode outcomes and paired percentile intervals in percentage points."""

import collections
import random

N = 10000


def score_episode(env, job, bench, done, touched=None):
    """Score LIBERO-CF conditions or a PRO goal, including paired distractors."""
    if bench == "pro":
        other = job.get("distractor")
        if other:
            return dict(
                success=bool(env.env._check_success()),
                biased=bool(env.env._eval_predicate(["on", other, job["dest"]])),
            )
        return {"success": bool(done)}
    conditions, target = job["conditions"], job["faithful"]
    results = env.evaluate_conditions(conditions)
    return dict(
        conditions=conditions,
        cond_success={k: bool(v) for k, v in results.items()},
        cond_touch=touched,
        success=bool(results[target]),
        faithful_touch=touched[target],
        biased=any(bool(results[k]) for k in conditions if k != target),
    )


def keyed(rr, fields):
    out = {tuple(r[f] for f in fields): r for r in rr}
    assert len(out) == len(rr) > 0
    return out


def paired(a, b, fields, cluster, also=()):
    left, right = keyed(a, fields), keyed(b, fields)
    assert left.keys() == right.keys()
    g = collections.defaultdict(list)
    for k, x in left.items():
        y = right[k]
        assert all(x[v] == y[v] for v in also)
        g[cluster(x)].append(int(x["success"]) - int(y["success"]))
    return g


def interval(g, seed=0, mode="range", lower=250):
    groups = [(sum(g[k]), len(g[k])) for k in sorted(g)]
    m = len(groups)
    rng = random.Random(seed)
    dist = []
    for _ in range(N):
        sample = rng.choices(groups, k=m) if mode == "choices" else (groups[rng.randrange(m)] for _ in range(m))
        a = b = 0
        for x, n in sample:
            a += x
            b += n
        dist.append(100 * a / b)
    dist.sort()
    return [100 * sum(x for x, n in groups) / sum(n for x, n in groups), dist[lower], dist[9749]]


def paired_bootstrap(
    left,
    right,
    fields=("task_id", "initial_state", "seed"),
    cluster=None,
    also=("env_seed",),
    seed=0,
):
    """Pointer contrasts in Table 8. Sample states with all policy seeds together."""
    if cluster is None:

        def cluster(row):
            return int(str(row["task_id"]).lstrip("T")), int(row["initial_state"])

    return interval(paired(left, right, fields, cluster, also), seed, mode="choices")
