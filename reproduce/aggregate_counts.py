import locations
import collections, json, random
from pathlib import Path
from fractions import Fraction

DATA = json.loads((locations.ROOT / 'data/aggregate_counts.json').read_bytes())


def rows(name, **kwargs):
    out = []
    for block in DATA['groups'][name]:
        if any(block[k] != v for k, v in kwargs.items() if k not in ('cell', 'task_id')):
            continue
        cells = kwargs.get('cell', block['cell'])
        if block['cell'] not in (cells if isinstance(cells, (list, tuple)) else [cells]):
            continue
        for i, (task, state, hits, first) in enumerate(block['counts']):
            if 'task_id' in kwargs and task != kwargs['task_id']:
                continue
            out.append(
                dict(
                    block,
                    task_id=task,
                    task=task,
                    episode_id=(block['cell'], i),
                    initial_state=state,
                    success=hits,
                    first_ref_hit=first,
                    _t=name,
                    cluster_size=3,
                )
            )
    return out


def margins(group):
    parts = {r['cell']: r['seeds'] for r in group}
    v = [sum(k) for k in zip(*parts.values())]
    assert sum(v) == sum(r['success'] for r in group)
    return v


def contrast(A, B, seed=20261130, reverse=False):
    """Compute seed differences from the margins and bootstrap sorted cluster totals."""
    assert len(A) == len({r['episode_id'] for r in A})
    if 'cluster_size' in B[0]:
        assert [r['episode_id'] for r in A] == [r['episode_id'] for r in B]
        other = [r['success'] for r in B]
        per = margins(B)
    else:
        b = collections.Counter()
        per = [0] * 3
        for r in B:
            b[r['cell'], r['episode_id']] += int(r['success'])
            per[int(r['seed'])] += int(r['success'])
        assert len(B) == 3 * len(b) == 3 * len(A)
        other = [b[k] for k in sorted(b)]
    sign = -1 if reverse else 1
    vals = [sign * (r['success'] - n) for r, n in zip(A, other)]
    seeds = [Fraction(100 * sign * (x - y), len(A)) for x, y in zip(margins(A), per)]

    def boot(cluster):
        groups = collections.defaultdict(list)
        for r, x in zip(A, vals):
            groups[cluster(r)].append(x)
        counts = [(sum(groups[k]), 3 * len(groups[k])) for k in sorted(groups)]
        rng = random.Random(seed)
        est = []
        for _ in range(10000):
            h, n = map(sum, zip(*(counts[rng.randrange(len(counts))] for _ in counts)))
            est.append((100 * h / n, h, n))
        est.sort()
        return tuple(Fraction(100 * est[i][1], est[i][2]) for i in (249, 9749)), len(counts)

    states, ns = boot(lambda r: r['episode_id'])
    tasks, nt = boot(lambda r: (r['cell'], r['task']))
    return dict(
        d=Fraction(100 * sum(vals), len(A) * 3),
        seeds=tuple(seeds),
        states=states,
        tasks=tasks,
        n_pairs=3 * len(A),
        n_states=ns,
        n_tasks=nt,
    )


def as_float(A, B):
    s = contrast(A, B)
    return (
        float(s['d']),
        [float(x) for x in s['seeds']],
        *map(float, s['states']),
        s['n_states'],
        *map(float, s['tasks']),
        s['n_tasks'],
    )
