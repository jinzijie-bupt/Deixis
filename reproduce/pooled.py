import collections
import json
import sys
from functools import lru_cache
from pathlib import Path
import pointer_seeds as ps
from outcomes import ARMS, POL, ROOT, hits, keyed, pct, select

import np_pcg64 as pcg


def pooled(task, arm):
    """Attach identifiers from pointer 1 only after matching the three runs."""
    (pol,) = [p for p in POL if ARMS[p] == arm]
    first, *extra = ps.runs(task, pol)
    lookup = keyed(first, ps.KEY)
    out = [dict(x, ptr=1) for x in first]
    for j, rows in enumerate(extra, 2):
        group = keyed(rows, ps.KEY)
        assert group.keys() == lookup.keys()
        for k, x in group.items():
            ref = lookup[k]
            assert x['env_seed'] == ref['env_seed']
            out.append(dict(x, ptr=j, task=ref['task'], group=ref['group'], episode_id=ref['episode_id'], arm=arm))
    return out


@lru_cache(None)
def draws(size, task_count):
    # State samples first, then whole tasks from the same PCG64 stream.
    # Reuse the draws for contrasts with identical sorted cluster sizes.
    from array import array

    g = pcg.Generator(0)
    return tuple([array('B', g.integers(m, m)) for _ in range(10000)] for m in (size, task_count))


def contrast(left, right):
    a, b = [keyed(rows, ps.KEY) for rows in (left, right)]
    assert a.keys() == b.keys()
    states = collections.defaultdict(list)
    for k, x in a.items():
        assert x['env_seed'] == b[k]['env_seed']
        states[ps.state(x)].append(int(x['success']) - int(b[k]['success']))
    assert all(len(x) == 3 for x in states.values())
    tasks = collections.defaultdict(list)
    for state, ds in states.items():
        tasks[state[0]].extend(ds)

    def interval(groups, indices):
        vals = [sum(groups[k]) for k in sorted(groups)]
        (n,) = {len(ds) for ds in groups.values()}
        samples = [100 * sum(vals[i] for i in ids) / (n * len(vals)) for ids in indices]
        return [pcg.quantile(samples, p) for p in (0.025, 0.975)]

    s, t = draws(len(states), len(tasks))
    return dict(change=pct(left) - pct(right), states=interval(states, s), tasks=interval(tasks, t))


def relation_counts():
    training = collections.Counter()
    for row in json.loads((ROOT / 'data/negated_training_relations.json').read_bytes()):
        training[row['relation'], tuple(sorted(row['landmarks']))] += row['n']
    result = {}
    for row in ps.runs('third', 'X-VLA')[0]:
        text = row['instruction'].lower().split(' not ')[1].split(' and place')[0]
        text = text.replace('cookies box', 'cookie box').replace('top layer', 'top drawer')
        rel, names = text.split(' the ', 1)
        if rel == 'in':
            rel, names = text.rsplit(' the ', 1)
        key = (rel, tuple(sorted(names.split(' and the '))))
        tid = row['task_id']
        if tid in result:
            assert result[tid]['relation'] == text
        result[tid] = dict(relation=text, training=training[key])
    return result


def completion():
    ref = None
    result = {}
    for arm in ('pi05_finetuned_vlabench', 'pi05_deixis_vlabench'):
        rr = select(
            'vlabench_cf_test_80_99' + ('_pi05_deixis_vlabench' if arm == 'pi05_deixis_vlabench' else ''), arm=arm
        )
        rr = [r for r in rr if r['family'].startswith('CF-')]
        keys = keyed(rr, ('family', 'primitive', 'k', 'seed'))
        if result:
            assert keys.keys() == ref
        ref = keys.keys()
        result[arm] = {}
        for pick in (True, False):
            sub = [x for x in rr if (x['primitive'] in ('add_condiment', 'select_drink')) == pick]
            result[arm]['pick' if pick else 'other'] = [hits(sub), len(sub), len({x['primitive'] for x in sub})]
    return result
