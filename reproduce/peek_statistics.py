import locations
import csv
import gzip
import json
import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

EP = locations.ROOT / 'data' / 'episodes'
SETS = {
    'cf70': ('test_cf_spatial_70_79', 15, 10),
    'cfo2': ('test_cf_object_resampled', 10, 15),
    'neg2': ('test_negation_second', 9, 12),
}
ARMS = {'x': ('xvla_finetuned', 'xvla_deixis'), 'pi': ('pi05_finetuned', 'pi05_deixis')}
DRAWS = 10000
TAIL = DRAWS // 40


@lru_cache(None)
def table(name):
    with gzip.open(EP / (name + '.csv.gz'), 'rt', encoding='utf-8', newline='') as stream:
        return [dict(r, _t=name) for r in csv.DictReader(stream)]


def paired(pol, st):
    name, nt, ns = SETS[st]
    base, fixed = ARMS[pol]
    source = table(name)
    if st == 'cfo2' and pol == 'x':
        source = [
            r
            for t in ('data_matched_xvla_baseline', 'instruction_dropout_test')
            for r in table(t)
            if r['set'] == 'cf_object_test_resampled'
        ]
    groups = {
        'peek': [r for r in table('peek_style_test') if (r['policy'], r['set']) == (pol, st)],
        'baseline': [r for r in source if r['arm'] == base and 'cag' not in r['variant']],
        'deixis': [r for r in source if r['arm'] == fixed],
    }
    indexed = {}
    for arm, records in groups.items():
        by_key = {}
        for r in records:
            task, state, seed = r['task_id'], int(r['initial_state']), int(r['seed'])
            # The matched X-VLA baseline stores 100..114. Its job IDs use k00..k14.
            if st == 'cfo2' and r['_t'] == 'data_matched_xvla_baseline':
                state -= 100
            index = state - 70 if st == 'cf70' else state
            key = task, index, seed
            assert key not in by_key and 0 <= index < ns and seed in range(3), (arm, key)
            assert r['success'] in ('0', '1') and (st == 'neg2' or r['biased'] in ('0', '1'))
            if arm == 'peek':
                assert int(r['init_index']) == index and re.fullmatch('[a-f0-9]{64}', r['init_sha256'])
            else:
                suffix = f'__e{state:02d}' if st == 'cf70' else f'__k{index:02d}'
                assert r['episode_id'].endswith(suffix), (arm, key, r['episode_id'])
            by_key[key] = r
        assert len(by_key) == nt * ns * 3 and len({k[0] for k in by_key}) == nt
        indexed[arm] = by_key
    peek, baseline, deixis = (indexed[a] for a in ('peek', 'baseline', 'deixis'))
    assert peek.keys() == baseline.keys() == deixis.keys()
    assert len({row['init_sha256'] for row in peek.values()}) == nt
    for key, row in peek.items():
        for field in ('task', 'instruction', 'env_seed'):
            assert row[field] == baseline[key][field] == deixis[key][field], (pol, st, key, field)
        assert baseline[key]['episode_id'] == deixis[key]['episode_id']
        assert row['init_sha256'] == peek[(key[0], 0, 0)]['init_sha256']
    return indexed


@lru_cache(None)
def samples(n):
    rng = random.Random(0)
    return [bytes(rng.choices(range(n), k=n)) for _ in range(DRAWS)]


def interval(groups):
    # Every cluster in a given draw has the same size. Sum integer outcomes
    # before converting to points, keeping all three policy seeds together.
    (size,) = {len(g) for g in groups}
    totals = [sum(g) for g in groups]
    draws = sorted(sum(map(totals.__getitem__, ids)) for ids in samples(len(groups)))
    return [100 * draws[i] / (size * len(groups)) for i in (TAIL, DRAWS - TAIL - 1)]


def estimate(data, left, right=None, field='success'):
    states, tasks = defaultdict(list), defaultdict(list)
    for key, row in data[left].items():
        task, index, seed = key
        value = int(row[field]) - (int(data[right][key][field]) if right else 0)
        states[task, index].append(value)
        tasks[task].append(value)
    assert all(len(g) == 3 for g in states.values())
    # State IDs sort by zero-padded task and state. The task bootstrap
    # sorts the original task labels as strings (0, 1, 10, ..., 2, ...).
    ordered = sorted(states, key=lambda k: (k[0].zfill(2), k[1]))
    return dict(
        mean=100 * sum(map(sum, states.values())) / len(data[left]),
        state_ci95=interval([states[k] for k in ordered]),
        task_ci95=interval([tasks[t] for t in sorted(tasks)]),
        n_tasks=len(tasks),
    )


def summary():
    results = {}
    for pol in ARMS:
        for st in SETS:
            data = paired(pol, st)
            fields = ('success',) if st == 'neg2' else ('success', 'biased')
            methods = {a: {f: estimate(data, a, field=f) for f in fields} for a in data}
            diff = {'peek-' + a: {f: estimate(data, 'peek', a, f) for f in fields} for a in ('baseline', 'deixis')}
            seeds = {}
            for s in range(3):
                seeds[s] = {}
                for a, block in data.items():
                    rows = [r for k, r in block.items() if k[2] == s]
                    seeds[s][a] = {f: 100 * sum(int(r[f]) for r in rows) / len(rows) for f in fields}
            results[pol + '/' + st] = dict(n=len(data['peek']), seeds=seeds, methods=methods, diff=diff)
    return dict(sets=results)


if __name__ == '__main__':
    print(json.dumps(summary(), indent=2))
