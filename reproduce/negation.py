import locations
import csv, gzip, json, hashlib, sys
from pathlib import Path
from functools import lru_cache
from collections import defaultdict

ROOT = locations.ROOT
EXP = ROOT / 'experiments/negation_third'
DATA = ROOT / 'data/episodes'
HEAD = 'group policy seed pointer task state success first_pick_on_target'.split()
POL = {'X-VLA': 'x', 'pi0.5': 'pi', 'x': 'x', 'pi': 'pi'}
NEW = ('reworded_seed0', 'reworded_seed1', 'reworded_seed2')
OLD = ('original_seed0', 'original_seed1', 'original_seed2')
ARMS = {'x': 'xvla_deixis', 'pi': 'pi05_deixis'}
LABELS = dict(
    zip(
        NEW + OLD,
        (
            'negation_reworded_s0',
            'negation_reworded_s1',
            'negation_reworded_s2',
            'negation_original_s0',
            'negation_original_s1',
            'negation_original_s2',
        ),
    )
)


def jsonfile(p):
    return json.loads(p.read_bytes())


@lru_cache(None)
def records():
    jobs = {(j['task_key'], str(j['init_index'])): j for j in jsonfile(EXP / 'jobs.json')}
    assert len(jobs) == 108
    out = defaultdict(list)
    path = DATA / 'negation_third.csv.gz'
    with gzip.open(path, 'rt', encoding='utf8', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == HEAD
        for r in reader:
            g, p, k, t, i = [r[x] for x in ('group', 'policy', 'pointer', 'task', 'state')]
            assert r['success'] in ('0', '1') and p in ARMS
            job = jobs[t, i]
            hit = r['first_pick_on_target']
            assert hit in (('0', '1') if p == 'x' and g == 'method' else ('',))
            out[g, p, k].append(
                dict(
                    r,
                    _t=path.name,
                    task_id=t,
                    initial_state=i,
                    first_ref_hit=hit,
                    source_run=g + '_' + p + '_' + k + '_' + r['seed'],
                    arm=ARMS[p],
                    episode_id=job['id'],
                    env_seed=str(job['env_seed']),
                    instruction=job['instruction'],
                )
            )
    expected = {('method', p, k) for p in ARMS for k in LABELS}
    expected.update((g, p, k) for p in ARMS for g, k in [('ft', 'no_pointer'), ('base', 'base_pointer')])
    expected.update(
        (g, 'x' if g.startswith('X') else 'pi', '')
        for g in ('Pi05_matched', 'Pi05_rewrite', 'Xvla_matched', 'Xvla_rewrite', 'Xvla_warp')
    )
    assert set(out) == expected
    grid = {(t, i, str(s)) for t, i in jobs for s in range(3)}
    for key, rs in out.items():
        assert len(rs) == len(grid) and {(r['task'], r['state'], r['seed']) for r in rs} == grid, key
    return dict(out)


def rows(group, policy, pointer=None):
    candidates = [
        rs
        for (g, p, k), rs in records().items()
        if g == group and p == POL[policy] and (pointer is None or k == pointer)
    ]
    assert len(candidates) == 1, (group, policy, pointer)
    return candidates[0]
