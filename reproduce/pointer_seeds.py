import negation as neg
import json, sys, collections
from pathlib import Path
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from outcomes import ROOT, select, read, paired, interval, keyed, POL, ARMS, hits, pct

SOURCES = {
    'spatial': ('test_cf_spatial_70_79', 'base_second_spatial', 'base_third_spatial'),
    'object': ('test_cf_object_resampled', 'base_second_object', 'base_third_object'),
    'negation': ('test_negation_second', 'negation_second_seed', 'negation_third_seed'),
}
KEY = ('task_id', 'initial_state', 'seed')


def state(r):
    return int(r['task_id'].lstrip('T')), int(r['initial_state'])


@lru_cache(None)
def runs(task, policy):
    if task in ('third', 'before'):
        return [neg.rows('method', policy, k) for k in (neg.NEW if task == 'third' else neg.OLD)]
    a, b, c = SOURCES[task]
    ref = (
        select('instruction_dropout_test', arm=ARMS[policy], set='cf_object_test_resampled')
        if task == 'object' and policy == 'X-VLA'
        else select(a, arm=ARMS[policy])
    )
    sets = [ref, select(b, policy=policy), select(c, policy=policy)]
    for group in sets:
        keyed(group, KEY)
        assert len(group) == (324 if task == 'negation' else 450)
        assert {r['seed'] for r in group} == {'0', '1', '2'}
    return sets


def noun_pairs():
    data = read('pointer_accuracy/noun_queries.csv.gz')
    keyed(data, ('pointer', 'shard', 'row', 'wording'))
    out = []
    common = None
    for index in sorted({r['pointer'] for r in data}):
        rr = [r for r in data if r['pointer'] == index and r['role'] == 'negative' and r['excluded'] == '0']
        a, b = [keyed([x for x in rr if x['wording'] == v], ('shard', 'row')) for v in ('plain', 'akita')]
        assert a.keys() == b.keys()
        if out:
            assert common == {k: v['instruction'] for k, v in a.items()}
        else:
            common = {k: v['instruction'] for k, v in a.items()}
        assert all(
            'black bowl' in x['instruction']
            and x['instruction'].replace('black bowl', 'akita black bowl') == b[k]['instruction']
            for k, x in a.items()
        )
        n = len(a)
        m0, m1 = [hits(list(group.values()), 'hit') for group in (a, b)]
        out.append(
            dict(
                pointer=int(index),
                n=n,
                plain=m0,
                akita=m1,
                before=100 * m0 / n,
                after=100 * m1 / n,
                change=100 * (m1 - m0) / n,
            )
        )
    return out


def table():
    out = {}
    for task in (*SOURCES, 'third', 'before'):
        report = out[task] = {}
        for policy in POL:
            groups = runs(task, policy)
            d = report[policy] = dict(
                total=len(groups[0]),
                successes=[hits(g) for g in groups],
                rates=[pct(g) for g in groups],
                mean=pct(sum(groups, [])),
                changes=[],
            )
            if task in ('spatial', 'object'):
                d.update(wrong=[hits(g, 'biased') for g in groups], wrong_mean=pct(sum(groups, []), 'biased'))
            for more in groups[1:]:
                g = paired(more, groups[0], KEY, state, ('env_seed',))
                assert all(len(ds) == 3 for ds in g.values())
                d['changes'].append(interval(g, mode='choices'))
            if policy == 'X-VLA':
                report['On target'] = dict(
                    total=len(groups[0]),
                    hits=[hits(g, 'first_ref_hit') for g in groups],
                    rates=[pct(g, 'first_ref_hit') for g in groups],
                    mean=pct(sum(groups, []), 'first_ref_hit'),
                )
            if task == 'object':
                d['objects'] = {}
                for name in ['tomato_sauce', 'alphabet_soup', 'bbq_sauce']:
                    (k,) = {r['task_id'] for r in groups[0] if name in r['task']}
                    subsets = [[r for r in g if r['task_id'] == k] for g in groups]
                    assert all(len(v) == 45 for v in subsets)
                    d['objects'][name] = [hits(v) for v in subsets]
            if task == 'negation':
                d['tasks'] = {
                    tid: [hits([r for r in g if r['task_id'] == tid]) for g in groups]
                    for tid in sorted({r['task_id'] for r in groups[0]})
                }
                if policy == 'X-VLA':
                    d['third_pick'] = {}
                    for tid in d['tasks']:
                        q = [r for r in groups[2] if r['task_id'] == tid]
                        (landmark,) = {r['landmark'] for r in q}
                        d['third_pick'][tid] = dict(
                            landmark=landmark,
                            correct=hits(q, 'first_ref_hit'),
                            ramekin=hits(q, 'first_ramekin'),
                            total=len(q),
                        )
    return out


@lru_cache(None)
def compute():
    return dict(table=table(), nouns=noun_pairs())
