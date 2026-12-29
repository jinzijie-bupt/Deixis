import locations
import collections, csv, gzip, json, random, sys
from pathlib import Path
from functools import lru_cache

ROOT = locations.ROOT
POL = ('X-VLA', 'pi0.5')
ARMS = dict(zip(POL, ('xvla_deixis', 'pi05_deixis')))
LANG = ('en', 'es', 'zh', 'de')
N = 10000


@lru_cache(None)
def read(name):
    path = ROOT / 'data' / name
    with gzip.open(path, 'rt', encoding='utf8', newline='') as f:
        return [dict(r, _t=name) for r in csv.DictReader(f)]


def select(name, **kw):
    return [r for r in read('episodes/' + name + '.csv.gz') if all(r[k] == str(v) for k, v in kw.items())]


def hits(rr, field='success'):
    assert rr and all(r[field] in ('1', '0') for r in rr)
    return sum(int(r[field]) for r in rr)


def pct(rr, field='success'):
    return 100 * hits(rr, field) / len(rr)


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
        g[cluster(x)].append(int(x['success']) - int(y['success']))
    return g


def interval(g, seed=0, mode='range', lower=250):
    groups = [(sum(g[k]), len(g[k])) for k in sorted(g)]
    m = len(groups)
    rng = random.Random(seed)
    dist = []
    for _ in range(N):
        sample = rng.choices(groups, k=m) if mode == 'choices' else (groups[rng.randrange(m)] for _ in range(m))
        a = b = 0
        for x, n in sample:
            a += x
            b += n
        dist.append(100 * a / b)
    dist.sort()
    return [100 * sum(x for x, n in groups) / sum(n for x, n in groups), dist[lower], dist[9749]]


@lru_cache(None)
def language():
    out = {}
    for pol in POL:
        for lang in LANG:
            base = select('language_validation', policy=pol, lang=lang, pointer='before')
            for ptr in ('short', 'multi0', 'multi1'):
                if ptr == 'multi1' and lang not in ('zh', 'de'):
                    continue
                q = select('language_validation', policy=pol, lang=lang, pointer=ptr)
                g = paired(q, base, ('episode_id', 'seed'), lambda r: r['episode_id'], ('env_seed',))
                ns = [sum(r['seed'] == str(i) for r in q) for i in range(3)]
                assert ns == [600, 300, 300] and len(g) == 600
                item = dict(seeds=ns, n=len(q), before=hits(base), after=hits(q), base_rate=pct(base), rate=pct(q))
                if ptr != 'short':
                    item['delta'] = interval(g)
                out[' '.join((pol, lang, ptr))] = item
    return out


@lru_cache(None)
def frames():
    groups = collections.defaultdict(list)
    for r in read('pointer_accuracy/language_pick.csv.gz'):
        groups[r['pointer'], r['kind'], r['lang']].append(r)
    out = {}
    for (ptr, kind, lang), rr in sorted(groups.items()):
        keys = keyed(rr, ('frame',))
        if kind != 'cfo':
            ref = keyed(groups['before', kind, lang], ('frame',))
            assert ref.keys() == keys.keys() and all(
                (v['subset'], v['excluded']) == (ref[k]['subset'], ref[k]['excluded']) for k, v in keys.items()
            )
        if kind == 'cf':
            s = [rr] + [[r for r in rr if r['subset'] == k] for k in ('bowl', 'other')]
        elif kind == 'nv':
            s = [
                [r for r in rr if r['subset'] == 'neg_pick' and r['excluded'] == '0'],
                [r for r in rr if r['subset'] == 'neg_contrast'],
            ]
        else:
            s = [rr]
            out[ptr + ' objects'] = {
                k: [hits(q, 'hit'), len(q)]
                for k in sorted(set(x['subset'] for x in rr))
                for q in [[x for x in rr if x['subset'] == k]]
            }
        out[' '.join((ptr, kind, lang))] = [[hits(q, 'hit'), len(q), pct(q, 'hit')] for q in s]
    return out


def second(data, ref, pol):
    q = select(data, policy=pol)
    base = (
        select('instruction_dropout_test', arm=ARMS[pol], set='cf_object_test_resampled')
        if data == 'base_second_object' and pol == 'X-VLA'
        else select(ref, arm=ARMS[pol])
    )
    g = paired(
        q,
        base,
        ('task_id', 'initial_state', 'seed'),
        lambda r: (int(r['task_id'].lstrip('T')), int(r['initial_state'])),
        ('env_seed',),
    )
    assert len(g) == (108 if data == "negation_second_seed" else 150) and all(len(xs) == 3 for xs in g.values())
    return dict(n=len(q), before=pct(base), after=pct(q), delta=interval(g, mode='choices'))


@lru_cache(None)
def bowls():
    out = {}
    for pol, arm in ARMS.items():
        a = select('three_bowl_closed_loop_test_balanced', arm=arm, restate='rw3')
        b = select(
            'three_bowl_closed_loop_test_balanced', arm=('xvla_finetuned' if pol == 'X-VLA' else 'pi05_finetuned')
        )
        for typ in ('single', 'joined'):
            x, y = ([r for r in rr if (r['rel_kind'] == 'conj') == (typ == 'joined')] for rr in (a, b))
            g = paired(x, y, ('state_id', 'slot', 'seed'), lambda r: r['state_id'], ('rel_kind',))
            out[pol + ' ' + typ] = dict(n=len(x), delta=interval(g, seed=20261130, lower=249))
    return out


def negation_base(pol):
    import negation

    # Pair each pointer with B on the same three policy seeds and 108 states.
    b = negation.rows('base', pol, 'base_pointer')
    a = []
    g = collections.defaultdict(list)
    for ptr in negation.NEW:
        run = negation.rows('method', pol, ptr)
        paired_run = paired(
            run,
            b,
            ('task_id', 'initial_state', 'seed'),
            lambda r: (r['task_id'], int(r['initial_state'])),
            ('env_seed',),
        )
        a.extend(run)
        for key, ds in paired_run.items():
            g[key].extend(ds)
    assert len(g) == 108 and all(len(q) == 9 for q in g.values())
    tasks = collections.defaultdict(list)
    for (task, st), values in sorted(g.items()):
        tasks[task].append(sum(values) / len(values))
    rng = random.Random(0)

    def ci(x):
        scores = sorted(100 * sum(rng.choices(x, k=len(x))) / len(x) for _ in range(N))
        return [scores[250], scores[9749]]

    def split(q, i):
        return [r for r in q if r['seed'] == str(i)]

    return dict(
        delta=pct(a) - pct(b),
        seeds=[pct(split(a, i)) - pct(split(b, i)) for i in range(3)],
        state=ci([sum(g[k]) / len(g[k]) for k in sorted(g)]),
        task=ci([sum(q) / len(q) for q in tasks.values()]),
        successes={k: hits([r for r in b if r['task_id'] == k]) for k in tasks},
    )


def instruction():
    out = {}
    for fam in ['CF-NEG', 'CF-ID', 'CF-REL', 'ID', 'all_cf']:

        def keep(r):
            return r['family'].startswith('CF-') if fam == 'all_cf' else r['family'] == fam

        q = [r for r in select('instruction_vlabench') if keep(r)]
        b = [r for r in select('vlabench_cf_test_80_99', arm='xvla_deixis_vlabench') if keep(r)]
        g = paired(q, b, ('family', 'primitive', 'k', 'seed'), lambda r: (r['family'], r['primitive'], int(r['k'])))
        assert len(g) == (300 if fam == 'all_cf' else 100) and all(len(v) == 3 for v in g.values())
        out[fam] = dict(
            before=pct(b),
            after=pct(q),
            delta=interval(g),
            n=len(q),
            no_grasp=[100 * sum(not v['first_stable_grasp'] for v in z) / len(z) for z in (q, b)],
        )
    return out


def summary():
    res = dict(language=language(), frames=frames(), three_bowls=bowls())
    for key, data, ref in [
        ('spatial', 'base_second_spatial', 'test_cf_spatial_70_79'),
        ('negation', 'negation_second_seed', 'test_negation_second'),
        ('object', 'base_second_object', 'test_cf_object_resampled'),
    ]:
        if (ROOT / ('data/episodes/' + data + '.csv.gz')).is_file() and select(data):
            res[key] = {pol: second(data, ref, pol) for pol in POL}
            # The manuscript defines pointer accuracy as in Table 1, pooled over
            # all three policy seeds. The X-VLA worker records the first query.
            a = select(data, policy='X-VLA')
            b = (
                select('instruction_dropout_test', arm=ARMS['X-VLA'], set='cf_object_test_resampled')
                if key == 'object'
                else select(ref, arm=ARMS['X-VLA'])
            )
            assert len(a) == len(b) == (324 if key == 'negation' else 450)
            res[key]['first_frame'] = [pct(rr, 'first_ref_hit') for rr in (b, a)]
            res[key]['pick_counts'] = [[hits(rr, 'first_ref_hit'), len(rr)] for rr in (b, a)]
    res['negation_base'] = {pol: negation_base(pol) for pol in POL}
    if (ROOT / 'data/episodes/instruction_vlabench.csv.gz').is_file():
        res['instruction'] = instruction()
    return res
