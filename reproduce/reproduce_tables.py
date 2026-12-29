import argparse, ast, collections, csv, gzip, io, json, math, random, re, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from locations import ROOT, CODE, SETTINGS

sys.path.insert(0, str(HERE))
import aggregate_counts as history

import outcomes as current
import pooled as study
import negation as neg3

import peek_statistics as peek
import np_pcg64 as NPG

EP, TBD, PA = ROOT / 'data/episodes', ROOT / 'three_bowls/data', ROOT / 'data/pointer_accuracy'
import extract_paper_values

PV = extract_paper_values.main()
K3 = (0, 1, 2)
_cache = {}


# ------------------------------------------------------------------------------------------------ data access
def load(name):
    if name not in _cache:
        _cache[name] = list(
            csv.DictReader(io.StringIO(gzip.decompress((EP / f'{name}.csv.gz').read_bytes()).decode('utf-8')))
        )
    return _cache[name]


def rows(table, seeds=K3, where=None, **f):
    if table in history.DATA['groups']:
        # One row per state, with separate totals for each seed.
        assert seeds in (K3, None, (0,))
        return [r for r in history.rows(table, **f) if where is None or where(r)]
    if table == 'vlabench_cf_test_80_99' and f.get('arm') == 'pi05_deixis_vlabench':
        table += '_pi05_deixis_vlabench'
    out = []
    for r in load(table):
        if seeds is not None and 'seed' in r and r['seed'] != '' and int(r['seed']) not in seeds:
            continue
        ok = True
        for k, v in f.items():
            x = r[k]
            if callable(v):
                ok = v(x)
            elif isinstance(v, (tuple, list, set)):
                ok = x in {str(i) for i in v}
            else:
                ok = x == str(v)
            if not ok:
                break
        if ok and (where is None or where(r)):
            out.append(dict(r, _t=table))
    return out


class V:
    """a recomputed value with the rows it came from"""

    def __init__(self, value, rs=(), note=''):
        self.value, self.rows, self.note = value, list(rs), note

    def sources(self):
        c = collections.Counter(
            (r['_t'], r.get('source_run', r.get('eval_worker', ''))) for r in self.rows if '_t' in r
        )
        by = collections.defaultdict(list)
        for (t, s), n in c.items():
            by[t].append(s)
        return '; '.join(
            f'{t}: {len(v)} run(s) [{", ".join(sorted(v)[:3])}{", ..." if len(v) > 3 else ""}], n={sum(c[(t, s)] for s in v)}'
            for t, v in sorted(by.items())
        )


def rate(rs, field='success'):
    if rs and isinstance(rs, list) and 'cluster_size' in rs[0]:
        return V(
            100.0 * sum(r[field] for r in rs) / sum(r['cluster_size'] for r in rs),
            rs,
            'state totals across three seeds',
        )
    v = [int(r[field]) for r in rs if r[field] != '']
    return V(100.0 * sum(v) / len(v) if v else None, rs)


def count(rs, field='success'):
    return V(sum(int(r[field]) for r in rs if r[field] != ''), rs)


def P(table, field='success', **f):
    return rate(rows(table, **f), field)


def U(*parts, field='success'):
    rs = [r for p in parts for r in p]
    return rate(rs, field)


def diff(a, b, scale=1.0):
    return V(None if a.value is None or b.value is None else a.value - b.value, a.rows + b.rows)


def notcag(v):
    return 'cag' not in v


def iscag(v):
    return 'cag' in v


# ------------------------------------------------------------------------------------------------ expected values
TABLE_RESULTS = collections.defaultdict(list)
COVER = set()


def exp_table(label, row, col, k=0, c0=None):
    for i, r in enumerate(PV['tables'][label]['rows']):
        if r['row'] == row and (c0 is None or r['cells'][0] == c0):
            n = r['nums'][col]
            COVER.add((label, i, col, k))
            return n[k] if len(n) > k else None
    raise KeyError((label, row, c0))


def uncovered():
    """table numbers of the paper that no comparison above uses (tables listed as not holding outcome numbers excepted)"""
    skip = set()
    out = []
    for lab, t in PV['tables'].items():
        if lab in skip:
            continue
        for i, r in enumerate(t['rows']):
            for c, ns in enumerate(r['nums']):
                for k, n in enumerate(ns):
                    if (lab, r['row'], c, k) in ABSENT:
                        continue
                    if (lab, i, c, k) not in COVER:
                        out.append((lab, r['row'], r['cells'][0] if r['cells'] else '', c, k, n))
    return out


USED = set()
WORDS = {
    w: str(i)
    for i, w in enumerate(
        'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen'.split()
    )
}


def exp_text(key, k):
    """the k-th captured number; numbers the paper writes as words ("Five episodes") are converted"""
    USED.add(key)
    v = PV['text'][key]['values']
    return None if v is None else WORDS.get(v[k].lower(), v[k].replace(',', ''))


WORDS.update(none="0", forty="40", twenty="20", fifth="5")
RES, UNBACKED = [], []


def tol(e):
    if 'e-' in e:
        return 1e-12
    d = len(e.split('.')[1]) if '.' in e else 0
    return 0.5 * 10**-d + 1e-6


def record(key, e, fn, kind='value'):
    try:
        v = fn()
    except Exception as ex:  # noqa: BLE001
        v = V(None, note=f'{type(ex).__name__}: {ex}')
    if not isinstance(v, V):
        v = V(v)
    if e is None:
        st = 'NO PAPER VALUE'
    elif v.value is None:
        st = 'NOT COMPUTED'
    else:
        d = abs(v.value - float(e))
        st = 'OK' if d <= tol(e) else 'MISMATCH'
    RES.append(dict(key=key, paper=e, value=v.value, status=st, sources=v.sources(), note=v.note))


def T(label, row, col, colname, fn, k=0, c0=None, kind='value'):
    rn = row + (f' [{c0}]' if c0 is not None else '')
    try:
        e = exp_table(label, row, col, k, c0)
    except KeyError:
        RES.append(
            dict(
                key=f'{label} row "{rn}" {colname}',
                paper=None,
                value=None,
                status='ROW NOT FOUND IN PAPER',
                sources='',
                note='',
            )
        )
        return
    if e is None:
        return  # the paper prints "--" in this cell
    record(f'{label} row "{rn}" {colname}', e, fn, kind)
    row_id = next(
        i for i, t in enumerate(PV['tables'][label]['rows']) if t['row'] == row and (c0 is None or t['cells'][0] == c0)
    )
    TABLE_RESULTS[label, row_id, col, k].append(RES[-1])


def X(key, k, what, fn, kind='value'):
    record(f'text "{key}" #{k + 1} ({what})', exp_text(key, k), fn, kind)


def F(key, e, fn):
    record(key, None if e is None else str(e), fn)


def UB(key, why):
    UNBACKED.append((key, why))


def phrase(key):

    if key not in PV['text'] and key.endswith(' (phrase)'):
        key = key[: -len(' (phrase)')]
    v = PV['text'][key]
    USED.add(key)
    assert v['values'] is not None, ('sentence not found in the paper source', key)
    return v['context']


def band(key, paper, v, lo, hi, rs, note=''):
    """a statement in words, checked against the range of values the words cover (printed in the paper column)"""
    RES.append(
        dict(
            key=key,
            paper=paper,
            value=v,
            status='OK' if v is not None and lo <= v <= hi else 'MISMATCH',
            sources=V(0, rs).sources(),
            note=note,
        )
    )


def truth(key, paper, ok, value, rs, note=''):
    """a statement in words that the read-out tests as true / false"""
    RES.append(
        dict(
            key=key,
            paper=paper,
            value=value,
            status='OK' if ok else 'MISMATCH',
            sources=V(0, rs).sources() if not isinstance(rs, str) else rs,
            note=note,
        )
    )


# ------------------------------------------------------------------------------------------------ statistics
def pairs(A, B, field='success', key=lambda r: (r['seed'], r['episode_id'])):
    if 'ptr' in A[0]:
        groups = collections.defaultdict(list)
        for x in A:
            row = x.copy()
            groups[row.pop('ptr')].append(row)
        assert set(groups) == {1, 2, 3}
        return [p for group in groups.values() for p in pairs(group, B, field, key)]
    a = {key(r): r for r in A}
    b = {key(r): r for r in B}
    ks = sorted(set(a) & set(b))
    assert len(ks) == len(a) == len(b), ('unpaired episodes', len(a), len(b), len(ks))
    return [(a[k], b[k], int(a[k][field]), int(b[k][field])) for k in ks]


def boot(P_, cluster, seed=20261130, n=10000):
    g = collections.defaultdict(list)
    for p in P_:
        g[cluster(p[0])].append(p[2] - p[3])
    ks = sorted(g)
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        s = [g[ks[rng.randrange(len(ks))]] for _ in ks]
        bs.append(100.0 * sum(map(sum, s)) / sum(map(len, s)))
    bs.sort()
    return bs[249], bs[9749], len(ks)


def mcnemar_one_sided(P_):
    x = sum(a and not b for _, _, a, b in P_)
    y = sum(b and not a for _, _, a, b in P_)
    m = x + y
    return sum(math.comb(m, i) for i in range(x, m + 1)) / 2**m if m else 1.0


def ci_row(label, A, B, state, task, seed=20261130, field='success', seed_of_paper=None):
    rs = A + B
    if 'cluster_size' in A[0]:
        d, seeds, lo, hi, ns, tl, th, nt = history.as_float(A, B)
    else:
        P_ = pairs(A, B, field)
        d = 100.0 * sum(x - y for *_, x, y in P_) / len(P_)
        lo, hi, ns = boot(P_, state, seed)
        tl, th, nt = boot(P_, task, seed)
        seeds = []
        for k in K3:
            Q = [p for p in P_ if p[0]['seed'] == str(k)]
            seeds.append(100.0 * sum(x - y for *_, x, y in Q) / len(Q))
    T('tab:ci', label[0], label[1] + 0, label[2] + ' Delta', lambda: V(d, rs))
    for k in K3:
        T('tab:ci', label[0], label[1] + 1, label[2] + f'seed {k}', lambda: V(seeds[k], rs), k=k)
    T(
        'tab:ci',
        label[0],
        label[1] + 2,
        label[2] + f'states 95% low ({ns} states, rng {seed})',
        lambda: V(lo, rs),
        k=0,
        kind='boot',
    )
    T(
        'tab:ci',
        label[0],
        label[1] + 2,
        label[2] + f'states 95% high ({ns} states, rng {seed})',
        lambda: V(hi, rs),
        k=1,
        kind='boot',
    )
    lo, hi = tl, th
    T(
        'tab:ci',
        label[0],
        label[1] + 3,
        label[2] + f'tasks 95% low ({nt} tasks, rng {seed})',
        lambda: V(lo, rs),
        k=0,
        kind='boot',
    )
    T(
        'tab:ci',
        label[0],
        label[1] + 3,
        label[2] + f'tasks 95% high ({nt} tasks, rng {seed})',
        lambda: V(hi, rs),
        k=1,
        kind='boot',
    )


def ci_row_a4(label, a, rb):

    d, (sl, sh), (tl, th), rs = a4_contrast(a, None, 'cfo2', ra=dt_arm(a, 'cfo2'), rb=rb)
    T('tab:ci', label, 0, 'Delta', lambda: V(d, rs))
    ra = dt_arm(a, 'cfo2')
    P_ = pairs(ra, rb, 'success')
    for k in K3:
        Q = [p for p in P_ if p[0]['seed'] == str(k)]
        T('tab:ci', label, 1, f'seed {k}', lambda Q=Q: V(100.0 * sum(x - y for *_, x, y in Q) / len(Q), rs), k=k)
    T('tab:ci', label, 2, 'states 95% low (150 states, a4 bootstrap, rng 0, 2000)', lambda: V(sl, rs), k=0, kind='boot')
    T(
        'tab:ci',
        label,
        2,
        'states 95% high (150 states, a4 bootstrap, rng 0, 2000)',
        lambda: V(sh, rs),
        k=1,
        kind='boot',
    )
    T(
        'tab:ci',
        label,
        3,
        'tasks 95% low (task clusters, a4 bootstrap, rng 0, 2000)',
        lambda: V(tl, rs),
        k=0,
        kind='boot',
    )
    T(
        'tab:ci',
        label,
        3,
        'tasks 95% high (task clusters, a4 bootstrap, rng 0, 2000)',
        lambda: V(th, rs),
        k=1,
        kind='boot',
    )


def vlb_boot(P_, cl, n=10000):

    groups = {}
    for k in sorted(P_):
        groups.setdefault(cl(k), []).append(P_[k])
    G = list(groups.values())
    rng = random.Random(0)
    out = []
    for _ in range(n):
        x = y = m = 0
        for _ in G:
            for p_, q_ in G[rng.randrange(len(G))]:
                x += p_
                y += q_
                m += 1
        out.append(100.0 * (x - y) / m)
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1], len(G)


def vlb_pairs(pol, field):
    base, rp = VLB_ARMS[pol]
    A, B = vb(rp), vb(base)
    rs = A + B
    key = lambda r: (r['family'], r['primitive'], int(r['k']), int(r['seed']))
    a = {key(r): int(r[field]) for r in A}
    b = {key(r): int(r[field]) for r in B}
    assert set(a) == set(b) and len(a) == len(A) == len(B), 'unpaired VLABench episodes'
    P2 = {k: (a[k], b[k]) for k in a}
    assert len(P2) == 900 and len({k[:2] for k in P2}) == 15
    assert all(k[:2] + (idx, seed) in P2 for k in {p[:2] for p in P2} for idx in range(80, 100) for seed in K3)
    return P2, rs


def ci_row_vlb(label, pol, field='correct_first_grasp'):

    P2, rs = vlb_pairs(pol, field)
    T(
        'tab:ci',
        label[0],
        label[1] + 0,
        label[2] + ' Delta',
        lambda: V(100.0 * sum(x - y for x, y in P2.values()) / len(P2), rs),
    )
    for s_ in K3:
        Q = [v for k, v in P2.items() if k[3] == s_]
        T(
            'tab:ci',
            label[0],
            label[1] + 1,
            label[2] + f'seed {s_}',
            lambda Q=Q: V(100.0 * sum(x - y for x, y in Q) / len(Q), rs),
            k=s_,
        )
    lo, hi, ns = vlb_boot(P2, lambda k: k[:3])
    T(
        'tab:ci',
        label[0],
        label[1] + 2,
        label[2] + f'states 95% low ({ns} states, random.Random(0))',
        lambda: V(lo, rs),
        k=0,
    )
    T(
        'tab:ci',
        label[0],
        label[1] + 2,
        label[2] + f'states 95% high ({ns} states, random.Random(0))',
        lambda: V(hi, rs),
        k=1,
    )
    lo2, hi2, nt = vlb_boot(P2, lambda k: k[:2])
    T(
        'tab:ci',
        label[0],
        label[1] + 3,
        label[2] + f'tasks 95% low ({nt} primitive and instruction-kind pairs, random.Random(0))',
        lambda: V(lo2, rs),
        k=0,
    )
    T(
        'tab:ci',
        label[0],
        label[1] + 3,
        label[2] + f'tasks 95% high ({nt} primitive and instruction-kind pairs, random.Random(0))',
        lambda: V(hi2, rs),
        k=1,
    )


VB = 'vlabench_cf_test_80_99'
VLB_ARMS = {
    'X-VLA': ('xvla_finetuned_vlabench', 'xvla_deixis_vlabench'),
    'pi0.5': ('pi05_finetuned_vlabench', 'pi05_deixis_vlabench'),
}  # (baseline, Deixis)
CFF = ('CF-ID', 'CF-REL', 'CF-NEG')


def vb(arm, fams=CFF, **f):
    return rows(VB, arm=arm, family=fams, **f)


def vlb_other(rs):
    """share of episodes whose first stable grasp is on an object other than the instructed one"""
    return V(100.0 * sum(r['first_stable_grasp'] != '' and r['correct_first_grasp'] != '1' for r in rs) / len(rs), rs)


def pro_union(arm, cell, dev_table, off_table):
    return U(rows(dev_table, arm=arm, cell=cell, set='dev'), rows(off_table, arm=arm, cell=cell))


E1Q = (('aff_R', 'R'), ('neg_Rp', "not R'"), ('aff_Rp', "R'"), ('neg_R', 'not R'))


def e1_stats(rs):
    st = collections.defaultdict(dict)
    for r in rs:
        st[(r['seed'], r['task_id'], r['initial_state'])][r['variant']] = r
    same = n_pairs = four = 0
    for v in st.values():
        assert set(v) == {'aff_R', 'neg_R', 'aff_Rp', 'neg_Rp'}, 'incomplete paired state'
        for a, b in (('aff_R', 'neg_R'), ('aff_Rp', 'neg_Rp')):
            s1, b1, s2, b2 = (int(v[a]['success']), int(v[a]['biased']), int(v[b]['success']), int(v[b]['biased']))
            same += (s1 and b2) or (b1 and s2)
            n_pairs += 1
        four += all(int(v[q]['success']) for q in v)
    return dict(same=same, n_pairs=n_pairs, four=four, n_states=len(st))


FPN = ROOT / 'experiments/fixed_prompt_and_noise/fixed_prompt_negation_sets.csv'
FPN_T = 'experiments/fixed_prompt_and_noise/fixed_prompt_negation_sets.csv'
NEG2I = 'negation_test_second_instruction_trained'
VF = {
    'corr': lambda r: int(r['correct_first_grasp']),
    'usual': lambda r: int(r['biased']),
    'succ': lambda r: int(r['success']),
    'other': lambda r: int(r['first_stable_grasp'] != '' and r['correct_first_grasp'] != '1'),
    'nograsp': lambda r: int(r['first_stable_grasp'] == ''),
}
BOLD = collections.defaultdict(list)
H1CL = 'Closed loop, three-bowl pointer'
H1COLS = (
    (0, 'all', 'All'),
    (1, 'held', 'Held'),
    (2, 'neg', 'Neg.'),
    (3, 'pair', 'Pair (pairs that join two relations, both right)'),
    (4, 'four', 'Four'),
)


def fp_rows(arm, set_, text):
    return [
        dict(r, _t=FPN_T)
        for r in csv.DictReader(open(FPN, encoding='utf-8'))
        if r['arm'] == arm and r['set'] == set_ and r['text_at_test'] == text
    ]


def fp_neg(arm, set_, text):
    """success (%) over three seeds from the per-seed counts (runs of the test negation sets: counts only)"""
    rs = fp_rows(arm, set_, text)
    assert sorted(int(r['seed']) for r in rs) == [0, 1, 2], (arm, set_, text)
    return V(100.0 * sum(int(r['success']) for r in rs) / sum(int(r['n']) for r in rs), rs)


def tab_lang():
    values = current.frames()
    for lg, label in zip(current.LANG, ('English', 'Spanish', 'Chinese', 'German')):
        for ptr, name in [('before', 'before'), ('multi0', 'after'), ('multi1', 'after, seed 1')]:
            measures = values[ptr + ' cf ' + lg] + values[ptr + ' nv ' + lg]
            for k, ((hits, n, value), field) in enumerate(zip(measures, ['All', 'Bowl', 'Other', 'Neg.', 'Aff.']), 1):
                T(
                    'tab:lang',
                    label,
                    k,
                    field,
                    lambda: V(value, [dict(_t='pointer_accuracy/language_pick.csv.gz')], f'{hits}/{n}'),
                    c0=name,
                )


# ------------------------------------------------------------------------------------------------ three bowls
def frac(a, b):
    return 100.0 * a / b if b else None


def h1_cl(rs):
    n = len(rs)
    s = sum(int(r['success']) for r in rs)
    wb = [r for r in rs if int(r['n_placed']) > 0]
    neg = [r for r in wb if r['slot'] in ('notR2', 'notR2p')]
    excl = sum(any(b in r['distractors'].split(';') for b in r['placed'].split(';') if b) for r in neg)
    st = collections.defaultdict(list)
    for r in rs:
        st[(r['seed'], r['state_id'])].append(r)
    full = [v for v in st.values() if {r['slot'] for r in v} >= {'R1', 'notR2', 'R1p', 'notR2p'}]
    four = sum(all(int(r['success']) for r in v) for v in full)
    has_fp = any(
        r.get('first_pick_bowl', '') != '' for r in rs
    )  # share of all episodes whose first pick point lies on the instructed bowl
    return dict(
        succ=frac(s, n),
        correct=frac(s, len(wb)),
        wrong=frac(len(wb) - s, n),
        none=frac(n - len(wb), n),
        four=frac(four, len(full)),
        excl=frac(excl, len(neg)),
        n_neg=len(neg),
        first_ok=frac(sum(r['first_pick_bowl'] == r['referent'] for r in rs), len(rs)) if has_fp else None,
    )


def h1_ptr(rs):
    st = collections.defaultdict(list)
    for r in rs:
        st[r['state_id']].append(r)
    held = [r for r in rs if r['excluded'] == '1']
    by = lambda t: frac(
        sum(int(r['correct']) for r in rs if r['neg_template'] == t), sum(1 for r in rs if r['neg_template'] == t)
    )
    return dict(
        all=frac(sum(int(r['correct']) for r in rs), len(rs)),
        held=frac(sum(int(r['correct']) for r in held), len(held)),
        four=frac(sum(all(int(r['correct']) for r in v) for v in st.values()), len(st)),
        N4=by('N4'),
        N5=by('N5'),
        N6=by('N6'),
    )


def h1_neg_acc(rs):
    neg = [r for r in rs if r['polarity'] == 'neg']
    return frac(sum(int(r['correct']) for r in neg), len(neg))


def discordant(A, B, field='success'):
    P_ = pairs(A, B, field)
    return sum(a and not b for *_, a, b in P_), sum(b and not a for *_, a, b in P_), A + B


# ------------------------------------------------------------------------------------------------ offline pointer read-outs
def pa_rows(name, where=None, **f):
    rs = [
        dict(r, _t=f'pointer_accuracy/{name}')
        for r in csv.DictReader(io.StringIO((PA / name).read_text(encoding='utf-8')))
    ]
    return [r for r in rs if all(r[k] == str(v) for k, v in f.items()) and (where is None or where(r))]


def prate(rs, field):
    return V(100.0 * sum(r[field] == '1' for r in rs) / len(rs) if rs else None, rs)


def mcnemar_two_sided(n10, n01):
    m = n10 + n01
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(n10, n01) + 1)) / 2**m) if m else 1.0


def obj(task):
    t = task.split('-', 1)[-1]
    return 'bowl' if 'black_bowl' in t else 'cookie box' if 'cookie_box' in t else 'ramekin' if 'ramekin' in t else '?'


DO, DT, QS = 'instruction_dropout', 'instruction_dropout_test', 'query_schedule'
C70, CFO2, NEG2 = 'test_cf_spatial_70_79', 'test_cf_object_resampled', 'test_negation_second'
DTS = {'cf70': 'cf_spatial_test_70_79', 'cfo2': 'cf_object_test_resampled'}


def dt_arm(arm, st):

    if arm == 'xvla_deixis' and st == 'cf70':
        return rows(C70, arm='xvla_deixis')
    if arm == 'pi05_deixis':
        return rows(C70 if st == 'cf70' else CFO2, arm='pi05_deixis')
    return rows(DT, arm=arm, set=DTS[st])


def dt_neg2(arm):

    return rate(dt_neg2_rows(arm))


def a4_contrast(a, b, st, field='success', ra=None, rb=None):

    ra = dt_arm(a, st) if ra is None else ra
    rb = dt_arm(b, st) if rb is None else rb
    A = {(r['episode_id'], int(r['seed'])): int(r[field]) for r in ra}
    B = {(r['episode_id'], int(r['seed'])): int(r[field]) for r in rb}
    assert set(A) == set(B) and len(A) == 450, ('unpaired episodes', a, b, st)
    jobs = sorted({(int(r['job_index']), r['episode_id'], r['task']) for r in rows(DT, set=DTS[st])})
    assert len(jobs) == len({j for _, j, _ in jobs}) == 150, ('job order differs between runs', st)
    diff = {(i, k): A[(i, k)] - B[(i, k)] for _, i, _ in jobs for k in K3}
    by_task = {}
    for _, i, t in jobs:
        by_task.setdefault(t, []).extend((i, k) for k in K3)

    def boot(C, nb=2000):
        rng = random.Random(0)
        sums = [(sum(diff[x] for x in c), len(c)) for c in C]
        n = len(C)
        est = []
        for _ in range(nb):
            s = t = 0
            for _ in range(n):
                x, m = sums[rng.randrange(n)]
                s += x
                t += m
            est.append(s / t)
        est.sort()
        return 100.0 * est[int(0.025 * nb)], 100.0 * est[int(0.975 * nb) - 1]

    return (
        100.0 * sum(diff.values()) / len(diff),
        boot([[(i, k) for k in K3] for _, i, _ in jobs]),
        boot(list(by_task.values())),
        ra + rb,
    )


class NpRandomState:
    """numpy.random.RandomState(seed).randint(0, n, size), standard library only: MT19937 with numpy's legacy integer seeding (init_genrand),
    bounded integers by masked rejection on 32-bit draws, as numpy's random_bounded_uint64_fill with use_masked = True"""

    def __init__(self, seed):
        mt = [seed & 0xFFFFFFFF]
        for i in range(1, 624):
            mt.append((1812433253 * (mt[-1] ^ (mt[-1] >> 30)) + i) & 0xFFFFFFFF)
        self.r = random.Random()
        self.r.setstate((3, tuple(mt) + (624,), None))

    def randint(self, n, size):
        rng = n - 1
        if rng == 0:
            return [0] * size
        mask = rng
        for s in (1, 2, 4, 8, 16):
            mask |= mask >> s
        out = []
        while len(out) < size:
            v = self.r.getrandbits(32) & mask
            if v <= rng:
                out.append(v)
        return out


def np_percentile(xs, q):
    """numpy.percentile(xs, q), default linear interpolation"""
    s = sorted(xs)
    h = (len(s) - 1) * q / 100.0
    lo = math.floor(h)
    t = h - lo
    return s[lo] if lo + 1 >= len(s) else s[lo] + (s[lo + 1] - s[lo]) * t


QSCH = ('every_chunk', 'first_frame', 'per_stage')


def qs_rows(pol, sch):
    rs = sorted(rows(QS, seeds=(0,), policy=pol, query_schedule=sch), key=lambda r: int(r['state_index']))
    assert [int(r['state_index']) for r in rs] == list(range(150)), (pol, sch)
    return rs


def qs_mean(pol, sch, f):
    rs = qs_rows(pol, sch)
    return V(sum(float(r[f]) for r in rs) / len(rs) * (100.0 if f == 'success' else 1.0), rs)


def qs_speed(pol, sch):
    rs = qs_rows(pol, sch)
    return sum(float(r['steps']) for r in rs) / sum(float(r['elapsed_seconds']) for r in rs)


def qs_paired(pol, sch):

    a = [int(r['success']) for r in qs_rows(pol, sch)]
    e = [int(r['success']) for r in qs_rows(pol, 'every_chunk')]
    n = len(a)
    rng = NpRandomState(0)
    bs = []
    for _ in range(2000):
        idx = rng.randint(n, n)
        bs.append(sum(a[i] for i in idx) / n - sum(e[i] for i in idx) / n)
    return 100.0 * (sum(a) / n - sum(e) / n), 100.0 * np_percentile(bs, 2.5), 100.0 * np_percentile(bs, 97.5)


C60 = 'test_cf_spatial_60_69_updated'
XB, XS, XD = (
    'xvla_finetuned',
    'xvla_instruction',
    'xvla_deixis',
)  # X-VLA: baseline (same training data as Deixis), baseline + scripted demos, Deixis
PB, PD = 'pi05_finetuned', 'pi05_deixis'  # pi0.5: baseline, Deixis
XK, PK = (
    'xvla_deixis_instruction',
    'pi05_deixis_instruction',
)  # trained with the instruction instead of the fixed prompt
ALT = 'instruction_side_baselines_test'


def pro40(t, arm, c):
    """LIBERO-PRO test states: official initial states 40-49"""
    return rows(t, arm=arm, cell=c, where=lambda r: 40 <= int(r['initial_state']) <= 49)


B2T, ORIG, RB, IC = (
    'data_matched_xvla_baseline',
    'original_instructions_test_70_79',
    'robustness_dev_seed0',
    'inference_cost_dev',
)


def b2(set_, **f):

    return rows(B2T, set=set_, **f)


def grp(r):
    """bowl tasks / other tasks of CF-Spatial (column group where the table has it, else from the task name)"""
    g = r.get('group', '')
    return g if g in ('bowl', 'other') else ('bowl' if obj(r['task']) == 'bowl' else 'other')


def main_arm(arm, task):
    if task == 'negation':
        if arm in (XD, PD):
            return study.pooled('third', arm)
        return [dict(x, arm=arm) for x in neg3.rows('ft', 'x' if arm == XB else 'pi', 'no_pointer')]
    if arm in (XD, PD):
        return study.pooled(task, arm)
    if task == 'spatial':
        return rows(C70, arm=arm, variant=notcag)
    if task == 'object':
        return b2('cf_object_test_resampled') if arm == XB else rows(CFO2, arm=arm)
    raise ValueError(task)


def tab_main():
    L = 'tab:main'

    def cf(row, arm):
        T(L, row, 0, f'CF-Spatial 70-79 Succ ({arm})', lambda: rate(main_arm(arm, 'spatial')))
        T(L, row, 1, f'CF-Spatial 70-79 Wrong ({arm})', lambda: rate(main_arm(arm, 'spatial'), 'biased'))
        T(
            L,
            row,
            2,
            f'CF-Spatial 70-79 Orig. (original instruction on the same states, {ORIG}; {arm})',
            lambda: P(ORIG, arm=arm),
        )
        T(
            L,
            row,
            3,
            f'CF-Spatial 70-79 Both (original and counterfactual instruction both succeed, same state and seed; {arm})',
            lambda: rate(both_rows(arm)),
        )

    def cfo(row, arm, f):
        T(L, row, 4, f'CF-Object new states Succ ({arm})', lambda: rate(f()))
        T(L, row, 5, f'CF-Object new states Wrong ({arm})', lambda: rate(f(), 'biased'))

    def pro(row, arm, f):
        for c, cell, nm in ((7, 'spa_swap', 'Plate'), (8, 'spa_task_bddl', 'Goal')):
            T(L, row, c, f'LIBERO-PRO {nm}, states 40-49 ({arm})', lambda cell=cell: rate(f(cell)))

    def vlb(row, a):
        T(L, row, 9, f'VLABench 80-99 Grasp ({a})', lambda: rate(vb(a), 'correct_first_grasp'))
        T(
            L,
            row,
            10,
            f'VLABench 80-99 Other (first stable grasp on a non-instructed object, {a})',
            lambda: vlb_other(vb(a)),
        )
        T(L, row, 11, f'VLABench 80-99 Task (success, {a})', lambda: rate(vb(a)))
        T(L, row, 12, f'VLABench 80-99 Orig. (success, original instructions, {a})', lambda: rate(vb(a, ('ID',))))

    XCFO = lambda: b2('cf_object_test_resampled')
    PRO = {
        XB: lambda c: pro40(B2T, XB, c),
        XD: lambda c: pro40('pro_counts', XD, c),
        PB: lambda c: pro40('libero_pro_official', PB, c),
        PD: lambda c: pro40('libero_pro_official_updated', PD, c),
    }
    CFO = {a: lambda a=a: main_arm(a, 'object') for a in (XB, XD, PB, PD)}
    for r, arm, va in (
        ('X-VLA | Fine-tuned', XB, 'xvla_finetuned_vlabench'),
        ('X-VLA | Deixis', XD, 'xvla_deixis_vlabench'),
        ('pi0.5 | Fine-tuned', PB, 'pi05_finetuned_vlabench'),
        ('pi0.5 | Deixis', PD, 'pi05_deixis_vlabench'),
    ):
        cf(r, arm)
        cfo(r, arm, CFO[arm])
        T(L, r, 6, f'Neg. (third negation test set, {arm})', lambda arm=arm: rate(main_arm(arm, 'negation')))
        pro(r, arm, PRO[arm])
        vlb(r, va)
    # row "Pointer on target": first pick point on the instructed object.  LIBERO: column first_ref_hit of the X-VLA runs with Deixis (the
    # pi0.5 workers did not log the hit); VLABench: data/pointer_accuracy/vlabench_test_first_frame_pointer.csv
    r = 'pi0.5 | Pointer on target'
    T(
        L,
        r,
        0,
        f'CF-Spatial 70-79, first pick point on the instructed object ({XD}, first_ref_hit)',
        lambda: rate(main_arm(XD, 'spatial'), 'first_ref_hit'),
    )
    T(
        L,
        r,
        4,
        f'CF-Object new states, first pick point on the instructed object ({XD}, first_ref_hit)',
        lambda: rate(main_arm(XD, 'object'), 'first_ref_hit'),
    )
    T(L, r, 6, 'third set, first point', lambda: rate(main_arm(XD, 'negation'), 'first_pick_on_target'))
    for c, cell, nm in ((7, 'spa_swap', 'Plate'), (8, 'spa_task_bddl', 'Goal')):
        T(
            L,
            r,
            c,
            f'LIBERO-PRO {nm}, states 40-49, first pick point on the instructed object ({XD}, first_ref_hit)',
            lambda cell=cell: rate(pro40('pro_counts', XD, cell), 'first_ref_hit'),
        )
    T(
        L,
        r,
        9,
        'VLABench 80-99, first-frame pick point inside the mask of the instructed object (xvla_deixis_vlabench, counterfactual kinds)',
        lambda: prate(vff('xvla_deixis_vlabench'), 'hit_target'),
    )

    for pol, b, d, vp in (('X-VLA', XB, XD, 'X-VLA'), ('pi0.5', PB, PD, 'pi0.5')):
        rd, rb_ = f'{pol} | Deixis', f'{pol} | Fine-tuned'
        c70 = lambda a: main_arm(a, 'spatial')
        bold_pair(L, 0, 'CF-Spatial Succ.', rd, rb_, lib_ci(c70(d), c70(b)))
        bold_pair(L, 1, 'CF-Spatial Wrong', rd, rb_, lib_ci(c70(d), c70(b), 'biased'), higher=False)
        bold_pair(L, 2, 'CF-Spatial Orig.', rd, rb_, lib_ci(rows(ORIG, arm=d), rows(ORIG, arm=b)))
        bold_pair(L, 3, 'CF-Spatial Both', rd, rb_, lib_ci(both_rows(d), both_rows(b)))
        bold_pair(L, 4, 'CF-Object Succ.', rd, rb_, lib_ci(CFO[d](), CFO[b]()))
        bold_pair(L, 5, 'CF-Object Wrong', rd, rb_, lib_ci(CFO[d](), CFO[b](), 'biased'), higher=False)
        bold_pair(L, 6, 'Negation Succ.', rd, rb_, lib_ci(main_arm(d, 'negation'), main_arm(b, 'negation')))
        bold_pair(L, 7, 'LIBERO-PRO Plate', rd, rb_, lib_ci(PRO[d]('spa_swap'), PRO[b]('spa_swap')))
        bold_pair(L, 8, 'LIBERO-PRO Goal', rd, rb_, lib_ci(PRO[d]('spa_task_bddl'), PRO[b]('spa_task_bddl')))
        bold_pair(L, 9, 'VLABench Grasp', rd, rb_, vlb_ci(vp, CFF, VF['corr']))
        bold_pair(L, 10, 'VLABench Other', rd, rb_, vlb_ci(vp, CFF, VF['other']), higher=False)
        bold_pair(L, 11, 'VLABench Task', rd, rb_, vlb_ci(vp, CFF, VF['succ']))
        bold_pair(L, 12, 'VLABench Orig.', rd, rb_, vlb_ci(vp, ('ID',), VF['succ']))
    truth(
        'tab:main bold rule: no bold in the row "Pointer on target"',
        'none',
        not any(is_bold(L, 'pi0.5 | Pointer on target', c) for c in range(13)),
        '',
        [],
    )


def vff(arm, fams=CFF):

    return pa_rows('vlabench_test_first_frame_pointer.csv', arm=arm, where=lambda r: r['family'] in fams)


def tab_fixes():

    L = 'tab:main'
    T(
        L,
        'X-VLA | Policy fix',
        0,
        f'+ TF-CAG, CF-Spatial 70-79 Succ ({XB}, variant cag_w1.5)',
        lambda: rate(b2('cf_spatial_test_70_79', variant=iscag)),
    )
    T(
        L,
        'X-VLA | Policy fix',
        1,
        f'+ TF-CAG, CF-Spatial 70-79 Wrong ({XB})',
        lambda: rate(b2('cf_spatial_test_70_79', variant=iscag), 'biased'),
    )
    T(
        L,
        'X-VLA | Policy fix',
        6,
        f'+ rewrite, third negation set Succ ({XB}, variant rewrite)',
        lambda: rate(neg3.rows('Xvla_rewrite', 'x')),
    )
    T(L, 'pi0.5 | Policy fix', 0, f'+ TF-CAG, CF-Spatial 70-79 Succ ({PB})', lambda: P(C70, arm=PB, variant=iscag))
    T(
        L,
        'pi0.5 | Policy fix',
        1,
        f'+ TF-CAG, CF-Spatial 70-79 Wrong ({PB})',
        lambda: P(C70, 'biased', arm=PB, variant=iscag),
    )
    T(
        L,
        'pi0.5 | Policy fix',
        6,
        f'+ rewrite, third negation set Succ ({PB})',
        lambda: rate(neg3.rows('Pi05_rewrite', 'pi')),
    )


NOISE_V = {'X-VLA': ('px4', 'px8', 'off6', 'dep2', 'dep5'), 'pi0.5': ('px4', 'px8', 'off6')}


def rb_none(pol):
    """the unperturbed column of tab:robust: the CF-Spatial validation run of tab:ablate, seed 0"""
    if pol == 'X-VLA':
        return rows('dev_xvla_updated', seeds=(0,), arm=XD, cell='cf_spatial')
    return rows('dev_pi05_updated', seeds=(0,), arm=PD, cell='cf_spatial', variant='wrist gated; crop')


PARA = (('X-VLA, fine-tuned', XB), ('X-VLA, Deixis', XD), ('pi0.5, fine-tuned', PB), ('pi0.5, Deixis', PD))


def para_orig(arm):
    """the Orig. column of the paraphrase block: the bowl tasks of CF-Spatial validation, initial states 0-19, seed 0 (the episodes the paraphrase
    runs repeat with a reworded instruction)"""
    t, f = {
        XD: ('dev_xvla_updated', {}),
        XB: ('dev_xvla_updated', {}),
        PD: ('dev_pi05_updated', dict(variant='wrist gated; crop')),
        PB: ('dev_pi05', {}),
    }[arm]
    return rows(
        t,
        seeds=(0,),
        arm=arm,
        cell='cf_spatial',
        where=lambda r: grp(r) == 'bowl' and int(r['initial_state']) < 20,
        **f,
    )


def para_rows(arm, v):
    return rows(RB, set='paraphrase', arm=arm, variant=v)


def tab_robust():

    L = 'tab:robust'
    for pol, arm in (('X-VLA', XD), ('pi0.5', PD)):
        T(
            L,
            f'block 1 | {pol}',
            0,
            f'None (validation run of tab:ablate, seed 0; {arm})',
            lambda pol=pol: rate(rb_none(pol)),
        )
        for i, v in enumerate(NOISE_V[pol], 1):
            T(
                L,
                f'block 1 | {pol}',
                i,
                f'{v} ({arm}, {RB}, set pointer_noise)',
                lambda arm=arm, v=v: P(RB, set='pointer_noise', arm=arm, variant=v),
            )
    for row, arm in PARA:
        for c, v in enumerate(('orig', 'L', 'S', 'F')):
            f = (lambda arm=arm: para_orig(arm)) if v == 'orig' else (lambda arm=arm, v=v: para_rows(arm, v))
            T(L, f'block 2 | {row}', c, f'{v} success ({arm})', lambda f=f: rate(f()), k=0)
            T(L, f'block 2 | {row}', c, f'{v} wrong ({arm})', lambda f=f: rate(f(), 'biased'), k=1)
    K = 'app:robust: rerun values, noise sample size, shift, paraphrase sample size'
    X(
        K,
        2,
        'episodes per pointer-noise cell (all cells equal)',
        lambda: V(
            600
            if {
                len(rows(RB, set='pointer_noise', arm=a, variant=v))
                for a, vs in ((XD, NOISE_V['X-VLA'] + ('none',)), (PD, NOISE_V['pi0.5'] + ('none',)))
                for v in vs
            }
            == {600}
            else None,
            rows(RB, set='pointer_noise'),
        ),
    )
    X(
        K,
        3,
        'shift of the run variant off6 (variant name; the worker shifted every point by (6, 0) pixels)',
        lambda: V(6, rows(RB, set='pointer_noise', variant='off6')),
    )
    X(
        K,
        0,
        f'{XD}, unperturbed episodes run again inside the noise run (variant none)',
        lambda: P(RB, set='pointer_noise', arm=XD, variant='none'),
    )
    X(
        K,
        1,
        f'{PD}, unperturbed episodes run again inside the noise run (variant none)',
        lambda: P(RB, set='pointer_noise', arm=PD, variant='none'),
    )
    X(
        K,
        4,
        'episodes per paraphrase cell (all cells equal)',
        lambda: V(
            100
            if {len(para_rows(a, v)) for _, a in PARA for v in 'LSF'} | {len(para_orig(a)) for _, a in PARA} == {100}
            else None,
            rows(RB, set='paraphrase'),
        ),
    )


def ablate_cols(L, row, cf, cfo=None, neg=None):
    T(L, row, 0, 'CF-Spatial Succ', lambda: rate(cf()))
    T(L, row, 1, 'CF-Spatial Wrong', lambda: rate(cf(), 'biased'))
    T(L, row, 2, 'Bowl (success on the five bowl tasks)', lambda: rate([r for r in cf() if grp(r) == 'bowl']))
    T(
        L,
        row,
        3,
        'Other (success on the ten cookie-box and ramekin tasks)',
        lambda: rate([r for r in cf() if grp(r) == 'other']),
    )
    if cfo:
        T(L, row, 4, 'CF-Object Succ', lambda: rate(cfo()))
        T(L, row, 5, 'CF-Object Wrong', lambda: rate(cfo(), 'biased'))
    if neg:
        T(L, row, 6, 'Neg. Succ (first negation test set)', lambda: rate(neg()))


def tab_ablate():
    L = 'tab:ablate'
    x, pi = 'X-VLA | Deixis', 'pi0.5 | Deixis'
    ablate_cols(
        L,
        x,
        lambda: rows('dev_xvla_updated', arm=XD, cell='cf_spatial'),
        lambda: rows('dev_xvla_updated', arm=XD, cell='cf_object'),
        lambda: rows('neg_counts', arm=XD, pointer='negation_pointer'),
    )
    ablate_cols(L, x + ' > ground-truth points', lambda: rows('dev_pointer_swap_updated', arm=XD, pointer='gt'))
    ablate_cols(
        L, x + ' > zero-shot pointer', lambda: rows('dev_pointer_swap_updated', arm=XD, pointer='zero_shot_qwen3vl8b')
    )
    ablate_cols(
        L,
        x + ' > robot-frame actions',
        lambda: rows('dev_xvla_updated', arm='xvla_absolute_actions', cell='cf_spatial'),
    )
    for lab, arm in (
        ('no warping', 'xvla_without_warp'),
        ('no point tokens', 'xvla_without_tokens'),
        ('marker only', 'xvla_markers'),
    ):
        ablate_cols(
            L,
            x + ' > ' + lab,
            lambda arm=arm: rows('xvla_interface_split', arm=arm, set='cf_spatial_dev'),
            lambda arm=arm: rows('xvla_interface_split', arm=arm, set='cf_object_dev'),
        )
    ablate_cols(
        L,
        'X-VLA | Fine-tuned',
        lambda: rows('dev_xvla_updated', arm=XB, cell='cf_spatial'),
        lambda: b2('dev_cf_object'),
        lambda: b2('negation_first'),
    )
    crop = lambda c: rows('dev_pi05_updated', arm=PD, cell=c, variant='wrist gated; crop')
    ablate_cols(
        L,
        pi,
        lambda: crop('cf_spatial'),
        lambda: crop('cf_object'),
        lambda: rows('neg_counts', arm=PD, pointer='negation_pointer'),
    )
    ablate_cols(L, pi + ' > ground-truth points', lambda: rows('dev_pointer_swap_updated', arm=PD, pointer='gt'))
    ablate_cols(
        L, pi + ' > zero-shot pointer', lambda: rows('dev_pointer_swap_updated', arm=PD, pointer='zero_shot_qwen3vl8b')
    )
    ablate_cols(
        L,
        pi + ' > without close-up',
        lambda: rows('dev_pi05_gated_wrist', arm='pi05_mask_gated', cell='cf_spatial'),
        lambda: rows('dev_cf_object', arm='pi05_mask_gated', cell='cf_object'),
        lambda: rows('gate_counts', arm='pi05_mask_gated'),
    )
    ablate_cols(
        L,
        'pi0.5 | Fine-tuned',
        lambda: rows('dev_pi05', arm=PB, cell='cf_spatial'),
        lambda: rows('dev_cf_object', arm=PB, cell='cf_object'),
        lambda: rows('language_counts', arm=PB, variant='original'),
    )
    SC = 'scripted_controller_cf_spatial'
    for row, u in (
        ('Scripted controller on the two points§ | pointer', 'GEOMETRY_BASEPTR'),
        ('Scripted controller on the two points§ | ground-truth points', 'GEOMETRY_GT'),
    ):
        ablate_cols(L, row, lambda u=u: rows(SC, seeds=None, unit=u))


def tab_sets():
    L = 'tab:sets'
    n = lambda rs: V(len(rs), rs)
    T(
        L,
        'CF-Spatial',
        2,
        'validation and development, one seed',
        lambda: n(rows('dev_xvla_updated', seeds=(0,), arm=XD, cell='cf_spatial') + rows(C60, seeds=(0,), arm=XD)),
    )
    T(L, 'CF-Spatial', 3, 'Test episodes per set and seed', lambda: n(rows(C70, seeds=(0,), arm=XD)))

    T(L, 'CF-Object', 2, 'Val.', lambda: n(rows('dev_xvla_updated', seeds=(0,), arm=XD, cell='cf_object')))
    T(L, 'CF-Object', 3, 'Test', lambda: n(rows(CFO2, seeds=(0,), arm=PD)))
    T(
        L,
        'PRO-spatial',
        2,
        'Val. (plate + goal)',
        lambda: n(rows('dev_xvla_updated', seeds=(0,), arm=XD, cell=('spa_swap', 'spa_task_bddl'))),
    )
    T(
        L,
        'PRO-spatial',
        3,
        'Test (plate + goal)',
        lambda: n(rows('pro_counts', seeds=(0,), arm=XD, cell=('spa_swap', 'spa_task_bddl'))),
    )
    T(
        L,
        'Negation, first set',
        2,
        'Val. (the LIBERO-PRO negation task)',
        lambda: n(rows('dev_negation_pointer_negation_pointer', variant='PRO negation task dev')),
    )
    T(
        L,
        'Negation, first set',
        3,
        'first test',
        lambda: n(rows('neg_counts', seeds=(0,), arm=XD, pointer='negation_pointer')),
    )
    subset = neg3.rows('method', 'x', 'reworded_seed0')
    T(L, 'Negation, third set', 3, 'states per seed', lambda: n([r for r in subset if r['seed'] == '0']))
    T(L, 'Negation, third set', 1, 'tasks', lambda: V(ntasks(subset), subset))
    T(L, 'Negation, second set', 3, 'second test', lambda: n(rows(NEG2, seeds=(0,), arm=XD)))
    T(L, 'Negation, second set', 1, 'tasks', lambda: V(ntasks(rows(NEG2, arm=XD)), rows(NEG2, arm=XD)))

    T(
        L,
        'Paired negation (pi0.5)',
        3,
        'Test episodes per seed (paired_negation_updated)',
        lambda: n(rows('paired_negation_updated', seeds=(0,), arm=XD)),
    )
    T(L, 'Three bowls', 3, f'Test episodes per seed ({H7C})', lambda: n(h7_cl(XD, k=(0,))))
    for row, f in (
        ('CF-Spatial', lambda: rows('dev_xvla_updated', arm=XD, cell='cf_spatial')),
        ('CF-Object', lambda: rows('dev_xvla_updated', arm=XD, cell='cf_object')),
        ('PRO-spatial', lambda: rows('dev_xvla_updated', arm=XD, cell='spa_swap')),
        ('Negation, first set', lambda: rows('neg_counts', arm=XD)),
        ('Paired negation (pi0.5)', lambda: rows('paired_negation_updated', arm=XD)),
        ('VLABench-CF (pi0.5)', lambda: vb('pi05_deixis_vlabench')),
    ):
        T(
            L,
            row,
            1,
            'Tasks (distinct tasks; VLABench: primitive and instruction kind)',
            lambda f=f: V(ntasks(f()), f()),
        )
    T(
        L,
        'Three bowls',
        1,
        'Tasks (distinct layouts, task_key)',
        lambda: V(len({r['task_key'] for r in h7_cl(XD)}), h7_cl(XD)),
    )
    T(
        L,
        'VLABench-CF (pi0.5)',
        2,
        'Val. (three counterfactual kinds)',
        lambda: n(rows('vlabench_cf_dev', seeds=None, arm='pi05_masked', steps_variant='2x', family=CFF)),
    )
    T(
        L,
        'VLABench-CF (pi0.5)',
        3,
        'Test per seed (states 80-99, counterfactual)',
        lambda: n(vb('pi05_deixis_vlabench', seeds=(0,))),
    )

    def states(row, idx, col, t, **kw):
        rr = rows(t, seeds=None, **kw)
        ns = [int(r['k' if 'k' in r else 'initial_state']) for r in rr]
        for j, v in enumerate((min(ns), max(ns))):
            T(L, row, col, f'state limit {idx + j}', lambda: V(v, rr), k=idx + j)

    states('CF-Spatial', 0, 4, 'dev_xvla_updated', arm=XD, cell='cf_spatial')
    states('CF-Spatial', 2, 4, C60, arm=XD)
    states('CF-Spatial', 0, 5, C70, arm=XD)
    states('CF-Object', 0, 4, 'dev_xvla_updated', arm=XD, cell='cf_object')
    states('PRO-spatial', 0, 4, 'dev_xvla_updated', arm=XD, cell='spa_swap')
    states('PRO-spatial', 0, 5, 'pro_counts', arm=XD, cell='spa_swap')
    states('VLABench-CF (pi0.5)', 0, 4, 'vlabench_cf_dev', arm='pi05_masked')
    states('VLABench-CF (pi0.5)', 0, 5, VB, arm='pi05_deixis_vlabench')


def tab_ci():
    st = lambda r: r['episode_id']
    tk = lambda r: r['task_id']
    ct = lambda r: (r['cell'], r['task'])
    tn = lambda r: r['task']
    for pol, b, d, off in [('X-VLA', XB, XD, 0), ('pi0.5', PB, PD, 4)]:

        def label(n):
            return ('Deixis - fine-tuned baseline | ' + n, off, pol)

        for task, name in zip(study.ps.SOURCES, ('CF-Spatial', 'CF-Object', 'Negation, third set')):
            ci_row(label(name), main_arm(d, task), main_arm(b, task), st, tk)

        for nm, cell in [('plate', 'spa_swap'), ('goal', 'spa_task_bddl')]:
            at, bt = ('pro_counts', B2T) if b == XB else ('libero_pro_official_updated', 'libero_pro_official')
            ci_row(label('PRO-spatial ' + nm), pro40(at, d, cell), pro40(bt, b, cell), st, tn)
        ci_row_vlb(label('VLABench, first grasp'), pol)
        ci_row(
            ('negation pointer - base pointer | Negation, first set', off, pol),
            rows('neg_counts', arm=d, pointer='negation_pointer'),
            rows('neg_counts', arm=d, pointer='base_pointer'),
            st,
            tk,
        )

    K = 'app:intervals: task clusters for CF-Spatial, Object and PRO, negation, VLABench'
    X(
        K,
        0,
        'distinct tasks, CF-Spatial 70-79',
        lambda: V(len({r['task_id'] for r in rows(C70, arm=XD)}), rows(C70, arm=XD)),
    )
    X(
        K,
        1,
        'distinct tasks, new CF-Object states',
        lambda: V(len({r['task_id'] for r in rows(CFO2, arm=PD)}), rows(CFO2, arm=PD)),
    )

    pp = [pro40('libero_pro_official_updated', PD, c) for c in ('spa_swap', 'spa_task_bddl')]
    X(
        K,
        1,
        'distinct tasks of each pi0.5 PRO row (plate, goal; equal)',
        lambda: V(
            len({r['task'] for r in pp[0]})
            if len({r['task'] for r in pp[0]}) == len({r['task'] for r in pp[1]})
            else None,
            pp[0] + pp[1],
        ),
    )
    X(
        K,
        2,
        'distinct tasks, third negation test set',
        lambda: V(ntasks(main_arm(XD, 'negation')), main_arm(XD, 'negation')),
    )
    X(
        K,
        3,
        '(primitive, instruction kind) pairs, VLABench 80-99',
        lambda: V(len({(r['primitive'], r['family']) for r in vb('pi05_deixis_vlabench')}), vb('pi05_deixis_vlabench')),
    )
    X(
        'tab:ci caption: bootstrap resamples',
        0,
        'resamples of boot() and vlb_boot() (both n = 10000)',
        lambda: V(10000 if boot.__defaults__[-1] == 10000 and vlb_boot.__defaults__[-1] == 10000 else None),
    )


E1COLS = (
    (0, 'X-VLA Base', B2T, XB),
    (1, 'X-VLA Deixis', 'paired_negation_updated', XD),
    (2, 'X-VLA + instr.', 'paired_negation_updated', XK),
    (3, 'pi0.5 Base', 'paired_negation', PB),
    (4, 'pi0.5 Deixis', 'paired_negation_updated', PD),
    (5, 'pi0.5 + instr.', 'paired_negation_updated', PK),
)


def e1_or_none(t, a, fn):
    def g():
        rs = b2('paired_negation') if t == B2T else rows(t, arm=a)
        if not rs:
            return V(None, note=f'no rows for {a} on the paired negation set')
        return fn(rs)

    return g


import bowl_checks as bowls

H6C = 'three_bowl_closed_loop_test_expanded'


def h6_cl(arm, k=K3):

    return rows(H6C, arm=arm, seeds=k)


H7S = 'three_bowl_states_test_balanced'
H7P = 'three_bowl_pointer_test_balanced'
H7C = 'three_bowl_closed_loop_test_balanced'
H7PAIRS = (('R1', 'R1p'), ('notR2', 'notR2p'))


def h7_states():
    if 'h7s' not in _cache:
        _cache['h7s'] = bowls.joined(rows(H7S), rows('three_bowl_rules_test_balanced'))
    return _cache['h7s']


def h7_cl(arm, k=K3, mode='rw3'):
    return rows(H7C, arm=arm, seeds=k, restate=mode if arm in (XD, PD) else '')


def appendix_expanded():
    earlier = rows('three_bowl_states_test_expanded')
    lookup = bowls.lookup(earlier, 'expanded')
    key = 'Three bowls earlier set'
    X(key, 0, 'distinct states', lambda: V(lookup['states'], earlier))
    X(
        key,
        1,
        'modal image rank fitted outside the layout',
        lambda: V(lookup['percent'], earlier, 'geometry_expanded.json.gz'),
    )
    for j, mode in enumerate(('none', 'rw3'), 2):
        data = rows('three_bowl_pointer_test_expanded_rewritten', pointer='three_bowls_s0', restate=mode)
        assert len(data) == len(earlier) == 2188
        expected = {(r['state_id'], r['slot']): r['target'] for r in earlier}
        assert {(r['state_id'], r['slot']): r['target'] for r in data} == expected
        assert all(int(r['correct']) == (r['picked'] == r['target']) for r in data)
        X(key, j, 'first frame ' + mode, lambda: rate(data, 'correct'))
    for j, arm in enumerate((XD, PD, XB, PB), 4):
        data = rows(H6C + '_rewritten', arm=arm, restate='rw3') if arm in (XD, PD) else h6_cl(arm)
        assert len(data) == 1080 and len({(r['seed'], r['state_id'], r['slot']) for r in data}) == 1080
        assert all(int(r['success']) == (r['referent'] in r['placed'].split(';')) for r in data)
        X(key, j, arm + ' success', lambda: rate(data))
    current = list(h7_states().values())
    x = bowls.lookup(current, 'balanced')
    X(
        'Three bowls position lookup',
        0,
        'modal image rank fitted outside the layout',
        lambda: V(x['percent'], current, 'geometry_balanced.json.gz'),
    )
    report = json.loads((bowls.V7 / 'RESULTS_BOWLS7.json').read_bytes())
    gate = report['precheck']['attempts'][report['precheck']['used']]['gate']
    truth(
        'supplement: balanced balance screen',
        'all and negated lookup rates, at most 40%',
        gate['passed']
        and round(x['neg_percent'], 1) == gate['single_neg']
        and round(x['percent'], 1) == gate['single']
        and max(x['percent'], x['neg_percent']) <= 40,
        str(x),
        current,
    )
    n, episodes = bowls.validate(h7_states(), rows(H7P), rows(H7C))
    truth(
        'supplement: balanced matched evaluation',
        'every state, slot, seed and condition',
        n == 90 and episodes == 6480,
        str((n, episodes)),
        rows(H7C),
    )


def h7_pt(lab):
    model = 'three_bowls_s0' if lab.startswith('retrained') else 'negation_excluded_pairs_s0'
    mode = 'rw3' if lab.endswith(' + rewrite') else 'none'
    result = rows(H7P, pointer=model, restate=mode)
    assert len(result) == len(h7_states()) and {(r['state_id'], r['slot']) for r in result} == h7_states().keys()
    return result


def h7_rule(name):
    """the picks of one rule of the shortcut list (column pick_<rule> of the states table) in the form of the pointer rows"""
    return [
        dict(state_id=r['state_id'], slot=r['slot'], correct=str(int(r[f'pick_{name}'] == r['target'])), _t=H7S)
        for r in h7_states().values()
    ]


def h7_ptr(rs):

    S = h7_states()
    by = {(r['state_id'], r['slot']): r['correct'] == '1' for r in rs}
    ok = lambda ks: frac(sum(by[k] for k in ks), len(ks))
    st = sorted({s for s, _ in by})
    pr = [
        (s, a, b) for s in st for a, b in H7PAIRS if S[(s, a)]['rel_kind'] == 'conj' and S[(s, b)]['rel_kind'] == 'conj'
    ]
    kinds = collections.defaultdict(list)
    for k in by:
        kinds[S[k]['rel_kind']].append(k)
    return dict(
        all=ok(list(by)),
        held=ok([k for k in by if S[k]['excluded'] == '1']),
        neg=ok([k for k in by if S[k]['polarity'] == 'neg']),
        aff=ok([k for k in by if S[k]['polarity'] == 'aff']),
        pair=frac(sum(by[(s, a)] and by[(s, b)] for s, a, b in pr), len(pr)),
        n_pair=len(pr),
        four=frac(sum(all(by[(s, q)] for q in ('R1', 'notR2', 'R1p', 'notR2p')) for s in st), len(st)),
        kind={k: ok(v) for k, v in kinds.items()},
        misses=collections.Counter(S[k]['rel_kind'] for k in by if not by[k]),
    )


H1P = (
    ('Three-bowl + restate', 'retrained + rewrite'),
    ('Three-bowl pointer', 'retrained'),
    ('Negation + restate', 'negation + rewrite'),
    ('Negation pointer', 'negation pointer'),
)


H1A = (('X-VLA, baseline', XB), ('X-VLA, Deixis', XD), ('pi0.5, baseline', PB), ('pi0.5, Deixis', PD))


H1RULE = 'S3'  # the outermost-bowl rule of the shortcut list


def tab_h1():
    L = 'tab:h1'
    pts = [(row, lambda lab=lab: h7_pt(lab)) for row, lab in H1P] + [('Outermost-bowl rule', lambda: h7_rule(H1RULE))]
    for row, f in pts:
        for c, key, nm in H1COLS:
            T(L, row, c, f'{nm} ({row})', lambda f=f, key=key: V(h7_ptr(f())[key], f()))
    for row, arm in H1A:
        for c, key, nm in (
            (0, 'succ', 'Succ.'),
            (1, 'correct', 'Correct'),
            (2, 'wrong', 'Wrong'),
            (3, 'none', 'None'),
            (4, 'excl', 'Excl.'),
        ):
            T(L, f'{H1CL} | {row}', c, f'{nm} ({arm})', lambda arm=arm, key=key: V(h1_cl(h7_cl(arm))[key], h7_cl(arm)))
        truth(
            f'tab:h1 closed loop: arm of row "{row}" (column policy_row of {h7_cl(arm)[0]["_t"]})',
            row,
            {r['policy_row'] for r in h7_cl(arm)} == {row},
            ', '.join(sorted({r['policy_row'] for r in h7_cl(arm)})),
            h7_cl(arm),
        )
    H1CLP = 'three_bowls_rewritten'  # the three-bowl pointer (three_bowls) with the restating step
    truth(
        f'tab:h1 closed loop: pointer of the Deixis closed-loop runs (column pointer of {H7C}): the three-bowl pointer with restating; baselines none',
        H1CLP,
        {r['pointer'] for _, a in H1A for r in h7_cl(a) if r['arm'] in (XD, PD)} == {H1CLP}
        and {r['pointer'] for a in (XB, PB) for r in h7_cl(a)} == {'none'},
        ', '.join(sorted({r['pointer'] for _, a in H1A for r in h7_cl(a)})),
        h7_cl(XD),
    )
    K = 'tab:h1 caption: closed loop, episodes per row'
    X(
        K,
        0,
        'episodes per row (all six rows equal)',
        lambda: V(
            len(h7_cl(XD))
            if len({len(h7_cl(a)) for _, a in H1A} | {len(rows(H7C, arm=a, restate="none")) for a in (XD, PD)}) == 1
            else None,
            h7_cl(XD),
        ),
    )
    X(
        'tab:h1: pointer block, test states',
        0,
        f'distinct states, {H7P}',
        lambda: V(len({r['state_id'] for r in h7_pt('retrained')}), h7_pt('retrained')),
    )


def tab_dropout():
    L = 'tab:dropout'
    spec = (
        ('X-VLA with Deixis | fixed', 'fixed', XD),
        ('X-VLA with Deixis | instruction', 'instruction', XK),
        ('X-VLA with Deixis | half fixed', 'instruction', 'xvla_half_fixed'),
        ('pi0.5 with Deixis | fixed', 'fixed', PD),
        ('pi0.5 with Deixis | instruction', 'instruction', PK),
        ('pi0.5 with Deixis | half fixed', 'instruction', 'pi05_half_fixed'),
    )
    for row, c0, arm in spec:
        T(L, row, 1, f'CF-Spatial 70-79 Wrong ({arm})', lambda a=arm: rate(dt_arm(a, 'cf70'), 'biased'), c0=c0)
        T(L, row, 2, f'CF-Object new states Wrong ({arm})', lambda a=arm: rate(dt_arm(a, 'cfo2'), 'biased'), c0=c0)
        T(L, row, 3, f'Neg. Succ. (second negation test set, per-episode rows; {arm})', lambda a=arm: dt_neg2(a), c0=c0)
    for row, arm in (('X-VLA with Deixis | instruction', XK), ('pi0.5 with Deixis | instruction', PK)):
        T(
            L,
            row,
            3,
            f'Neg. Succ., trained with the instruction, fixed prompt at test (per-seed counts, {FPN_T}; {arm})',
            lambda a=arm: rate(b3rows(a, 'neg2', 'fixed')),
            c0='fixed',
        )
        truth(
            f'tab:dropout: per-episode rows of {arm} on the second negation set ({NEG2I}) = the per-seed counts of {FPN_T}',
            'same counts',
            all(
                sum(int(r['success']) for r in rows(NEG2I, seeds=(k,), arm=arm)) == int(c['success'])
                and len(rows(NEG2I, seeds=(k,), arm=arm)) == int(c['n'])
                for k in K3
                for c in fp_rows(arm, 'second negation test set', 'instruction (as trained)')
                if c['seed'] == str(k)
            ),
            'per seed',
            rows(NEG2I, arm=arm),
        )
    ks, F, I = hit_pairs()
    T(
        L,
        'X-VLA with Deixis | fixed',
        4,
        f'CF-Object Succ., hit: successes of {XD} among the paired episodes with both first pick points on the item',
        lambda: V(sum(F[k]['success'] == '1' for k in ks), [F[k] for k in ks]),
        c0='fixed',
    )
    T(
        L,
        'X-VLA with Deixis | fixed',
        4,
        'CF-Object Succ., hit: paired episodes with both first pick points on the item',
        lambda: V(len(ks), [F[k] for k in ks]),
        k=1,
        c0='fixed',
    )
    T(
        L,
        'X-VLA with Deixis | instruction',
        4,
        f'CF-Object Succ., hit: successes of {XK} among these episodes',
        lambda: V(sum(I[k]['success'] == '1' for k in ks), [I[k] for k in ks]),
        c0='instruction',
    )
    T(
        L,
        'X-VLA with Deixis | instruction',
        4,
        'CF-Object Succ., hit: paired episodes',
        lambda: V(len(ks), [I[k] for k in ks]),
        k=1,
        c0='instruction',
    )
    for pol, arms in (('X-VLA', (XD, XK, 'xvla_half_fixed')), ('pi0.5', (PD, PK, 'pi05_half_fixed'))):
        for st in ('cf70', 'cfo2'):
            kk = [{(r['seed'], r['episode_id'], r['env_seed']) for r in dt_arm(a, st)} for a in arms]
            truth(
                f'tab:dropout: variants of a policy run on the same episodes ({pol}, {st}: seed, episode, environment seed of {", ".join(arms)})',
                'same episodes',
                all(k == kk[0] for k in kk) and len(kk[0]) == 450,
                f'{len(kk[0])} episodes',
                [r for a in arms for r in dt_arm(a, st)],
            )
        kn = [{(r['seed'], r['episode_id'], r['env_seed']) for r in dt_neg2_rows(a)} for a in arms]
        truth(
            f'tab:dropout: variants of a policy run on the same episodes ({pol}, second negation test set: {", ".join(arms)})',
            'same episodes',
            all(k == kn[0] for k in kn) and len(kn[0]) == 324,
            f'{len(kn[0])} episodes',
            [r for a in arms for r in dt_neg2_rows(a)],
        )


def ntasks(rs):
    if 'primitive' in rs[0]:
        return len({(r['primitive'], r['family']) for r in rs})
    return len({r['task_id'] if r.get('task_id') else r['task'] for r in rs})


def tab_e1():
    L = 'tab:e1'
    for c, nm, t, a in E1COLS:
        for q, lab in E1Q:
            grp = 'goal: the bowl that satisfies R' if q in ('aff_R', 'neg_Rp') else 'goal: the other bowl'
            T(
                L,
                f'{grp} | {lab}',
                c,
                f'{nm} ({a}, {q})',
                e1_or_none(t, a, lambda rs, q=q: rate([r for r in rs if r['variant'] == q])),
            )
        T(
            L,
            'goal: the other bowl | Same bowl',
            c,
            f'{nm} ({a}, % of the pairs)',
            e1_or_none(t, a, lambda rs: V(100.0 * e1_stats(rs)['same'] / e1_stats(rs)['n_pairs'], rs)),
        )
        T(
            L,
            'goal: the other bowl | All four',
            c,
            f'{nm} ({a}, % of the states)',
            e1_or_none(t, a, lambda rs: V(100.0 * e1_stats(rs)['four'] / e1_stats(rs)['n_states'], rs)),
        )
        T(
            L,
            'goal: the other bowl | Excluded',
            c,
            f'{nm} ({a}, excluded bowl on the plate under "not R", % of episodes)',
            e1_or_none(t, a, lambda rs: rate([r for r in rs if r['variant'] == 'neg_R'], 'biased')),
        )
    K = 'tab:e1 caption: states per instruction type and seed; pairs; states and seeds'
    X(
        K,
        0,
        'states per instruction type and seed (xvla_deixis, seed 0, aff_R)',
        lambda: V(len(rows('paired_negation_updated', seeds=(0,), arm=XD, variant='aff_R'))),
    )
    X(
        K,
        1,
        'pairs (xvla_deixis)',
        lambda: V(
            e1_stats(rows('paired_negation_updated', arm=XD))['n_pairs'], rows('paired_negation_updated', arm=XD)
        ),
    )
    X(
        K,
        2,
        'states and seeds (xvla_deixis)',
        lambda: V(
            e1_stats(rows('paired_negation_updated', arm=XD))['n_states'], rows('paired_negation_updated', arm=XD)
        ),
    )


def tab_pointing():
    L = 'tab:pointing'
    T(
        L,
        'pi0.5, fine-tuned',
        0,
        'Plate (official states 0-49)',
        lambda: P('libero_pro_official', arm=PB, cell='spa_swap'),
    )
    T(
        L,
        'pi0.5, fine-tuned',
        1,
        'Goal (official states 0-49)',
        lambda: P('libero_pro_official', arm=PB, cell='spa_task_bddl'),
    )
    T(
        L,
        'pi0.5, fine-tuned > + Deixis',
        0,
        'Plate (states 0-39 dev + 40-49)',
        lambda: pro_union(PD, 'spa_swap', 'dev_pi05_updated', 'libero_pro_official_updated'),
    )
    T(
        L,
        'pi0.5, fine-tuned > + Deixis',
        1,
        'Goal (states 0-39 dev + 40-49)',
        lambda: pro_union(PD, 'spa_task_bddl', 'dev_pi05_updated', 'libero_pro_official_updated'),
    )


def tab_vlb():
    L = 'tab:vlb'
    for row, a in (
        ('X-VLA, fine-tuned', 'xvla_finetuned_vlabench'),
        ('X-VLA + Deixis', 'xvla_deixis_vlabench'),
        ('pi0.5, fine-tuned', 'pi05_finetuned_vlabench'),
        ('pi0.5 + Deixis', 'pi05_deixis_vlabench'),
    ):
        for i, f in enumerate(CFF):
            T(
                L,
                row,
                3 * i,
                f'{f} Corr. (first grasp on the instructed object, {a})',
                lambda a=a, f=f: P(VB, 'correct_first_grasp', arm=a, family=f),
            )
            T(L, row, 3 * i + 1, f'{f} Usual (biased, {a})', lambda a=a, f=f: P(VB, 'biased', arm=a, family=f))
            T(L, row, 3 * i + 2, f'{f} Succ. ({a})', lambda a=a, f=f: P(VB, arm=a, family=f))
        T(
            L,
            row,
            9,
            f'No grasp (counterfactual episodes without a stable grasp, {a})',
            lambda a=a: V(100.0 * sum(r['first_stable_grasp'] == '' for r in vb(a)) / len(vb(a)), vb(a)),
        )
        T(L, row, 10, f'Original Corr. ({a})', lambda a=a: P(VB, 'correct_first_grasp', arm=a, family='ID'))
        T(L, row, 11, f'Original Succ. ({a})', lambda a=a: P(VB, arm=a, family='ID'))
    K = 'tab:vlb caption: episodes per cell; states of the original instructions'
    X(
        K,
        0,
        'episodes per arm and family (all equal)',
        lambda: V(
            len(vb('pi05_deixis_vlabench', ('CF-ID',)))
            if len(
                {
                    len(vb(a, (f,)))
                    for a in (
                        'xvla_finetuned_vlabench',
                        'xvla_deixis_vlabench',
                        'pi05_finetuned_vlabench',
                        'pi05_deixis_vlabench',
                    )
                    for f in CFF + ('ID',)
                }
            )
            == 1
            else None,
            rows(VB),
        ),
    )
    X(
        K,
        1,
        'distinct (primitive, k) states of the original instructions (family ID)',
        lambda: V(
            len({(r['primitive'], r['k']) for r in vb('xvla_deixis_vlabench', ('ID',))}),
            vb('xvla_deixis_vlabench', ('ID',)),
        ),
    )

    for pol, rb_, rd in (
        ('X-VLA', 'X-VLA, fine-tuned', 'X-VLA + Deixis'),
        ('pi0.5', 'pi0.5, fine-tuned', 'pi0.5 + Deixis'),
    ):
        for i, f in enumerate(CFF):
            bold_pair(L, 3 * i, f'{f} Corr.', rd, rb_, vlb_ci(pol, (f,), VF['corr']))
            bold_pair(L, 3 * i + 1, f'{f} Usual', rd, rb_, vlb_ci(pol, (f,), VF['usual']), higher=False)
            bold_pair(L, 3 * i + 2, f'{f} Succ.', rd, rb_, vlb_ci(pol, (f,), VF['succ']))
        bold_pair(L, 9, 'No grasp', rd, rb_, vlb_ci(pol, CFF, VF['nograsp']), higher=False)
        bold_pair(L, 10, 'Original Corr.', rd, rb_, vlb_ci(pol, ('ID',), VF['corr']))
        bold_pair(L, 11, 'Original Succ.', rd, rb_, vlb_ci(pol, ('ID',), VF['succ']))


def outcome(r):
    return 'success' if r['success'] == '1' else 'wrong' if r['biased'] == '1' else 'neither'


OC_ARMS = {'xvla_finetuned': XB, 'xvla_deixis': XD, 'pi05_finetuned': PB, 'pi05_deixis': PD}
OC_GROUP = {'bowl': 'bowl', 'objects': 'other'}


GAP_RATES = []


def figures():
    fg = PV['figures']
    current_figures()

    # ---- fig:teaser (validation states): the fine-tuned baselines and the released checkpoints
    REL = {'X-VLA': 'xvla_pretrained', 'pi0.5': 'pi05_pretrained', 'OpenVLA-OFT': 'oft_pretrained'}
    for g in fg['gap']:
        if g['group'].startswith('Fine-tuned'):
            t, a, sd = {'X-VLA': ('dev_xvla_updated', XB, K3), 'pi0.5': ('dev_pi05', PB, K3)}[g['policy']]
        else:
            t, a, sd = 'dev_xvla_and_released', REL[g['policy']], None
        o = lambda t=t, a=a, sd=sd: rows(t, seeds=sd, arm=a, cell='spa_orig')
        c = lambda t=t, a=a, sd=sd: rows(t, seeds=sd, arm=a, cell='cf_spatial')
        nm = f'fig:teaser {g["group"]} / {g["policy"]} ({a})'
        F(f'{nm} original instructions, success (%)', g['orig_succ'], lambda o=o: rate(o()))
        F(f'{nm} counterfactual, success (%)', g['cf_succ'], lambda c=c: rate(c()))
        F(f'{nm} counterfactual, wrong (%)', g['cf_wrong'], lambda c=c: rate(c(), 'biased'))
        GAP_RATES.append(
            dict(
                group=g['group'],
                policy=g['policy'],
                orig_succ=rate(o()).value,
                cf_succ=rate(c()).value,
                cf_wrong=rate(c(), 'biased').value,
                sources=o() + c(),
            )
        )
        meta = json.loads((ROOT / 'data/figure1_counts.json').read_bytes())
        g = next(x for x in meta if x['group'] == g['group'] and x['policy'] == g['policy'])
        nm = 'supplement: ' + nm
        F(f'{nm} original episodes', g['n']['orig'], lambda o=o: V(len(o()), o()))
        F(f'{nm} counterfactual episodes', g['n']['cf'], lambda c=c: V(len(c()), c()))
        F(f'{nm} original successes (count)', g['counts']['orig_success'], lambda o=o: count(o()))
        F(f'{nm} counterfactual successes (count)', g['counts']['cf_success'], lambda c=c: count(c()))
        F(f'{nm} counterfactual wrong (count)', g['counts']['cf_wrong'], lambda c=c: count(c(), 'biased'))
        for s, v in enumerate(g.get('orig_succ_per_seed') or []):
            F(
                f'{nm} original instructions, success, seed {s} (%)',
                v,
                lambda t=t, a=a, s=s: P(t, seeds=(s,), arm=a, cell='spa_orig'),
            )
        rng_ = lambda rs: f"{min(int(r['initial_state']) for r in rs)}-{max(int(r['initial_state']) for r in rs)}"
        truth(
            f'{nm} initial states (original / counterfactual)',
            f"{g['states']['orig']} / {g['states']['cf']}",
            rng_(o()) == g['states']['orig'] and rng_(c()) == g['states']['cf'],
            f'{rng_(o())} / {rng_(c())}',
            o() + c(),
        )
    X(
        'sec3: original episodes of released X-VLA',
        0,
        'xvla_pretrained spa_orig episodes',
        lambda: V(len(rows('dev_xvla_and_released', seeds=None, arm='xvla_pretrained', cell='spa_orig'))),
    )
    X(
        'fig:outcomes caption: episodes per bar in (c)',
        0,
        'episodes per arm and instruction kind (all equal)',
        lambda: V(
            len(vb('pi05_deixis_vlabench', ('CF-ID',)))
            if len(
                {
                    len(vb(a, (f,)))
                    for a in (
                        'xvla_finetuned_vlabench',
                        'xvla_deixis_vlabench',
                        'pi05_finetuned_vlabench',
                        'pi05_deixis_vlabench',
                    )
                    for f in CFF
                }
            )
            == 1
            else None,
            rows(VB),
        ),
    )


def lang_rows():
    R_ = {}
    for nm, fn in (('before', 'negation_original_rows.jsonl'), ('after', 'multilingual_rows.jsonl')):
        R_[nm] = [
            dict(json.loads(l), _t=f'pointer_accuracy/{fn}')
            for l in (PA / fn).read_text(encoding='utf-8').splitlines()
            if l.strip()
        ]
    return R_


def lang_hit(rs, lang):
    cf = [r for r in rs if r['kind'] == 'cf' and r['lang'] == lang and r['role'] == 'pick']
    return V(100.0 * sum(bool(r['hit']) for r in cf) / len(cf), cf)


# ------------------------------------------------------------------------------------------------ Figure trade (replaces the table of points against words)
CONFLICT = 'points_vs_words_conflict'


def neither(a, c):
    """neither bowl on the plate: no bowl (none) or another object (other)"""
    rs = rows(CONFLICT, arm=a, condition=c)
    return V(100.0 * sum(r['none'] == '1' or r['other'] == '1' for r in rs) / len(rs), rs)


def pb(key, what, v, lo, hi, rs, note=''):
    """a sentence in words (its anchor must be in the paper source), tested against the range its words cover"""
    phrase(key)
    band(
        f'text "{key}" ({what})',
        f'<= {hi:g}' if lo <= -1e8 else f'>= {lo:g}' if hi >= 1e8 else f'{lo:g}..{hi:g}',
        v,
        lo,
        hi,
        rs,
        note,
    )


def pt(key, what, paper, ok, value, rs, note=''):
    phrase(key)
    truth(f'text "{key}" ({what})', paper, ok, value, rs, note)


BIG = 1e9


def vlb_completion_interval():
    pairs, rs = vlb_pairs('pi0.5', 'success')
    low, high, nt = vlb_boot(pairs, lambda k: k[:2])
    note = (
        f'Paired completion difference, {len(pairs)} pairs, {nt} task clusters (family, primitive), '
        f'{vlb_boot.__defaults__[-1]} draws, random.Random(0), same order and quantiles as tab:ci.'
    )
    for i, (side, value) in enumerate((('low', low), ('high', high))):
        X('VLABench task success, pi0.5 task interval', i, 'tasks 95% ' + side, lambda: V(value, rs, note))


def vlb_task_diff(pol):
    """task success on VLABench 80-99, Deixis minus baseline, paired by (family, primitive, k, seed); state-bootstrap interval as ci_row_vlb"""
    P2, rs = vlb_pairs(pol, 'success')
    lo, hi, _ = vlb_boot(P2, lambda k: k[:3])
    return 100.0 * sum(x - y for x, y in P2.values()) / len(P2), lo, hi, rs


def app_pro_leak():
    K = 'app:leak: negation test instructions that follow the training template / all (words)'
    X(K, 0, 'distinct matching instructions', lambda: V(history.DATA['n_matching'], note='aggregate_counts.json'))
    X(K, 1, 'distinct instructions', lambda: V(history.DATA['n_unique'], note='aggregate_counts.json'))


def robustness_text():

    para = {a: {v: rate(para_rows(a, v)).value for v in 'LSF'} for _, a in PARA}
    po = {a: rate(para_orig(a)).value for _, a in PARA}
    K = 'Shift in pixels'
    X(K, 0, 'shift of the run variant off6 (pixels)', lambda: V(6, rows(RB, set='pointer_noise', variant='off6')))
    nz = {
        pol: [rate(rb_none(pol)).value] + [P(RB, set='pointer_noise', arm=a, variant=v).value for v in ('px4', 'px8')]
        for pol, a in (('X-VLA', XD), ('pi0.5', PD))
    }
    truth(
        f'text "{K}" (Gaussian noise: None > sigma 4 > sigma 8, both policies)',
        'gradually',
        all(v[0] > v[1] > v[2] for v in nz.values()),
        '; '.join(f'{p} ' + ' > '.join(f'{x:.1f}' for x in v) for p, v in nz.items()),
        rows(RB, set='pointer_noise'),
    )
    for pol, a in (('X-VLA', XD), ('pi0.5', PD)):
        sh, re_ = P(RB, set='pointer_noise', arm=a, variant='off6'), P(RB, set='pointer_noise', arm=a, variant='none')
        nn = rate(rb_none(pol))
        nt = f'shift {sh.value:.1f}, unperturbed again {re_.value:.1f}, column None {nn.value:.1f}'
        if pol == 'X-VLA':
            for ref, rv in (('the unperturbed episodes run again in the same batch', re_), ('column None', nn)):
                band(
                    f'text "{K}" (X-VLA: shift - {ref}, points; unchanged = within 3)',
                    'unchanged',
                    sh.value - rv.value,
                    -3.0,
                    3.0,
                    sh.rows + rv.rows,
                    note=nt,
                )
        else:
            for i, x in enumerate([min(re_.value, nn.value) - sh.value, abs(nn.value - re_.value)]):
                X('Shift differences', i, 'pi0.5', lambda: V(x, sh.rows + re_.rows + nn.rows))

    K = 'app:robust: kinds of rule-based paraphrase (word)'
    X(
        K,
        0,
        'distinct paraphrase variants (L, S, F)',
        lambda: V(len({r['variant'] for r in rows(RB, set='paraphrase')}), rows(RB, set='paraphrase')),
    )
    K = 'app:robust: both policies with Deixis stay within five points of their success with the original instructions under every kind; both baselines place the wrong bowl in more than half of the paraphrased episodes (phrase)'
    for a in (XD, PD):
        pb(
            K,
            f'{a}: largest |paraphrase success - Orig.| over the three kinds (points; within five = <= 5)',
            max(abs(x - po[a]) for x in para[a].values()),
            0.0,
            5.0,
            rows(RB, set='paraphrase', arm=a),
            note=', '.join(f'{v} {para[a][v]:.0f}' for v in 'LSF') + f'; Orig. {po[a]:.0f}',
        )
    for a in (XB, PB):
        w = {v: rate(para_rows(a, v), 'biased').value for v in 'LSF'}
        pb(
            K,
            f'{a}: wrong placements under each paraphrase kind (lowest; more than half = > 50)',
            min(w.values()),
            50.0 + 1e-9,
            BIG,
            rows(RB, set='paraphrase', arm=a),
            note=', '.join(f'{v} {x:.0f}' for v, x in w.items()),
        )


def ic_rows(pol, sch):
    return rows(IC, policy=pol, query_schedule=sch)


def ic_ms(rs):
    return [float(x) for r in rs for x in r['pointer_ms'].split(';') if x != '']


def ic_speed(rs):
    return sum(float(r['steps']) for r in rs) / sum(float(r['elapsed_seconds']) for r in rs)


def ic_paired():
    """runs/STAGE: success(stage) - success(every_chunk), pi0.5, same validation episodes and seeds; 95% bootstrap over episodes (the job,
    its three seeds together), sorted job ids, random.Random(20261130), 10,000 resamples, linearly interpolated 2.5% / 97.5% quantiles"""
    A = {(r['episode_id'], r['seed']): int(r['success']) for r in ic_rows('pi0.5', 'stage')}
    B = {(r['episode_id'], r['seed']): int(r['success']) for r in ic_rows('pi0.5', 'every_chunk')}
    assert set(A) == set(B), 'unpaired episodes'
    g = collections.defaultdict(list)
    for k in A:
        g[k[0]].append(A[k] - B[k])
    ks = sorted(g)
    rng = random.Random(20261130)
    bs = []
    for _ in range(10000):
        s = [g[ks[rng.randrange(len(ks))]] for _ in ks]
        bs.append(100.0 * sum(map(sum, s)) / sum(map(len, s)))
    bs.sort()
    q = lambda p: (lambda h: bs[int(h)] + (bs[min(int(h) + 1, len(bs) - 1)] - bs[int(h)]) * (h - int(h)))(
        (len(bs) - 1) * p
    )
    return 100.0 * sum(A[k] - B[k] for k in A) / len(A), q(0.025), q(0.975)


def inference_cost_text():
    xe, pe, ps = ic_rows('X-VLA', 'every_chunk'), ic_rows('pi0.5', 'every_chunk'), ic_rows('pi0.5', 'stage')
    truth(
        'App. inference cost: the runs are the CF-Spatial validation runs of tab:ablate (X-VLA and pi0.5 with Deixis, every chunk: same episodes and outcomes)',
        'same',
        sorted((r['episode_id'], r['seed'], r['success']) for r in xe)
        == sorted(
            (r['episode_id'], r['seed'], r['success']) for r in rows('dev_xvla_updated', arm=XD, cell='cf_spatial')
        )
        and sorted((r['episode_id'], r['seed'], r['success']) for r in pe)
        == sorted(
            (r['episode_id'], r['seed'], r['success'])
            for r in rows('dev_pi05_updated', arm=PD, cell='cf_spatial', variant='wrist gated; crop')
        ),
        f'{len(xe)} / {len(pe)} episodes',
        xe + pe,
    )
    K = 'app:training: pointer query time (median), X-VLA (s), X-VLA queries per episode (word), pi0.5 (s)'
    X(K, 0, 'median of every logged pointer call, X-VLA (s)', lambda: V(statistics.median(ic_ms(xe)) / 1000, xe))
    X(
        K,
        1,
        'pointer calls per episode, X-VLA (mean)',
        lambda: V(sum(int(r['pointer_calls']) for r in xe) / len(xe), xe),
    )
    X(
        K,
        2,
        'median of every logged pointer call, pi0.5, every chunk (s)',
        lambda: V(statistics.median(ic_ms(pe)) / 1000, pe),
    )
    K = 'app:training: pointer share of the pi0.5 wall-clock time (%), pi0.5 environment steps per second'
    X(
        K,
        0,
        'pi0.5, every chunk: sum of pointer time / sum of episode wall time (%)',
        lambda: V(100 * sum(ic_ms(pe)) / 1000 / sum(float(r['elapsed_seconds']) for r in pe), pe),
    )
    X(K, 1, 'pi0.5, every chunk: environment steps per second (pooled)', lambda: V(ic_speed(pe), pe))
    d, lo, hi = ic_paired()
    K = 'app:training: two-query speed and query count'
    X(
        K,
        1,
        'pi0.5, stage: pointer calls per episode (mean)',
        lambda: V(sum(int(r['pointer_calls']) for r in ps) / len(ps), ps),
    )
    X(K, 0, 'pi0.5, stage: environment steps per second (pooled)', lambda: V(ic_speed(ps), ps))
    for j, x in enumerate((d, lo, hi)):
        T(
            'tab:cost',
            'CF-Spatial, validation',
            int(j > 0),
            ('change', 'low', 'high')[j],
            lambda: V(x, ps + pe),
            k=int(j == 2),
        )

    pt(
        'limitations: querying the pointer before every action chunk takes most of the time of a pi0.5 episode (phrase)',
        'pointer share of the pi0.5 wall time > 50%',
        'most',
        sum(ic_ms(pe)) / 1000 / sum(float(r['elapsed_seconds']) for r in pe) > 0.5,
        f"{100 * sum(ic_ms(pe)) / 1000 / sum(float(r['elapsed_seconds']) for r in pe):.1f}%",
        pe,
    )
    K = 'Two-query throughput (word)'
    X(K, 0, 'pi0.5 steps per second, stage / every chunk', lambda: V(ic_speed(ps) / ic_speed(pe), ps + pe))


def three_bowls_sec62():

    S = h7_states()
    st = list(S.values())
    conj = sum(r['rel_kind'] == 'conj' for r in st) / len(st)
    pb(
        'sec5.2: most test instructions name the bowl by two relations to two landmarks (phrase)',
        'share of the test instructions that join two relations (rel_kind conj)',
        conj,
        0.5 + 1e-9,
        BIG,
        st,
    )


def ic_test():

    rng = random.Random(0)
    out = {}
    for s in ('cf70', 'cfo2', 'neg2'):
        rs = [r for r in rows('inference_cost_test', set=s)]
        by = {(r['query_schedule'], int(r['seed']), r['episode_id']): r for r in rs}
        ids = sorted({k[2] for k in by})
        states = collections.OrderedDict()
        for k in K3:
            for i in ids:
                states.setdefault(i, []).append(
                    (int(by[('stage', k, i)]['success']), int(by[('every_chunk', k, i)]['success']))
                )
        st = list(states.values())

        def dsucc(ss):
            ps = [p for x in ss for p in x]
            return 100 * (sum(a for a, _ in ps) - sum(b for _, b in ps)) / len(ps)

        def dummy(ss):
            return 0.0

        v = sorted(dsucc([st[rng.randrange(len(st))] for _ in st]) for _ in range(10000))
        out[s] = (dsucc(st), v[int(0.025 * 10000)], v[int(0.975 * 10000) - 1], rs)
        for _ in range(
            1 + (s != 'neg2')
        ):  # pointer wall share, wrong placement: draws of the generator that follow the success interval
            for _ in range(10000):
                for _ in st:
                    rng.randrange(len(st))
    return out


def check_appendix():

    T_ = ic_test()
    for i, (s, nm) in enumerate(
        (('cf70', 'CF-Spatial 70-79'), ('cfo2', 'CF-Object v2'), ('neg2', 'second negation set'))
    ):
        for j, lab in enumerate(('change', '95% low', '95% high')):
            T(
                'tab:cost',
                ('CF-Spatial, test', 'CF-Object, test', 'Negation, second set')[i],
                int(j > 0),
                lab,
                lambda: V(T_[s][j], T_[s][3]),
                k=int(j == 2),
            )
    # ---- Relation-swap pairs (App. h1)
    P_ = {a: {r['id']: r for r in load('h1c_pointer_test')} for a in ('three_bowls_rewritten',)}
    PR = load('h1c_pointer_test')
    CL = load('h1c_closed_loop')

    def stats(hit):
        S = sorted({k[0] for k in hit})
        one = both = lat = dep = four = 0.0
        for s in S:
            h = {sl: hit[(s, sl)] for sl in ('L1', 'L2', 'D1', 'D2')}
            one += sum(h.values())
            a, b = h['L1'] * h['L2'], h['D1'] * h['D2']
            lat += a
            dep += b
            both += a + b
            four += a * b
        n = len(S)
        return dict(
            single=100 * one / (4 * n),
            pair=100 * both / (2 * n),
            lat=100 * lat / n,
            dep=100 * dep / n,
            four=100 * four / n,
            n=n,
        )

    ptr = lambda a: stats({(r['state_id'], r['slot']): float(r[f'picked_{a}'] == r['referent']) for r in PR})
    cl = lambda pol: (lambda ps: {k: sum(p[k] for p in ps) / 3 for k in ps[0]})(
        [
            stats(
                {
                    (r['state_id'], r['slot']): float(r['success'])
                    for r in CL
                    if r['policy'] == pol and r['seed'] == str(k)
                }
            )
            for k in K3
        ]
    )
    K = 'app:h1: relation-swap pairs, new states and pairs'
    X(
        K,
        0,
        'states of the contrast set (h1c_pointer_test, distinct state_id)',
        lambda: V(len({r['state_id'] for r in PR}), PR),
    )
    X(
        K,
        1,
        'pairs (two per state: left-right swap, front-behind swap)',
        lambda: V(len({r['state_id'] for r in PR}) * 2, PR),
    )
    K = 'app:h1: relation-swap pairs, three-bowl pointer (with or without the restating step): instructions right, pairs right on both, chance'
    X(
        K,
        0,
        'three-bowl pointer with the restating step (three_bowls_rewritten): instructions right (%)',
        lambda: V(ptr('three_bowls_rewritten')['single'], PR),
    )
    X(
        K,
        1,
        'three-bowl pointer with the restating step (three_bowls_rewritten): pairs right on both (%)',
        lambda: V(ptr('three_bowls_rewritten')['pair'], PR),
    )
    X(K, 2, 'chance, one instruction of three bowls (%)', lambda: V(100.0 / 3, PR))
    X(K, 3, 'chance, both instructions of a pair (%)', lambda: V(100.0 / 9, PR))
    truth(
        f'text "{K}" (the same with and without the restating step: three_bowls_pointer = three_bowls_rewritten, every instruction)',
        'identical',
        all(r['picked_three_bowls_pointer'] == r['picked_three_bowls_rewritten'] for r in PR),
        f"{sum(r['picked_three_bowls_pointer'] != r['picked_three_bowls_rewritten'] for r in PR)} instructions differ",
        PR,
    )
    pt(
        'app:h1: relation-swap pairs, pairs that swap front and behind are harder than pairs that swap left and right (phrase)',
        'three-bowl pointer: pairs right on both, front-behind swap < left-right swap',
        'yes',
        ptr('three_bowls_rewritten')['dep'] < ptr('three_bowls_rewritten')['lat'],
        f"front-behind {ptr('three_bowls_rewritten')['dep']:.1f}, left-right {ptr('three_bowls_rewritten')['lat']:.1f}",
        PR,
    )
    K = 'app:h1: relation-swap pairs, negation pointer, and closed loop on N states: X-VLA / pi0.5 success'
    X(
        K,
        0,
        'negation pointer (negation_pointer_rw): instructions right (%)',
        lambda: V(ptr('negation_pointer_rw')['single'], PR),
    )
    X(
        K,
        1,
        'negation pointer (negation_pointer_rw): pairs right on both (%)',
        lambda: V(ptr('negation_pointer_rw')['pair'], PR),
    )
    X(
        K,
        2,
        'states of the closed-loop subset',
        lambda: V(len({r['state_id'] for r in CL if r['policy'] == 'X-VLA'}), CL),
    )
    X(
        K,
        3,
        'X-VLA with Deixis, closed loop: success over the 27 states x four instructions x three seeds (%)',
        lambda: V(cl('X-VLA')['single'], CL),
    )
    X(K, 4, 'pi0.5 with Deixis, closed loop: success (%)', lambda: V(cl('pi0.5')['single'], CL))


def three_bowls_text():

    S = h7_states()
    st = list(S.values())
    X('app:h1: test set states', 0, f'states ({H7S})', lambda: V(len({r['state_id'] for r in st}), st))
    X(
        'app:h1: layouts of the negation test set used (word)',
        0,
        f'distinct layouts (task_key) of {H7S}; the closed-loop runs use the same',
        lambda: V(
            len({r['task_key'] for r in st})
            if {r['task_key'] for r in st} == {r['task_key'] for r in h7_cl(XD)}
            else None,
            st,
        ),
    )
    ho = json.loads((TBD / 'excluded_pairs.json').read_text(encoding='utf-8'))['excluded_combos']
    hp_ = {c.rsplit('|', 1)[0] for c in ho}

    def pairs_of(c):
        kind, rest = c.split(':', 1) if ':' in c else ('', c)
        rels, lms, _ = rest.split('|')
        return [f'{r}|{l}' for r, l in zip(rels.split('+'), lms.split('+'))] if kind == 'conj' else [f'{rels}|{lms}']

    X(
        'app:h1: held-out relation and landmark pairs',
        0,
        'relation|landmark pairs of three_bowls/data/excluded_pairs.json',
        lambda: V(len(hp_) if len(ho) == 2 * len(hp_) else None),
    )
    ok = sum((any(p in hp_ for p in pairs_of(r['combo']))) == (r['excluded'] == '1') for r in st)
    truth(
        'text "app:h1: held-out pairs" (column excluded = the instruction uses one of these pairs)',
        'all instructions',
        ok == len(st),
        f'{ok} of {len(st)}',
        st,
    )
    pb(
        'app:h1: held-out relation and landmark pairs',
        'share of the test instructions with a held-out pair (most = > 50%)',
        sum(r['excluded'] == '1' for r in st) / len(st),
        0.5 + 1e-9,
        BIG,
        st,
    )
    X(
        'app:h1: negated phrasings that never occur in training (word)',
        0,
        'distinct phrasings (neg_template) of the negated test instructions',
        lambda: V(len({r['neg_template'] for r in st if r['polarity'] == 'neg'}), st),
    )
    DIR = {'left_of', 'right_of', 'front_of', 'behind'}

    def two_dirs(c):
        if not c.startswith('conj:'):
            return False
        rels, lms, _ = c.split(':', 1)[1].split('|')
        r_, l_ = rels.split('+'), lms.split('+')
        return len(r_) == 2 and set(r_) <= DIR and len(l_) == 2 and l_[0] != l_[1]

    K = 'app:h1: most instructions join two direction words with two different landmarks, the rest use between or next to (phrase)'
    rest = sorted({r['rel_kind'] for r in st if not two_dirs(r['combo'])})
    pb(
        K,
        'share of the test instructions with two direction words and two landmarks',
        sum(two_dirs(r['combo']) for r in st) / len(st),
        0.5 + 1e-9,
        BIG,
        st,
        note=f'other instructions: {rest}',
    )
    pt(
        K,
        'relation kind of the other instructions',
        'between, next to',
        set(rest) <= {'between', 'next_to'},
        ', '.join(rest),
        st,
    )
    rules = sorted(k[len('pick_') :] for k in st[0] if k.startswith('pick_'))
    four = {n: h7_ptr(h7_rule(n))['four'] for n in rules}
    nf = {n: h7_ptr(h7_rule(n))['pair'] for n in rules if n.startswith(('NEAR_', 'FAR_'))}
    K = 'app:h1: no nearest or farthest rule is right on both instructions of a pair that joins two relations; none of the N shortcut rules gets all four of any state'
    X(K, 0, f'rules of the shortcut list (columns pick_<rule> of {H7S})', lambda: V(len(rules), st))
    truth(
        f'text "{K}" (every rule: Four = 0)',
        'none',
        max(four.values()) == 0,
        f'highest Four {max(four.values()):.1f} ({max(four, key=four.get)})',
        st,
    )
    truth(
        f'text "{K}" (nearest / farthest rules NEAR_*, FAR_*: pairs that join two relations with both instructions right = 0)',
        'none',
        len(nf) == 6 and max(nf.values()) == 0,
        ', '.join(f'{n} {v:.1f}' for n, v in sorted(nf.items())),
        st,
    )
    P_ = {lab: h7_ptr(h7_pt(lab)) for _, lab in H1P}
    pt(
        'app:h1: the restating step helps mostly on negated instructions (phrase)',
        'three-bowl and negation pointer: gain from restating on negated > on affirmative instructions',
        'yes',
        all(
            P_[f'{p} + rewrite']['neg'] - P_[q]['neg'] > P_[f'{p} + rewrite']['aff'] - P_[q]['aff']
            for p, q in (('retrained', 'retrained'), ('negation', 'negation pointer'))
        ),
        '; '.join(
            f"{q}: neg {P_[q]['neg']:.1f} -> {P_[p + ' + rewrite']['neg']:.1f}, aff {P_[q]['aff']:.1f} -> {P_[p + ' + rewrite']['aff']:.1f}"
            for p, q in (('retrained', 'retrained'), ('negation', 'negation pointer'))
        ),
        h7_pt('retrained'),
    )
    k = P_['retrained + rewrite']
    pt(
        'app:h1: between and next to are almost always right; the misses fall on instructions that join two relations (phrase)',
        'three-bowl pointer with restating: between and next to >= 95% right; >= 90% of the misses on instructions that join two relations',
        'yes',
        k['kind']['between'] >= 95
        and k['kind']['next_to'] >= 95
        and k['misses']['conj'] / sum(k['misses'].values()) >= 0.9,
        f"between {k['kind']['between']:.1f}, next to {k['kind']['next_to']:.1f}; misses {dict(k['misses'])}",
        h7_pt('retrained + rewrite'),
    )
    cols = [key for _, key, _ in H1COLS]
    X(
        'app:h1: closed loop, episodes per seed',
        0,
        f'{XD} episodes, seed 0 ({H7C})',
        lambda: V(len(h7_cl(XD, k=(0,))), h7_cl(XD)),
    )
    truth(
        'text "app:h1: first ten test states of each layout"',
        '10 states per layout',
        set(collections.Counter(s for s, _ in {(r['task_key'], r['state_id']) for r in h7_cl(XD)}).values()) == {10},
        str(sorted(collections.Counter(s for s, _ in {(r['task_key'], r['state_id']) for r in h7_cl(XD)}).items())[:3]),
        h7_cl(XD),
    )
    K = 'app:h1: closed loop, Deixis - baseline success, X-VLA / pi0.5 (points, 95% interval)'
    for i, (b, d) in enumerate(((XB, XD), (PB, PD))):
        h = h7_diff(b, d)
        X(K, 3 * i, f'{d} - {b}, paired over (state, instruction, seed)', lambda h=h: V(h[0], h[3]))
        X(
            K,
            3 * i + 1,
            '95% low (states resampled with all their instructions and seeds; boot(): random.Random(20261130), 10,000)',
            lambda h=h: V(h[1], h[3]),
        )
        X(K, 3 * i + 2, '95% high', lambda h=h: V(h[2], h[3]))

    for i, (b, d) in enumerate(((XB, XD), (PB, PD))):
        h = h7_diff(b, d, mode='none')
        for j, nm in enumerate(('gain', '95% low', '95% high')):
            X('Three bowls without restating', 3 * i + j, d + ' ' + nm, lambda: V(h[j], h[3]))
        data = h7_cl(d)
        p = h1_cl(data)
        key = 'Three bowls placement and first pick'
        pb(key, d + ' correct among placements, about half', p['correct'], 45, 55, data)

    appendix_expanded()


def dt_neg2_rows(arm):

    if arm in ('xvla_deixis', 'pi05_deixis'):
        return rows(NEG2, arm=arm)
    if arm in ('xvla_half_fixed', 'pi05_half_fixed'):
        return rows(DO, arm=arm, set='negation_test_second')
    if arm in ('xvla_deixis_instruction', 'pi05_deixis_instruction'):
        return rows(NEG2I, arm=arm)
    raise KeyError(arm)


def both_rows(arm):

    C = {(r['episode_id'], r['seed']): r for r in rows(C70, arm=arm, variant=notcag)}
    O = {(r['cf_job_id'], r['seed']): r for r in rows(ORIG, arm=arm)}
    assert set(C) == set(O) and len(C) == 450, ('unpaired original / counterfactual episodes', arm, len(C), len(O))
    return [
        dict(C[k], success=str(int(C[k]['success'] == '1' and O[k]['success'] == '1')), _t=C70 + ' x ' + ORIG)
        for k in sorted(C)
    ]


def lib_ci(A, B, field='success', cluster=lambda r: r['episode_id']):
    """paired difference A - B (points) and its 95% state-bootstrap interval (boot(): 10,000 resamples, random.Random(20261130))"""
    if 'cluster_size' in A[0]:
        d, _, sl, sh, *_ = history.as_float(A, B)
        return d, sl, sh, A + B
    P_ = pairs(A, B, field)
    lo, hi, _ = boot(P_, cluster)
    return 100.0 * sum(a - b for *_, a, b in P_) / len(P_), lo, hi, A + B


def vkey(r):
    return (r['family'], r['primitive'], int(r['k']), int(r['seed']))


def vlb_ci(pol, fams, fn):
    """VLABench test states 80-99, Deixis - baseline of fn(row), paired by (family, primitive, k, seed); vlb_boot() over states"""
    base, rp = VLB_ARMS[pol]
    A, B = vb(rp, fams), vb(base, fams)
    a = {vkey(r): fn(r) for r in A}
    b = {vkey(r): fn(r) for r in B}
    assert set(a) == set(b) and len(a) == len(A) == len(B), 'unpaired VLABench episodes'
    P2 = {k: (a[k], b[k]) for k in a}
    lo, hi, _ = vlb_boot(P2, lambda k: k[:3])
    return 100.0 * sum(x - y for x, y in P2.values()) / len(P2), lo, hi, A + B


def is_bold(label, row, col, c0=None):
    """whether the LaTeX cell of column col (0 = first value column) is set in \\textbf"""
    for r in PV['tables'][label]['rows']:
        if r['row'] == row and (c0 is None or r['cells'][0] == c0):
            return '\\textbf' in r['latex'].split('&')[col + 1]
    raise KeyError((label, row, c0))


def bold_pair(label, col, colname, row_d, row_b, ci, higher=True, k=None):

    d, lo, hi, rs = ci
    sep = lo > 0 or hi < 0
    want_d = sep and ((d > 0) == higher)
    want_b = sep and ((d > 0) != higher)
    got_d, got_b = is_bold(label, row_d, col), is_bold(label, row_b, col)
    ok = (got_d, got_b) == (want_d, want_b)
    BOLD[label].append((f'{row_d} / {row_b} {colname}', ok))
    truth(
        f'{label} bold rule: {row_d} vs {row_b}, {colname} (Deixis - baseline {d:+.1f}, state 95% [{lo:.1f}, {hi:.1f}])',
        f"bold: {'Deixis' if got_d else ''}{'baseline' if got_b else ''}{'none' if not (got_d or got_b) else ''}",
        ok,
        f"rule: {'Deixis' if want_d else ''}{'baseline' if want_b else ''}{'none' if not (want_d or want_b) else ''}",
        rs,
    )


def hit_pairs():

    F = {(r['episode_id'], r['seed']): r for r in dt_arm(XD, 'cfo2')}
    I = {(r['episode_id'], r['seed']): r for r in dt_arm(XK, 'cfo2')}
    assert set(F) == set(I) and len(F) == 450, 'unpaired CF-Object episodes'
    ks = sorted(k for k in F if F[k]['first_ref_hit'] == '1' and I[k]['first_ref_hit'] == '1')
    return ks, F, I


def fig_boot(A_rows, B_rows, n=10000, seed=20261214):

    A = {(r['episode_id'], r['seed']): int(r['success']) for r in A_rows}
    B = {(r['episode_id'], r['seed']): int(r['success']) for r in B_rows}
    assert set(A) == set(B) and len(A) == len(A_rows) == len(B_rows), 'unpaired episodes'
    g = collections.defaultdict(list)
    for k in A:
        g[k[0]].append(A[k] - B[k])
    ks = sorted(g)
    sums = [(sum(g[c]), len(g[c])) for c in ks]
    rng = random.Random(seed)
    est = []
    for _ in range(n):
        s = m = 0
        for _ in ks:
            x, y = sums[rng.randrange(len(ks))]
            s += x
            m += y
        est.append(100.0 * s / m)
    est.sort()
    return 100.0 * sum(A[k] - B[k] for k in A) / len(A), est[int(0.025 * n)], est[int(0.975 * n) - 1], len(ks)


def h7_diff(b, d, mode='rw3'):

    A, B = h7_cl(d, mode=mode), h7_cl(b)
    ka = {(r['state_id'], r['slot'], r['seed']): r for r in A}
    kb = {(r['state_id'], r['slot'], r['seed']): r for r in B}
    assert len(ka) == len(A) and len(kb) == len(B) and set(ka) == set(kb), 'unpaired three-bowl units'
    P_ = [(ka[u], kb[u], int(ka[u]['success']), int(kb[u]['success'])) for u in sorted(ka)]
    lo, hi, n = boot(P_, lambda r: r['state_id'])
    return 100.0 * sum(x - y for *_, x, y in P_) / len(P_), lo, hi, A + B


def trade_diff(pol, st):
    f, i = (XD, XK) if pol == 'X-VLA' else (PD, PK)
    get = (lambda a: dt_arm(a, st)) if st != 'neg2' else dt_neg2_rows
    d, lo, hi, _ = fig_boot(get(i), get(f))
    return d, lo, hi, get(i) + get(f)


def check_text():
    c70 = lambda a, **f: [r for r in main_arm(a, 'spatial') if all(r[k] == v for k, v in f.items())]
    # ------------------------------------------------------------------ abstract, introduction, Sec. 6.1 headline
    for policy, arms in (('X-VLA', (XB, XD)), ('pi0.5', (PB, PD))):
        for i, arm in enumerate(arms):
            X(f'abstract: CF-Spatial success, {policy} baseline and Deixis', i, arm, lambda arm=arm: rate(c70(arm)))
    for b, d in ((XB, XD), (PB, PD)):
        pb(
            'intro: both policies gain over forty points (phrase)',
            d,
            rate(c70(d)).value - rate(c70(b)).value,
            40.00001,
            BIG,
            c70(d) + c70(b),
        )
    for arm in (XD, PD):
        rr = main_arm(arm, 'spatial')
        pt(
            'sec5.1: both policies with Deixis follow counterfactual instructions far more often and seldom leave a wrong object (phrase)',
            arm,
            'more than half',
            rate(rr).value > 50,
            rate(rr).value,
            rr,
        )
    gx, gp = (
        rate(vb(VLB_ARMS[p][1]), 'correct_first_grasp').value - rate(vb(VLB_ARMS[p][0]), 'correct_first_grasp').value
        for p in ('X-VLA', 'pi0.5')
    )
    tx, tp = vlb_task_diff('X-VLA'), vlb_task_diff('pi0.5')
    cgx, cgp = vlb_ci('X-VLA', CFF, VF['corr']), vlb_ci('pi0.5', CFF, VF['corr'])
    pt(
        'abstract: both improve first grasp and pi0.5 improves task success (phrase)',
        'grasp gains both, task gain pi0.5',
        'positive lower limits',
        cgx[1] > 0 and cgp[1] > 0 and tp[1] > 0,
        f'grasp {cgx[0]:+.1f} [{cgx[1]:.1f}, {cgx[2]:.1f}] / {cgp[0]:+.1f} [{cgp[1]:.1f}, {cgp[2]:.1f}]; task {tx[0]:+.1f} [{tx[1]:.1f}, {tx[2]:.1f}] / '
        f'{tp[0]:+.1f} [{tp[1]:.1f}, {tp[2]:.1f}]',
        tx[3] + tp[3],
    )
    pt(
        'intro: on VLABench both first grasp the instructed object more often (phrase)',
        'first grasp on the instructed object, Deixis - baseline: interval above 0, both',
        'more often',
        cgx[1] > 0 and cgp[1] > 0,
        f'{cgx[0]:+.1f} [{cgx[1]:.1f}, {cgx[2]:.1f}] / {cgp[0]:+.1f} [{cgp[1]:.1f}, {cgp[2]:.1f}]',
        cgx[3] + cgp[3],
    )
    N1 = lambda a, **f: rows('neg_counts', arm=a, **f)
    h7 = {pol: h7_diff(b, d) for pol, b, d in [('X-VLA', XB, XD), ('pi0.5', PB, PD)]}
    for pol, (g, lo, hi, rs) in h7.items():
        pt('Three bowls ahead (phrase)', pol, 'positive lower bound', lo > 0, str((g, lo, hi)), rs)
    LR = lang_rows()

    dk = lambda a, b: dt_neg2(b).value - dt_neg2(a).value
    tco = {p: trade_diff(p, 'cfo2') for p in ('X-VLA', 'pi0.5')}
    tng = {p: trade_diff(p, 'neg2') for p in ('X-VLA', 'pi0.5')}
    ks, Fh, Ih = hit_pairs()
    hs = (sum(Ih[k]['success'] == '1' for k in ks), sum(Fh[k]['success'] == '1' for k in ks))

    fat = {a: rate(b3rows(a, 'neg2', 'fixed')) for a in (XK, PK)}

    pb(
        'intro: fine-tuned X-VLA puts a different object on the plate in more than half of such episodes (phrase)',
        f'{XB} wrong, CF-Spatial 70-79',
        rate(c70(XB), 'biased').value,
        50.0,
        BIG,
        c70(XB),
    )
    # ------------------------------------------------------------------ Sec. 3
    gap = GAP_RATES
    assert len(gap) == 5
    pt(
        'sec3: fine-tuned VLAs succeed in almost every original episode, few counterfactual, more than half wrong (phrase)',
        'every policy of fig:gap: original >= 90, counterfactual success <= 30, wrong > 50 (values checked against the episodes under fig:gap)',
        'all',
        all(g['orig_succ'] >= 90 and g['cf_succ'] <= 30 and g['cf_wrong'] > 50 for g in gap),
        '; '.join(f"{g['policy']} {g['group'][:8]} {g['orig_succ']}/{g['cf_succ']}/{g['cf_wrong']}" for g in gap),
        sum((q['sources'] for q in gap), []),
    )
    K = 'sec3: CF-Spatial alternative instructions / bowl tasks / other tasks (words)'
    X(K, 0, 'distinct tasks, CF-Spatial 70-79', lambda: V(len({r['task_id'] for r in c70(XD)}), c70(XD)))
    X(K, 1, 'bowl tasks', lambda: V(len({r['task_id'] for r in c70(XD, group='bowl')}), c70(XD)))
    X(
        K,
        2,
        'other tasks (cookie box, ramekin)',
        lambda: V(len({r['task_id'] for r in c70(XD, group='other')}), c70(XD)),
    )
    K = 'sec3: negation tasks / VLABench pick-and-place tasks (words)'
    X(
        K,
        0,
        'distinct tasks, third negation test set',
        lambda: V(ntasks(main_arm(XD, 'negation')), main_arm(XD, 'negation')),
    )
    X(K, 1, 'distinct primitives, VLABench 80-99', lambda: V(len({r['primitive'] for r in rows(VB)}), rows(VB)))
    K = 'sec3: validation states per task / official initial states per task'
    dv = rows('dev_xvla_updated', arm=XD, cell='cf_spatial')
    X(
        K,
        0,
        'distinct initial states per task, CF-Spatial validation',
        lambda: V(
            max(collections.Counter(t for t, _ in {(r['task_id'], r['initial_state']) for r in dv}).values()), dv
        ),
    )
    lp = rows('libero_pro_official', arm=PB, cell='spa_swap')
    X(
        K,
        1,
        'official initial states per task (LIBERO-PRO runs over all official states)',
        lambda: V(max(collections.Counter(t for t, _ in {(r['task'], r['initial_state']) for r in lp}).values()), lp),
    )
    # ------------------------------------------------------------------ Sec. 6.1
    pt(
        'sec5.1: both policies with Deixis follow counterfactual instructions far more often and seldom leave a wrong object (phrase)',
        'CF-Spatial 70-79: Deixis success > baseline + 30, wrong <= 10, both policies',
        'yes',
        all(
            rate(c70(d)).value > rate(c70(b)).value + 30 and rate(c70(d), 'biased').value <= 10
            for b, d in ((XB, XD), (PB, PD))
        ),
        '; '.join(
            f'{d} {rate(c70(d)).value:.1f}/{rate(c70(d), "biased").value:.1f} vs {b} {rate(c70(b)).value:.1f}'
            for b, d in ((XB, XD), (PB, PD))
        ),
        c70(XD) + c70(PD),
    )
    xo, po = [rate(main_arm(a, 'object')).value for a in (XD, PD)]
    xs_o, pb_o = rate(b2('cf_object_test_resampled')).value, rate(rows(CFO2, arm=PB)).value
    xpl = rate(pro40('pro_counts', XD, 'spa_swap')).value
    xspl = rate(pro40(B2T, XB, 'spa_swap')).value
    ppl, pbpl = (
        rate(pro40('libero_pro_official_updated', PD, 'spa_swap')).value,
        rate(pro40('libero_pro_official', PB, 'spa_swap')).value,
    )
    xg = rate(pro40('pro_counts', XD, 'spa_task_bddl')).value
    xsg = rate(pro40(B2T, XB, 'spa_task_bddl')).value
    pg, pbg = (
        rate(pro40('libero_pro_official_updated', PD, 'spa_task_bddl')).value,
        rate(pro40('libero_pro_official', PB, 'spa_task_bddl')).value,
    )
    pt(
        'sec5.1: the gain holds on CF-Object and on LIBERO-PRO when the plate moves or the goal changes; pi0.5 on the moved plate is the exception (phrase)',
        'CF-Object and goal change: gain > 10 for both; moved plate: X-VLA gain > 10, pi0.5 gain < 5 with its baseline > 50',
        'yes',
        xo - xs_o > 10
        and po - pb_o > 10
        and xg - xsg > 10
        and pg - pbg > 10
        and xpl - xspl > 10
        and ppl - pbpl < 5
        and pbpl > 50,
        f'CF-Object X-VLA {xs_o:.1f} -> {xo:.1f}, pi0.5 {pb_o:.1f} -> {po:.1f}; goal X-VLA {xsg:.1f} -> {xg:.1f}, pi0.5 {pbg:.1f} -> {pg:.1f}; '
        f'plate X-VLA {xspl:.1f} -> {xpl:.1f}, pi0.5 {pbpl:.1f} -> {ppl:.1f}',
        c70(XD),
    )
    oo = {a: P(ORIG, arm=a) for a in (XD, XB, PD, PB)}
    K = 'sec5.1: with the original instructions alone, X-VLA matches its baseline and pi0.5 loses a few points (phrase)'
    pb(
        K,
        f'{XD} - {XB}, original instructions, test states 70-79 (points; matches = within 2)',
        oo[XD].value - oo[XB].value,
        -2.0,
        2.0,
        oo[XD].rows + oo[XB].rows,
    )
    pb(
        K,
        f'{PD} - {PB}, original instructions, test states 70-79 (points; loses a few = 2 to 7 lower)',
        oo[PD].value - oo[PB].value,
        -7.0,
        -2.0,
        oo[PD].rows + oo[PB].rows,
    )
    ok1, ok2, det, most = True, True, [], {}
    for b, d in ((XB, XD), (PB, PD)):
        P_ = pairs(c70(d), c70(b))
        bowl = [(pa_, pb_) for pa_, pb_, *_ in P_ if pb_['group'] == 'bowl']
        bw = [(pa_, pb_) for pa_, pb_ in bowl if pb_['biased'] == '1']
        s_b = sum(pa_['success'] == '1' for pa_, _ in bowl) / len(bowl)
        s_w = sum(pa_['success'] == '1' for pa_, _ in bw) / len(bw)
        fails = [pa_ for pa_, *_ in P_ if pa_['success'] != '1']
        f_other = sum(r['group'] == 'other' for r in fails) / len(fails)
        f_none = sum(r['biased'] != '1' for r in fails) / len(fails)
        most[d] = collections.Counter(obj(r['task']) for r in fails).most_common(1)[0][0]
        ok1 &= s_b > 0.5 and s_w > 0.5
        ok2 &= f_other > 0.5
        det.append(
            f'{d}: bowl {100 * s_b:.0f}%, after wrong {100 * s_w:.0f}%, failures on cookie box/ramekin {100 * f_other:.0f}%, without a wrong object {100 * f_none:.0f}%, '
            f'most failures: {most[d]}'
        )
    pt(
        'sec5.1: both solve most bowl tasks (phrase)',
        'CF-Spatial 70-79 pairs: Deixis success on bowl tasks > 50%, and > 50% of the bowl pairs where the baseline placed a wrong object',
        'most',
        ok1,
        '; '.join(det),
        c70(XD),
    )
    pt(
        'sec5.1: failures fall on the cookie box and the ramekin, and the two policies fail on different objects (phrase)',
        'Deixis failures on CF-Spatial 70-79: > 50% on the cookie-box and ramekin tasks for both; the object with most failures differs',
        'yes',
        ok2 and most[XD] != most[PD],
        '; '.join(det),
        c70(XD) + c70(PD),
    )
    ob = lambda rs, o: rate([r for r in rs if obj(r['task']) == o]).value
    pt(
        'appendix: high ramekin and low cookie box success for X-VLA (phrase)',
        'CF-Spatial 70-79 success: X-VLA cookie box < 10, ramekin > 50; pi0.5 cookie box > 50, ramekin 28-40',
        'yes',
        ob(c70(XD), 'cookie box') < 10
        and ob(c70(XD), 'ramekin') > 50
        and ob(c70(PD), 'cookie box') > 50
        and 28 <= ob(c70(PD), 'ramekin') <= 40,
        f"X-VLA {ob(c70(XD), 'cookie box'):.1f} / {ob(c70(XD), 'ramekin'):.1f}; pi0.5 {ob(c70(PD), 'cookie box'):.1f} / {ob(c70(PD), 'ramekin'):.1f}",
        c70(XD) + c70(PD),
    )

    # The first frame and pointer are shared. Only X-VLA logs the first hit.
    def hit_key(row):
        return row['ptr'], row['seed'], row['task_id'], row['initial_state']

    shared = c70(XD)
    first_hit = {hit_key(row): row['first_ref_hit'] for row in shared}
    assert len(first_hit) == len(shared) and set(first_hit.values()) <= {'0', '1'}
    for arm in (XD, PD):
        episodes = c70(arm)
        assert len(episodes) == len(first_hit) and {hit_key(r) for r in episodes} == first_hit.keys()
        failed = [r for r in episodes if r['success'] == '0']
        joint = sum(first_hit[hit_key(r)] == '1' and r['biased'] == '0' for r in failed)
        pt(
            'sec5.1: correct first point and no wrong placement in most failures',
            arm + ' CF-Spatial failures',
            'more than half',
            2 * joint > len(failed),
            f'{joint}/{len(failed)}',
            failed + (shared if arm == PD else []),
            'First-frame hits from X-VLA using the shared pointer and initial states.',
        )
    K = "sec5.1: TF-CAG lowers the baselines' wrong placements while their success stays within four points (phrase)"
    cg = {XB: (b2('cf_spatial_test_70_79', variant=iscag), c70(XB)), PB: (rows(C70, arm=PB, variant=iscag), c70(PB))}
    for a, (wc, wo) in cg.items():
        pb(
            K,
            f'{a}: TF-CAG - without, CF-Spatial 70-79 wrong (points; lowers = < -5)',
            rate(wc, 'biased').value - rate(wo, 'biased').value,
            -BIG,
            -5.0,
            wc + wo,
        )
        pb(
            K,
            f'{a}: TF-CAG - without, CF-Spatial 70-79 success (points; within four = |change| < 4)',
            rate(wc).value - rate(wo).value,
            -4.0 + 1e-9,
            4.0 - 1e-9,
            wc + wo,
        )
    rws = {
        XB: (neg3.rows('Xvla_rewrite', 'x'), main_arm(XB, 'negation'), XD),
        PB: (neg3.rows('Pi05_rewrite', 'pi'), main_arm(PB, 'negation'), PD),
    }
    ok, det2 = True, []
    for a, (rw_, n_, d) in rws.items():
        g_rw = rate(rw_).value - rate(n_).value
        g_cag = rate(cg[a][0]).value - rate(cg[a][1]).value
        other = rate(
            [
                r
                for r in rows({arm: t for _, _, t, arm in E1COLS}[a], arm=a, variant='aff_Rp')
                if r['variant'] == 'aff_Rp'
            ]
        )
        ok &= g_rw > g_cag and abs(other.value - 100 / 3) < 3
        det2.append(f'{a}: rewrite {g_rw:+.1f} vs TF-CAG {g_cag:+.1f}; affirmative, other bowl {other.value:.1f}')
    texts = json.loads((ROOT / 'experiments/negation_third/rewrite/affirmative.json').read_text(encoding='utf-8'))[
        'rewrites'
    ].values()
    cabinet = [r['rewrite'] for r in texts if 'not in the top layer of the wooden cabinet' in r['instruction_original']]
    wrong = sum(bool(re.search(r'(middle|lower) drawer', s)) for s in cabinet)
    ok &= wrong > 0
    pt(
        'app: rewrites of the cabinet instruction (phrase)',
        'rewrites naming the middle or lower drawer',
        'all',
        wrong == len(cabinet) == 12,
        f'{wrong}/{len(cabinet)}',
        [dict(_t='affirmative.json')],
    )
    pt(
        'sec5.1: rewriting helps more, some rewrites name a wrong place, and affirmative instructions for the other bowl also fail the baselines (phrase)',
        'both baselines: rewrite gain on the third negation set > TF-CAG gain on CF-Spatial 70-79; affirmative success for the other bowl within 3 points of a third',
        'yes',
        ok,
        '; '.join(det2),
        rws[XB][0] + rws[PB][0],
    )
    # VLABench, Section 5.1
    pt(
        'sec5.1: more correct first grasps on VLABench',
        'correct first grasps vs fine-tuned',
        'positive gains for both policies',
        gx > 0 and gp > 0,
        f'{gx:+.1f} / {gp:+.1f}',
        cgx[3] + cgp[3],
    )
    pt(
        'sec5.1: pi0.5 completes more tasks (phrase)',
        'task success',
        'positive interval',
        tp[1] > 0,
        str(tp[:3]),
        tp[3],
    )

    sac = lambda a: (
        sum(r['success'] == '1' for r in vb(a) if r['correct_first_grasp'] == '1'),
        sum(r['correct_first_grasp'] == '1' for r in vb(a)),
    )
    pt(
        'VLABench counterfactual completion',
        'X-VLA success difference, state interval',
        'no significant increase',
        tx[1] <= 0 <= tx[2],
        str(tx[:3]),
        tx[3],
        'The point estimate is slightly positive. The paired interval includes zero.',
    )
    ng = {
        a: 100.0 * sum(r['first_stable_grasp'] == '' for r in vb(a)) / len(vb(a))
        for a in ('xvla_finetuned_vlabench', 'xvla_deixis_vlabench', 'pi05_finetuned_vlabench', 'pi05_deixis_vlabench')
    }
    paired, observations = vlb_pairs('pi0.5', 'correct_first_grasp')
    gains = {fam: sum(x - y for k, (x, y) in paired.items() if k[0] == fam) for fam in CFF}
    pt(
        'VLABench negated grasp gain',
        'pi0.5 correct first grasps, Deixis minus baseline',
        'positive total, no net gain outside negation',
        0 < sum(gains.values()) <= gains['CF-NEG'],
        ', '.join(f'{f} {v:+d}/300' for f, v in gains.items()),
        observations,
    )
    first = vff('xvla_deixis_vlabench')
    printed = next(
        row['nums'][9][0] for row in PV['tables']['tab:main']['rows'] if row['row'] == 'pi0.5 | Pointer on target'
    )
    hits = sum(x['hit_target'] == '1' for x in first)
    pt(
        'VLABench first point',
        'first pick inside target mask',
        printed + '% (Table 1)',
        len(first) == 900 and abs(100 * hits / len(first) - float(printed)) <= tol(printed),
        f'{hits}/{len(first)}',
        first,
        'First-frame mask records for xvla_deixis_vlabench.',
    )
    key = 'VLABench no stable grasp'
    for i, (base, arm) in enumerate(VLB_ARMS.values()):
        X(key, i, arm, lambda arm=arm: V(ng[arm], vb(arm)))
        pt(
            key,
            arm + ' vs ' + base,
            'more without a stable grasp',
            ng[arm] > ng[base],
            f'{ng[arm]:.1f}% vs {ng[base]:.1f}%',
            vb(arm) + vb(base),
        )
    pt(
        'app:vlb: both policies with Deixis more often end without any stable grasp (phrase)',
        'counterfactual episodes without a stable grasp',
        'more often',
        ng['xvla_deixis_vlabench'] > ng['xvla_finetuned_vlabench']
        and ng['pi05_deixis_vlabench'] > ng['pi05_finetuned_vlabench'],
        ', '.join(f'{a} {v:.1f}' for a, v in ng.items()),
        vb('xvla_deixis_vlabench') + vb('pi05_deixis_vlabench'),
    )
    ox, op_ = vlb_ci('X-VLA', ('ID',), VF['succ']), vlb_ci('pi0.5', ('ID',), VF['succ'])
    pt(
        'sec5.1: X-VLA succeeds less often on original instructions (phrase)',
        'original instructions, X-VLA',
        'less often',
        ox[2] < 0,
        f'{ox[0]:+.1f} [{ox[1]:.1f}, {ox[2]:.1f}] / {op_[0]:+.1f} [{op_[1]:.1f}, {op_[2]:.1f}]',
        ox[3] + op_[3],
    )
    # ------------------------------------------------------------------ Sec. 6.2
    NV = pa_rows('negation_validation_original_pointer.csv', bucket='neg_pick', has_other_bowl='1')
    pt(
        'sec5.2: the base pointer marks the excluded bowl and both policies follow the mark (phrase)',
        'base pointer on the excluded bowl in >= 90% of negated validation picks; both policies with the base pointer succeed in <= 15% of the first negation test set',
        'yes',
        prate(NV, 'flip').value >= 90 and all(rate(N1(a, pointer='base_pointer')).value <= 15 for a in (XD, PD)),
        f"flip {prate(NV, 'flip').value:.1f}%; success with the base pointer {rate(N1(XD, pointer='base_pointer')).value:.1f} / {rate(N1(PD, pointer='base_pointer')).value:.1f}",
        NV,
    )
    K = 'sec5.2: same-bowl pairs, none and about one in twelve (phrase)'
    E = lambda a, t='paired_negation_updated': rows(t, arm=a)
    pb(K, 'pi0.5 same-bowl fraction', e1_stats(E(PD))['same'] / e1_stats(E(PD))['n_pairs'], 0.07, 0.095, E(PD))

    truth(
        'text "sec5.2: ... X-VLA with Deixis does so in none" (same-bowl pairs, xvla_deixis)',
        '0',
        e1_stats(E(XD))['same'] == 0,
        e1_stats(E(XD))['same'],
        E(XD),
    )
    for a, rs_ in ((PB, E(PB, 'paired_negation')), (XB, b2('paired_negation'))):
        s_ = e1_stats(rs_)
        pb(
            'sec5.2: the baselines put the same bowl on the plate in most pairs (phrase)',
            f'{a} same-bowl pairs (%)',
            100.0 * s_['same'] / s_['n_pairs'],
            50.0,
            BIG,
            rs_,
        )
    three_bowls_sec62()

    cfq = lambda p, l: [r for r in LR[p] if r['kind'] == 'cf' and r['lang'] == l and r['role'] == 'pick']
    X(
        'app:lang: distinct CF-Spatial instructions per language (word)',
        0,
        'distinct evaluation instructions per language, CF-Spatial validation first frames (equal for en, es, zh, de)',
        lambda: V(
            len({r['text'] for r in cfq('before', 'zh')})
            if len({len({r['text'] for r in cfq(p, l)}) for p in ('before', 'after') for l in ('en', 'es', 'zh', 'de')})
            == 1
            else None
        ),
    )
    # ------------------------------------------------------------------ Sec. 6.3, the instruction next to the points
    lx, lp_ = 1 - dt_neg2(XK).value / dt_neg2(XD).value, 1 - dt_neg2(PK).value / dt_neg2(PD).value
    K = 'sec5.3: second negation set, X-VLA loses about two fifths of its success and pi0.5 nearly two thirds (phrase)'
    pb(
        K,
        f'{XK} vs {XD}, second negation set: share of the success lost (about two fifths = 0.35-0.45)',
        lx,
        0.35,
        0.45,
        dt_neg2_rows(XK) + dt_neg2_rows(XD),
    )
    pb(
        K,
        f'{PK} vs {PD}, second negation set: share lost (nearly two thirds = 0.58-0.667)',
        lp_,
        0.58,
        2 / 3,
        dt_neg2_rows(PK) + dt_neg2_rows(PD),
    )
    ex = {a: rate(rows('paired_negation_updated', arm=a, variant='neg_R'), 'biased').value for a in (XD, XK, PD, PK)}
    pt(
        'sec5.3: on the paired set both put the excluded bowl on the plate more often (phrase)',
        'paired set, "not R", excluded bowl on the plate: + instruction > fixed prompt, both',
        'more often',
        ex[XK] > ex[XD] and ex[PK] > ex[PD],
        ', '.join(f'{a} {v:.1f}' for a, v in ex.items()),
        rows('paired_negation_updated', arm=XK) + rows('paired_negation_updated', arm=PK),
    )
    K = 'B3 neutral prompt'
    for f, i in ((XD, XK), (PD, PK)):
        rr = b3rows(i, 'neg2', 'neutral')
        pb(K, i + ' neutral, relative loss', 1 - rate(rr).value / dt_neg2(f).value, 0.45, 1, rr + dt_neg2_rows(f))
    pt(
        K + ' (phrase)',
        'far below the policies trained with the fixed prompt (> 30 points)',
        'far below',
        all(dt_neg2(f).value - fat[i].value > 30 for f, i in ((XD, XK), (PD, PK))),
        '; '.join(f'{fat[i].value:.1f} vs {dt_neg2(f).value:.1f}' for f, i in ((XD, XK), (PD, PK))),
        fat[XK].rows + fat[PK].rows,
    )
    co = {a: rate(dt_arm(a, 'cfo2')).value for a in (XD, XK, PD, PK)}
    pb(
        'sec5.3: on CF-Object the words nearly double the success of X-VLA (phrase)',
        f'new CF-Object states, {XK} / {XD} (nearly double = 1.7-2.0)',
        co[XK] / co[XD],
        1.7,
        2.0,
        dt_arm(XK, 'cfo2'),
    )
    K = 'sec5.3: success ratio among paired hits (phrase)'
    pb(K, 'success ratio', hs[0] / hs[1], 1.8, 2.2, list(Fh.values()) + list(Ih.values()))

    # ------------------------------------------------------------------ Sec. 6.4, limitations
    dev = {
        'X': rate(rows('dev_xvla_updated', arm=XD, cell='cf_spatial')),
        'P': rate(rows('dev_pi05_updated', arm=PD, cell='cf_spatial', variant='wrist gated; crop')),
    }
    gt_ = {
        'X': rate(rows('dev_pointer_swap_updated', arm=XD, pointer='gt')),
        'P': rate(rows('dev_pointer_swap_updated', arm=PD, pointer='gt')),
    }
    gt_key = 'sec5.4: ground-truth points change success by little more than a point at most (phrase)'
    X(
        gt_key,
        0,
        'maximum absolute change',
        lambda: V(
            max(abs(gt_[k].value - dev[k].value) for k in 'XP'), sum([gt_[k].rows + dev[k].rows for k in 'XP'], [])
        ),
    )
    for k in 'XP':
        pb(
            'sec5.4: ground-truth points change success by little more than a point at most (phrase)',
            f'{"X-VLA" if k == "X" else "pi0.5"}: |ground-truth points - pointer|, '
            'CF-Spatial validation (at printed precision)',
            abs(gt_[k].value - dev[k].value),
            0,
            float(exp_text(gt_key, 0)) + 0.05,
            gt_[k].rows,
        )
    for nm, a, full, base in (
        (
            'X-VLA',
            XD,
            lambda: rows('dev_xvla_updated', arm=XD, cell='cf_spatial'),
            lambda: rows('dev_xvla_updated', arm=XB, cell='cf_spatial'),
        ),
        (
            'pi0.5',
            PD,
            lambda: rows('dev_pi05_updated', arm=PD, cell='cf_spatial', variant='wrist gated; crop'),
            lambda: rows('dev_pi05', arm=PB, cell='cf_spatial'),
        ),
    ):
        z = rows('dev_pointer_swap_updated', arm=a, pointer='zero_shot_qwen3vl8b')
        lost = rate(full()).value - rate(z).value
        gain = rate(full()).value - rate(base()).value
        lb = sum(r['success'] == '1' for r in full() if r['group'] == 'bowl') - sum(
            r['success'] == '1' for r in z if r['group'] == 'bowl'
        )
        lt = sum(r['success'] == '1' for r in full()) - sum(r['success'] == '1' for r in z)
        pt(
            'sec5.4: a zero-shot pointer loses much of the gain, mostly on bowl tasks (phrase)',
            f'{nm}: zero-shot loses >= 30% of the gain over the baseline; > 50% of the lost '
            'successes on bowl tasks (same episodes)',
            'yes',
            lost / gain >= 0.3 and lb / lt > 0.5,
            f'{100 * lost / gain:.0f}% of the gain; {100 * lb / lt:.0f}% on bowl tasks',
            z,
        )
    SC = 'scripted_controller_cf_spatial'
    sc = {u: rate(rows(SC, seeds=None, unit=u)).value for u in ('GEOMETRY_BASEPTR', 'GEOMETRY_GT')}
    pt(
        'sec5.4: the controller of the scripted demonstrations, driven by the two points, does worse than either policy (phrase)',
        'scripted controller (pointer, true points) < both policies, CF-Spatial validation',
        'worse',
        max(sc.values()) < min(dev['X'].value, dev['P'].value),
        f'script {sc}; policies {dev["X"].value:.1f} / {dev["P"].value:.1f}',
        rows(SC, seeds=None),
    )
    pb(
        'sec5.4: actions in the usual robot frame halve the success of X-VLA (phrase)',
        'xvla_absolute_actions / xvla_deixis, CF-Spatial validation',
        P('dev_xvla_updated', arm='xvla_absolute_actions', cell='cf_spatial').value / dev['X'].value,
        0.4,
        0.6,
        rows('dev_xvla_updated', arm='xvla_absolute_actions', cell='cf_spatial'),
    )

    pb(
        'sec5.4: the close-up nearly doubles the CF-Object success of pi0.5 (phrase)',
        'CF-Object validation, crop / without crop',
        rate(rows('dev_pi05_updated', arm=PD, cell='cf_object', variant='wrist gated; crop')).value
        / P('dev_cf_object', arm='pi05_mask_gated', cell='cf_object').value,
        1.7,
        2.0,
        rows('dev_cf_object', arm='pi05_mask_gated', cell='cf_object'),
    )
    robustness_text()
    inference_cost_text()
    FW2 = [r for r in dt_arm(XD, 'cfo2') if r['biased'] == '1']
    pt(
        'limitations: X-VLA conditional and overall task success (phrase)',
        'X-VLA success after correct grasp lower and task interval contains zero',
        'yes',
        sac('xvla_deixis_vlabench')[0] / sac('xvla_deixis_vlabench')[1]
        < sac('xvla_finetuned_vlabench')[0] / sac('xvla_finetuned_vlabench')[1]
        and tx[1] <= 0 <= tx[2],
        '; '.join(f'{d} {sac(d)[0]}/{sac(d)[1]} vs {b} {sac(b)[0]}/{sac(b)[1]}' for b, d in VLB_ARMS.values()),
        vb('xvla_deixis_vlabench') + vb('pi05_deixis_vlabench'),
    )
    # ------------------------------------------------------------------ App. A, B, C

    X(
        'app:sets: accepted states per task in each CF-Spatial test set (word)',
        0,
        'distinct initial states per task, CF-Spatial 60-69 and 70-79 (all equal)',
        lambda: V(
            (lambda s: s.pop() if len(s) == 1 else None)(
                {
                    n
                    for t in (C60, C70)
                    for n in collections.Counter(
                        x for x, _ in {(r['task_id'], r['initial_state']) for r in rows(t, arm=XD)}
                    ).values()
                }
            )
        ),
    )
    X(
        'app:sets: new CF-Object states per task (word)',
        0,
        'states per task, new CF-Object states',
        lambda: V(
            max(collections.Counter(r['task_id'] for r in rows(CFO2, seeds=(0,), arm=PD)).values()), rows(CFO2, arm=PD)
        ),
    )
    K = 'app:sets: negation states that passed the acceptance test; states of the second set'
    X(
        K,
        0,
        'episodes per seed, first negation test set',
        lambda: V(len(rows('neg_counts', seeds=(0,), arm=XD, pointer='negation_pointer'))),
    )
    X(K, 1, 'episodes per seed, second negation test set', lambda: V(len(rows(NEG2, seeds=(0,), arm=XD))))
    X(
        'app:sets: paired negation states',
        0,
        'states (task, initial state) of the paired set',
        lambda: V(e1_stats(E(XD))['n_states'] // 3, E(XD)),
    )

    app_pro_leak()
    K = 'app:protocol: VLABench task success, Deixis - baseline, X-VLA / pi0.5 (points, 95% state-bootstrap interval)'
    for i, t_ in enumerate((tx, tp)):
        X(
            K,
            3 * i,
            'task success, Deixis - baseline, paired (family, primitive, k, seed)',
            lambda t_=t_: V(t_[0], t_[3]),
        )
        X(K, 3 * i + 1, 'states 95% low (random.Random(0))', lambda t_=t_: V(t_[1], t_[3]))
        X(K, 3 * i + 2, 'states 95% high', lambda t_=t_: V(t_[2], t_[3]))
    vlb_completion_interval()
    ci = [
        r
        for r in RES
        if r['key'].startswith('tab:ci row "Deixis - fine-tuned baseline')
        and r['value'] is not None
        and r['paper'] is not None
    ]
    exc = lambda k: 'pi0.5' in k and 'PRO-spatial' in k
    bad = [r['key'] for r in ci if not exc(r['key']) and ('seed' in r['key'] or 'low' in r['key']) and r['value'] <= 0]
    pt(
        'app:protocol: every gain of a policy with Deixis over its baseline in tab:main holds for each seed and under bootstrap, with the listed exceptions (phrase)',
        'tab:ci Deixis - baseline rows except the pi0.5 plate and goal rows: every seed difference and every lower interval end above 0',
        'all',
        not bad and len(ci) > 0,
        f'{len(ci)} cells; not above 0: {bad[:3]}',
        [],
    )
    lo_ = {r['key']: r['value'] for r in ci if exc(r['key']) and ('low' in r['key'] or 'high' in r['key'])}
    g = lambda row, kind, end: [v for k, v in lo_.items() if row in k and kind in k and end in k][0]
    pt(
        'app:protocol: pi0.5 moved plate, both intervals include zero; changed goal, the task interval does (phrase)',
        'tab:ci pi0.5 plate: state and task intervals include 0; pi0.5 goal: task interval includes 0, state interval above 0',
        'yes',
        g('plate', 'states', 'low') <= 0 <= g('plate', 'states', 'high')
        and g('plate', 'tasks', 'low') <= 0 <= g('plate', 'tasks', 'high')
        and g('goal', 'tasks', 'low') <= 0 <= g('goal', 'tasks', 'high')
        and g('goal', 'states', 'low') > 0,
        f"plate [{g('plate', 'states', 'low'):.1f}, {g('plate', 'states', 'high'):.1f}] / [{g('plate', 'tasks', 'low'):.1f}, {g('plate', 'tasks', 'high'):.1f}]; goal "
        f"[{g('goal', 'states', 'low'):.1f}, {g('goal', 'states', 'high'):.1f}] / [{g('goal', 'tasks', 'low'):.1f}, {g('goal', 'tasks', 'high'):.1f}]",
        [],
    )
    for k_, lab in (
        (
            'app:protocol: bold in tab:main where the 95% state-bootstrap interval of the difference excludes zero (rule)',
            'tab:main',
        ),
        (
            'tab:dropout caption: bold where the 95% state-bootstrap interval of the difference to each other variant with per-episode records excludes zero (rule)',
            'tab:dropout',
        ),
    ):
        pt(
            k_,
            f'every bold check of {lab} (listed under "{lab} bold rule")',
            'all cells',
            bool(BOLD[lab]) and all(ok for _, ok in BOLD[lab]),
            f"{sum(ok for _, ok in BOLD[lab])} of {len(BOLD[lab])}; not: {[c for c, ok in BOLD[lab] if not ok][:3]}",
            [],
        )
    # ------------------------------------------------------------------ App. D

    cgv = {r['variant'] for r in b2('cf_spatial_test_70_79', variant=iscag)} | {
        r['variant'] for r in rows(C70, arm=PB, variant=iscag)
    }
    X(
        'app:fixes: TF-CAG guidance scale',
        0,
        f'guidance scale in the run variant name ({", ".join(sorted(cgv))})',
        lambda: (lambda w: V(w.pop() if len(w) == 1 else None))(
            {float(re.search(r'cag_w([\d.]+)', v).group(1)) for v in cgv}
        ),
    )

    pk = lambda ptr, **f: pa_rows('negation_pointer_probe.csv', pointer=ptr, role='pick', **f)
    X(
        'app:e1 text: the pointer of Deixis marks the denoted bowl for all N instructions',
        0,
        'negation pointer (negation_pointer), pick on the referent',
        lambda: V(sum(r['correct'] == '1' for r in pk('negation_pointer')), pk('negation_pointer')),
    )
    truth(
        'text "app:e1: the pointer of Deixis marks the denoted bowl for all instructions" (negation_pointer, every pick on the referent)',
        'all',
        all(r['correct'] == '1' for r in pk('negation_pointer')),
        f"{sum(r['correct'] == '1' for r in pk('negation_pointer'))} of {len(pk('negation_pointer'))}",
        pk('negation_pointer'),
    )
    ng_ = pk('base_pointer', where=lambda r: r['qtype'].startswith('neg'))
    K = 'app:e1 text: the base pointer marks the bowl that satisfies the relation for N of the M negated instructions'
    X(
        K,
        0,
        'base pointer (base_pointer), negated instructions, pick on the bowl that satisfies the relation (on_other_bowl)',
        lambda: V(sum(r['on_other_bowl'] == '1' for r in ng_), ng_),
    )
    X(K, 1, 'negated instructions', lambda: V(len(ng_), ng_))
    e1v = lambda a, q: rate(rows('paired_negation_updated', arm=a, variant=q)).value
    ok = all(
        abs(e1v(k, 'aff_R') - e1v(f, 'aff_R')) <= 3
        and (e1v(f, 'neg_R') + e1v(f, 'neg_Rp')) / 2 - (e1v(k, 'neg_R') + e1v(k, 'neg_Rp')) / 2 > 20
        for f, k in ((XD, XK), (PD, PK))
    )
    pt(
        'app:e1 text: policies that also read the instruction keep the affirmative R and lose much of the negated ones (phrase)',
        'with the instruction: R within 3 of the fixed prompt; the negated types lose > 20 points on average',
        'yes',
        ok,
        '; '.join(
            f'{k}: R {e1v(k, "aff_R"):.1f} vs {e1v(f, "aff_R"):.1f}, not R {e1v(k, "neg_R"):.1f} vs {e1v(f, "neg_R"):.1f}, not R\' {e1v(k, "neg_Rp"):.1f} vs {e1v(f, "neg_Rp"):.1f}'
            for f, k in ((XD, XK), (PD, PK))
        ),
        rows('paired_negation_updated', arm=XK),
    )
    pl = lambda a: (
        lambda rs: (
            100.0 * sum(r['biased'] == '1' for r in rs) / sum(r['biased'] == '1' or r['success'] == '1' for r in rs)
        )
    )(rows('paired_negation_updated', arm=a, variant='neg_R'))
    pt(
        'app:e1 text: under not R pi0.5 with the instruction puts the excluded bowl on the plate in more than a third, X-VLA rarely (phrase)',
        'under "not R", excluded bowl among episodes with a bowl on the plate: pi0.5 + instruction > 33.3%, X-VLA + instruction < 10%',
        'yes',
        pl(PK) > 100 / 3 and pl(XK) < 10,
        f'pi0.5 {pl(PK):.1f}%, X-VLA {pl(XK):.1f}%',
        rows('paired_negation_updated', arm=PK, variant='neg_R'),
    )
    K = 'app:dropout: paired CF-Object episodes with both first pick points on the item / all paired; touches with the fixed prompt / with the instruction'
    X(K, 0, 'paired episodes with both first pick points on the item', lambda: V(len(ks), [Fh[k] for k in ks]))
    X(K, 1, 'paired episodes', lambda: V(len(Fh), list(Fh.values())))
    X(
        K,
        2,
        f'{XD}: gripper touches the instructed item (faithful_touch) in these episodes',
        lambda: V(sum(Fh[k]['faithful_touch'] == '1' for k in ks), [Fh[k] for k in ks]),
    )
    X(K, 3, f'{XK}: the same', lambda: V(sum(Ih[k]['faithful_touch'] == '1' for k in ks), [Ih[k] for k in ks]))
    CF_ = 'points_vs_words_conflict'
    cv = lambda a, c, f: P(CF_, f, arm=a, condition=c).value
    nv = lambda a, c: neither(a, c).value

    pt(
        'sec5.3: neither bowl in more than a third of conflict episodes',
        'with the instruction: neither bowl on the plate above one third in all four cells (swap and mirror, both policies)',
        'yes',
        all(nv(a, c) > 100 / 3 for a in (XK, PK) for c in ('swap', 'mirror')),
        '; '.join(f'{a}: swap {nv(a, "swap"):.1f}, mirror {nv(a, "mirror"):.1f}' for a in (XK, PK)),
        rows(CF_),
    )

    # wrist image
    pb(
        'app:wrist: with the full wrist image, pi0.5 with Deixis places a wrong object in a third of the CF-Spatial validation episodes (phrase)',
        'pi05_mask (full wrist image), wrong, CF-Spatial validation, seeds 0-2 (a third = 28-40)',
        P('dev_pi05', 'biased', arm='pi05_mask', variant='', cell='cf_spatial').value,
        28.0,
        40.0,
        rows('dev_pi05', arm='pi05_mask', variant='', cell='cf_spatial'),
    )
    W = lambda p: rows('dev_wrist_erase', seeds=None, variant=lambda v: v.startswith(p))
    indices = {int(x['initial_state']) for x in W('W0')}
    for j, value in enumerate((min(indices), max(indices), int(next(iter({x['seed'] for x in W('W0')}))))):
        X('Wrist subset', j, 'wrist rerendering', lambda: V(value, W('W0')))
    w0 = {(r['seed'], r['episode_id']): r for r in W('W0')}
    w1 = {(r['seed'], r['episode_id']): r for r in W('W1')}
    wr_ = [k for k, r in w0.items() if r['biased'] == '1' and k in w1]
    w2 = {(r['seed'], r['episode_id']): r for r in W('W2')}
    assert w2.keys() == w0.keys() == w1.keys()
    for j, x in enumerate([sum(int(w1[k]['success']) for k in wr_), len(wr_), sum(int(w2[k]['success']) for k in wr_)]):
        X('Wrist erase', j, 'wrong with both objects present', lambda: V(x, W('W0') + W('W1') + W('W2')))

    K = 'app:wrist: gated wrist image, wrong placements full -> gated (seed 0)'
    X(
        K,
        0,
        'pi05_mask full wrist image, wrong, seed 0',
        lambda: P('dev_pi05', 'biased', seeds=(0,), arm='pi05_mask', variant='', cell='cf_spatial'),
    )
    X(
        K,
        1,
        'pi05_mask_gated, wrong, seed 0',
        lambda: P('dev_pi05_gated_wrist', 'biased', seeds=(0,), arm='pi05_mask_gated', cell='cf_spatial'),
    )
    pb(
        'app:wrist: the close-up raises success further (phrase)',
        f'{PD} - pi05_mask_gated, CF-Spatial validation (points)',
        dev['P'].value - P('dev_pi05_gated_wrist', arm='pi05_mask_gated', cell='cf_spatial').value,
        1e-9,
        BIG,
        dev['P'].rows,
    )
    wd, l0 = (
        P('dev_pi05_gated_wrist', seeds=(0,), arm='pi05_grey_wrist', cell='cf_spatial'),
        P('dev_pi05', seeds=(0,), arm=PB, cell='cf_spatial'),
    )
    pb(
        'app:wrist: without the wrist image the baseline loses nearly half of its counterfactual successes (phrase)',
        'seed 0: 1 - pi05_grey_wrist / pi05_finetuned, CF-Spatial validation',
        1 - wd.value / l0.value,
        0.35,
        0.5,
        wd.rows + l0.rows,
        note=f'{l0.value:.1f} -> {wd.value:.1f}',
    )
    # CF-Object
    cfo = rows('dev_xvla_updated', arm=XD, cell='cf_object')
    X(
        'app:cfo: X-VLA with Deixis touches the instructed CF-Object (validation, %); more than half of the touches end outside the basket',
        0,
        f'{XD} touched, CF-Object validation',
        lambda: rate(cfo, 'faithful_touch'),
    )
    tch = [r for r in cfo if r['faithful_touch'] == '1']
    truth(
        'text "app:cfo: more than half of these touches end with the object outside the basket" (touched, not a success)',
        '> 50%',
        sum(r['success'] != '1' for r in tch) / len(tch) > 0.5,
        f"{sum(r['success'] != '1' for r in tch)} of {len(tch)}",
        cfo,
    )
    objs = collections.defaultdict(list)
    for r in cfo:
        objs[re.sub(r'^pick up the (.*?) and place it.*$', r'\1', r['instruction'])].append(r)
    per = {o: rate(v).value for o, v in objs.items()}
    K = 'app:cfo: success of the alphabet soup (validation, Deixis) / under this value for the butter, orange juice and salad dressing'
    X(K, 0, f'{XD}, CF-Object validation, alphabet soup', lambda: rate(objs['alphabet soup']))
    thr = float(exp_text(K, 1))
    low = sorted(o for o, v in per.items() if v < thr)
    truth(
        f'text "{K}" (ten objects; alphabet soup highest; under {thr:g}%: butter, orange juice, salad dressing)',
        'butter, orange juice, salad dressing',
        len(per) == 10
        and max(per, key=per.get) == 'alphabet soup'
        and low == ['butter', 'orange juice', 'salad dressing'],
        ', '.join(low),
        cfo,
        note=', '.join(f'{o} {v:.1f}' for o, v in sorted(per.items())),
    )
    K = 'app:cfo: test states, wrong placements of X-VLA with the first pick point off the instructed object / all wrong placements'
    X(
        K,
        0,
        'xvla_deixis wrong placements with first_ref_hit = 0, new CF-Object test states',
        lambda: V(sum(r['first_ref_hit'] == '0' for r in FW2), FW2),
    )
    X(K, 1, 'xvla_deixis wrong placements', lambda: V(len(FW2), FW2))
    fr = 'dev_cf_object_resampled'
    K = 'app:cfo: another set of new CF-Object states, states / ground-truth points success (%) / wrong placements / episodes'
    X(
        K,
        0,
        'distinct states (dev_cf_object_resampled, ground-truth points, seed 0)',
        lambda: V(len({r['episode_id'] for r in rows(fr, seeds=(0,), arm=XD, pointer='gt')})),
    )
    X(K, 1, 'xvla_deixis gt success', lambda: P(fr, arm=XD, pointer='gt'))
    X(K, 2, 'xvla_deixis gt wrong (count)', lambda: count(rows(fr, arm=XD, pointer='gt'), 'biased'))
    X(K, 3, 'episodes', lambda: V(len(rows(fr, arm=XD, pointer='gt'))))
    # unfamiliar objects: the CF-Spatial test states 70-79 (the 70-79 set gives 97.3)
    u = rows(C70, arm=XD, group='other', variant=notcag)
    X(
        'app: unfamiliar objects, X-VLA touches the instructed object (CF-Spatial test states, cookie box / ramekin tasks, %)',
        0,
        f'{XD} touched, cookie-box and ramekin tasks, CF-Spatial test states 70-79 (states 70-79: {rate(rows(C70, arm=XD, group="other"), "faithful_touch").value:.1f})',
        lambda: rate(u, 'faithful_touch'),
    )
    pb(
        'app: unfamiliar objects, yet most end with no object on the plate (phrase)',
        'share with no object on the plate (neither success nor wrong), states 70-79',
        100.0 * sum(r['success'] == '0' and r['biased'] == '0' for r in u) / len(u),
        50.0,
        BIG,
        u,
    )
    pt(
        'app: unfamiliar objects, X-VLA with Deixis completes most ramekin tasks and almost no cookie-box task (phrase)',
        'states 70-79: ramekin > 50, cookie box < 10',
        'yes',
        ob(u, 'ramekin') > 50 and ob(u, 'cookie box') < 10,
        f"ramekin {ob(u, 'ramekin'):.1f}, cookie box {ob(u, 'cookie box'):.1f}",
        u,
    )
    sr = rows(SC, seeds=None, unit='GEOMETRY_BASEPTR')
    pt(
        'app: unfamiliar objects, the scripted controller completes nearly every ramekin task and no cookie-box task (phrase)',
        'scripted controller (pointer): ramekin >= 90, cookie box = 0',
        'yes',
        ob(sr, 'ramekin') >= 90 and ob(sr, 'cookie box') == 0,
        f"ramekin {ob(sr, 'ramekin'):.1f}, cookie box {ob(sr, 'cookie box'):.1f}",
        sr,
    )
    lpo = rows('libero_pro_official', arm=PB, cell='spa_swap')
    X(
        'app:pointing: LIBERO-PRO initial states of tab:pointing',
        0,
        'distinct initial states, libero_pro_official (pi05_finetuned, moved plate)',
        lambda: V(len({r['initial_state'] for r in lpo}), lpo),
    )
    # VLABench
    K = 'app:vlb: test episodes ending on a physics error / all test episodes'
    allv = rows(VB, where=lambda r: r['arm'] != 'pi05_fixed_crop') + rows(VB, arm='pi05_deixis_vlabench')
    X(
        K,
        0,
        'physics_error == 1, all four arms, all families',
        lambda: V(sum(r['physics_error'] == '1' for r in allv), allv),
    )
    X(K, 1, 'episodes, all four arms, all families, seeds 0-2', lambda: V(len(allv), allv))
    G = 'vlabench_pointer_check.csv'
    five = sorted({r['primitive'] for r in rows(VB)})
    G3 = 'vlabench_pointer_check_test_pointer.csv'
    G2 = G
    G = G3
    g5 = lambda role, g=G: prate(pa_rows(g, set='id', role=role, where=lambda r: r['primitive'] in five), 'hit')
    K = 'app:vlb: pointer check on held-out frames of the five evaluated tasks, pick / place points within 3 pixels of the target mask (%)'
    n3 = lambda role: (
        f'check of vlabench_relational_s0 (ptr_cache_v3), the pointer of the VLABench test runs (column pointer = vlabench_relational); the check of vlabench_initial_s0 '
        f'on the same frames ({G2}) gives {g5(role, G2).value:.1f}'
    )
    X(
        K,
        0,
        'pick, the five evaluated primitives (column hit: within 3 pixels of the target mask)',
        lambda: V(g5('pick').value, g5('pick').rows, note=n3('pick')),
    )
    X(K, 1, 'place, the five evaluated primitives', lambda: V(g5('place').value, g5('place').rows, note=n3('place')))
    hit = lambda pr_, role: prate(pa_rows(G, set='id', role=role, primitive=pr_), 'hit').value
    lo5 = min(hit(p, ro) for p in five for ro in ('pick', 'place') if hit(p, ro) is not None)
    worse = sorted(
        p
        for p in {r['primitive'] for r in pa_rows(G)}
        if p not in five and any(hit(p, ro) is not None and hit(p, ro) < lo5 for ro in ('pick', 'place'))
    )
    pt(
        'app:vlb: the pointer does worse on mahjong tiles and playing cards (phrase)',
        f'held-out frames: the tasks outside the five whose pick or place hits fall below the lowest of the five ({lo5:.1f}%)',
        'select_mahjong, select_poker',
        {'select_mahjong', 'select_poker'} <= set(worse),
        ', '.join(worse),
        pa_rows(G),
        note='vlabench_initial_s0: '
        + '; '.join(
            f'{p} pick {hit(p, "pick"):.1f} place {"n/a" if hit(p, "place") is None else round(hit(p, "place"), 1)}'
            for p in sorted({r["primitive"] for r in pa_rows(G)})
        )
        + '. vlabench_relational_s0 (test runs): '
        + '; '.join(
            f'{p} pick {prate(pa_rows(G3, set="id", role="pick", primitive=p), "hit").value:.1f}'
            for p in sorted({r["primitive"] for r in pa_rows(G3)})
        ),
    )
    vf = {
        a: {f: (rate(vb(a, (f,)), 'correct_first_grasp').value, rate(vb(a, (f,))).value) for f in CFF}
        for a in ('xvla_finetuned_vlabench', 'xvla_deixis_vlabench', 'pi05_finetuned_vlabench', 'pi05_deixis_vlabench')
    }
    VP = (('xvla_finetuned_vlabench', 'xvla_deixis_vlabench'), ('pi05_finetuned_vlabench', 'pi05_deixis_vlabench'))
    gn = lambda b, d, f: vf[d][f][0] - vf[b][f][0]
    K = 'app:vlb: largest grasp gain on negation, fewer relational completions and X-VLA grasp gain'
    pt(
        K,
        'largest gain in first grasps on the instructed object is CF-NEG, both policies',
        'CF-NEG',
        all(max(CFF, key=lambda f: gn(b, d, f)) == 'CF-NEG' for b, d in VP),
        '; '.join(f'{d}: ' + ', '.join(f'{f} {gn(b, d, f):+.1f}' for f in CFF) for b, d in VP),
        vb('xvla_deixis_vlabench'),
    )
    for pol in VLB_ARMS:
        delta, low, high, rr = vlb_ci(pol, ('CF-REL',), VF['succ'])
        for key in (K, 'VLABench relational completion'):
            pt(
                key,
                pol + ' CF-REL success, Deixis minus fine-tuned',
                'fewer',
                high < 0,
                f'{delta:+.1f} [{low:.1f}, {high:.1f}]',
                rr,
            )
    delta, low, high, rr = vlb_ci('X-VLA', ('CF-REL',), VF['corr'])
    pt(
        K,
        'X-VLA CF-REL correct first grasp, Deixis minus fine-tuned',
        'more',
        low > 0,
        f'{delta:+.1f} [{low:.1f}, {high:.1f}]',
        rr,
    )
    K = 'app:vlb: after a first stable grasp on the instructed object, completed / episodes (%): X-VLA Deixis, baseline; pi0.5 Deixis, baseline'
    for i, a in enumerate(
        ('xvla_deixis_vlabench', 'xvla_finetuned_vlabench', 'pi05_deixis_vlabench', 'pi05_finetuned_vlabench')
    ):
        X(
            K,
            3 * i,
            f'{a}: successes after a first stable grasp on the instructed object',
            lambda a=a: V(sac(a)[0], vb(a)),
        )
        X(
            K,
            3 * i + 1,
            f'{a}: counterfactual episodes with the first stable grasp on the instructed object',
            lambda a=a: V(sac(a)[1], vb(a)),
        )
        X(K, 3 * i + 2, f'{a}: share (%)', lambda a=a: V(100.0 * sac(a)[0] / sac(a)[1], vb(a)))
    F0 = 'vlabench_first_frame_pointer.csv'
    K = 'app:frame0: pointer before relational training on the instructed object, relational validation first frames / relation asks for the unusual instance (%)'
    X(
        K,
        0,
        'before, CF-REL, on the instructed object',
        lambda: prate(pa_rows(F0, pointer='before', family='CF-REL'), 'on_instructed'),
    )
    X(
        K,
        1,
        'before, CF-REL where the relation disagrees with the usual pick',
        lambda: prate(pa_rows(F0, pointer='before', family='CF-REL', relation_agrees='0'), 'on_instructed'),
    )

    def paired(family):
        a_ = {r['episode_id']: r['on_instructed'] == '1' for r in pa_rows(F0, pointer='before', family=family)}
        b2_ = {r['episode_id']: r['on_instructed'] == '1' for r in pa_rows(F0, pointer='after', family=family)}
        assert set(a_) == set(b2_)
        return (
            sum(b2_[k] and not a_[k] for k in a_),
            sum(a_[k] and not b2_[k] for k in a_),
            sum(a_.values()),
            sum(b2_.values()),
            len(a_),
        )

    K = 'app:frame0: relational frames right after retraining / rare-object points lost'
    X(
        K,
        0,
        'after, CF-REL frames on the instructed object',
        lambda: V(paired('CF-REL')[3], pa_rows(F0, family='CF-REL')),
    )
    truth(
        f'text "{K}" (all relational frames right after retraining)',
        'all',
        paired('CF-REL')[3] == paired('CF-REL')[4],
        f"{paired('CF-REL')[3]} of {paired('CF-REL')[4]}",
        pa_rows(F0),
    )
    X(
        K,
        1,
        'CF-ID: before - after, on the instructed object (points)',
        lambda: V((paired('CF-ID')[2] - paired('CF-ID')[3]) * 100.0 / paired('CF-ID')[4], pa_rows(F0, family='CF-ID')),
    )

    K = 'Earlier policy, relational and ground-truth points'
    rel = lambda t, **f: P(t, 'correct_first_grasp', seeds=None, family='CF-REL', **f)
    X(K, 0, 'xvla_pointer, relational pointer', lambda: rel('vlabench_cf_dev_relational_pointer', arm='xvla_pointer'))
    X(K, 1, 'xvla_pointer, ground-truth points', lambda: rel('vlabench_cf_dev', arm='xvla_pointer', pointer='gt'))
    # languages
    K = 'tab:lang caption: CF-Spatial validation episodes / negated pick queries / affirmative counterparts'
    cfq2 = [r for r in LR['before'] if r['kind'] == 'cf' and r['lang'] == 'en' and r['role'] == 'pick']
    nvq = [r for r in LR['before'] if r['kind'] == 'nv' and r['lang'] == 'en' and r['role'] == 'pick']
    X(K, 0, 'CF-Spatial first frames per language (pick queries, before)', lambda: V(len(cfq2)))
    X(
        K,
        1,
        'negated pick queries per language (phrasings seen in training)',
        lambda: V(len([r for r in nvq if r.get('bucket') == 'neg_pick' and not r.get('excluded')])),
    )
    X(K, 2, 'affirmative counterparts', lambda: V(len([r for r in nvq if r.get('bucket') == 'neg_contrast'])))

    three_bowls_text()


# Supplementary results, current tables and figure panels.
def extension_rows(arm, st, cell=None):
    if st == 'neg':
        g, p = {
            'matched_xvla': ('Xvla_matched', 'x'),
            'matched_pi05': ('Pi05_matched', 'pi'),
            'xvla_warped_baseline': ('Xvla_warp', 'x'),
        }[arm]
        return neg3.rows(g, p)
    nm, tag = {
        'cf': (C70, DTS['cf70']),
        'obj': (CFO2, DTS['cfo2']),
        'neg': (NEG2, 'negation_test_second'),
        'orig': (ORIG, 'cf_spatial_test_70_79_original'),
        'pro': ('pro_spatial_40_49', 'pro_spatial_40_49'),
    }[st]
    t = nm + '_matched' if arm.startswith('matched_') else 'warped_training'
    rr = rows(t, arm=arm, **({'set': tag} if t == 'warped_training' else {}))
    if cell:
        rr = [r for r in rr if r['cell'] == cell]
    assert (
        len(rr)
        == len({(r['episode_id'], r['seed']) for r in rr})
        == dict(cf=450, orig=450, obj=450, neg=324, pro=300)[st]
    ), (arm, st, cell, len(rr))
    return rr


def main_extensions():
    for label, a in (
        ('X-VLA | Matched data', 'matched_xvla'),
        ('pi0.5 | Matched data', 'matched_pi05'),
        ('X-VLA | Warped training', 'xvla_warped_baseline'),
    ):
        cf, orig, obj_, neg = [extension_rows(a, st) for st in ('cf', 'orig', 'obj', 'neg')]
        twins = {(r['seed'], r['cf_job_id']): int(r['success']) for r in orig}
        assert len(twins) == len(cf)
        both = V(100 * sum(int(r['success']) * twins[r['seed'], r['episode_id']] for r in cf) / len(cf), cf + orig)
        vals = [rate(cf), rate(cf, 'biased'), rate(orig), both, rate(obj_), rate(obj_, 'biased'), rate(neg)]
        vals.extend(rate(extension_rows(a, 'pro', cell)) for cell in ('spa_swap', 'spa_task_bddl'))
        for col, (m, v) in enumerate(
            zip(
                ('success', 'wrong', 'original', 'both', 'object success', 'object wrong', 'negation', 'plate', 'goal'),
                vals,
            )
        ):
            T('tab:main', label, col, m, lambda v=v: v)
        if a != 'xvla_warped_baseline':
            b, d = (XB, XD) if a == 'matched_xvla' else (PB, PD)
            gain = lambda x: P(C70, arm=x, variant=notcag).value
            pt(
                'matched_data matched data',
                a,
                'less than one third of CF gap closed and negation below 10%',
                rate(cf).value - gain(b) < (gain(d) - gain(b)) / 3 and rate(neg).value < 10,
                f"{rate(cf).value:.1f} CF, {rate(neg).value:.1f} negation",
                cf + neg,
            )
    for row in [
        r
        for r in PV['tables']['tab:main']['rows']
        if r['row'].endswith(('Matched data', 'Warped training', 'Policy fix'))
    ]:
        truth(
            'tab:main ' + row['row'] + ' bold', 'none', '\\textbf' not in row['latex'], 'baseline comparison only', []
        )


def b3rows(a, st, prompt):
    return rows('prompt_controls', arm=a, set='negation_test_second' if st == 'neg2' else DTS[st], test_prompt=prompt)


def prompt_checks():
    lab = 'tab:dropout'
    for pol, f, i, h in [('X-VLA', XD, XK, 'xvla_half_fixed'), ('pi0.5', PD, PK, 'pi05_half_fixed')]:
        names = {
            'FF': ('fixed', 'fixed'),
            'II': ('instruction', 'instruction'),
            'IF': ('instruction', 'fixed'),
            'IN': ('instruction', 'neutral'),
            'HI': ('half fixed', 'instruction'),
            'HF': ('half fixed', 'fixed'),
        }
        for col, (st, field) in enumerate([('cf70', 'biased'), ('cfo2', 'biased'), ('neg2', 'success')], 1):
            get = lambda a: dt_neg2_rows(a) if st == 'neg2' else dt_arm(a, st)
            data = dict(FF=get(f), II=get(i), HI=get(h), HF=b3rows(h, st, 'fixed'))
            if st != 'cfo2':
                data.update(IF=b3rows(i, st, 'fixed'), IN=b3rows(i, st, 'neutral'))
            paired = lambda rr: {(r['seed'], r['episode_id'], r['task_id'], r['env_seed']) for r in rr}
            ref = paired(data['FF'])
            assert all(len(rr) == len(ref) and paired(rr) == ref for rr in data.values())
            vals = {k: rate(rr, field) for k, rr in data.items()}
            best = (max if field == 'success' else min)(vals, key=lambda k: vals[k].value)
            intervals = {k: lib_ci(data[best], rr, field)[1:3] for k, rr in data.items() if k != best}
            sep = all(lo > 0 or hi < 0 for lo, hi in intervals.values())
            for k, v in vals.items():
                train, test = names[k]
                row = pol + ' with Deixis | ' + train
                if k in ('HF', 'IF', 'IN'):
                    T(lab, row, col, st + ' ' + field, lambda v=v: v, c0=test)
                bold = is_bold(lab, row, col, test)
                want = k == best and sep
                name = f'{pol} {train} / {test} {st}'
                BOLD[lab].append((name, bold == want))
                truth(
                    lab + ' bold rule: ' + name,
                    str(bold),
                    bold == want,
                    str(want),
                    v.rows,
                    f'best {best}, paired intervals {intervals}',
                )
            if st == 'neg2':
                x, y = b3rows(i, st, 'neutral'), b3rows(i, st, 'fixed')
                ci = lib_ci(x, y)
                pt(
                    'B3 neutral prompt',
                    pol,
                    'no improvement over fixed',
                    ci[0] <= 0 and ci[1] <= 0 <= ci[2],
                    str(ci[:3]),
                    x + y,
                )
                assert abs(rate(y).value - fp_neg(i, 'second negation test set', 'fixed prompt at test').value) < 1e-8


def peek_checks():
    # Compare the six numeric cells and their typography independently.
    # Table 2 shares its draw stream with the other prompt rows. Appendix D
    # uses the paired intervals defined by the PEEK-style evaluation.
    cfg = (CODE / 'pi05/pi05_mask.py').read_text(encoding='utf-8')
    radii = ast.literal_eval(re.search(r'^R256 = (.*)$', cfg, re.M)[1])
    X('PEEK-style mask', 0, 'front-view discs', lambda: V(len(radii), [dict(_t='pi05/pi05_mask.py')], str(radii)))
    X(
        'PEEK-style baseline gains',
        1,
        'bootstrap coverage (%)',
        lambda: V(100 * (1 - 2 * peek.TAIL / peek.DRAWS), note='Equal tails, 10,000 paired draws'),
    )

    def series(key, offset, name, values, records):
        for j, (label, v) in enumerate(values, offset):
            X(key, j, name + ' ' + label, lambda: V(v, records))

    def contrast(d, task=False):
        result = [('difference', d['mean']), ('state low', d['state_ci95'][0]), ('state high', d['state_ci95'][1])]
        if task:
            result += [('task low', d['task_ci95'][0]), ('task high', d['task_ci95'][1])]
        return result

    for j, (pol, label) in enumerate((('x', 'X-VLA'), ('pi', 'pi0.5'))):
        row = label + ' with the points | PEEK-style input'
        (entry,) = [r for r in PV['tables']['tab:prompt']['rows'] if r['row'] == row]
        for col, st in enumerate(('cf70', 'cfo2', 'neg2')):
            data = peek.paired(pol, st)
            rr, fixed, ft = (list(data[k].values()) for k in ('peek', 'deixis', 'baseline'))
            T('tab:prompt', row, col, st, lambda: rate(rr))
            cell = entry['latex'].split('&')[col + 1]
            marks = re.findall(r'\\(textbf|underline)\b', cell)
            printed = {(): 'plain', ('textbf',): 'bold', ('underline',): 'underlined'}.get(tuple(marks), 'invalid')
            d = study.contrast(rr, fixed)
            low, high = d['states']
            want = 'bold' if low > 0 else 'underlined' if high < 0 else 'plain'
            gap = peek.estimate(data, 'deixis', 'peek')
            lo, hi = gap['state_ci95']
            # Both the table and Appendix D must support the printed style.
            appendix_style = 'underlined' if lo > 0 else 'bold' if hi < 0 else 'plain'
            truth(
                'tab:prompt style ' + row + ' ' + st,
                printed,
                printed == want == appendix_style,
                want,
                rr + fixed,
                f'PEEK-style minus fixed: {d}. Deixis minus PEEK-style: {gap}',
            )
            if st in ('cf70', 'neg2'):
                gain = peek.estimate(data, 'peek', 'baseline')
                values = contrast(gain)
                name = label + ' ' + st + ' PEEK-style minus fine-tuned'
                key = 'PEEK-style baseline gains'
                if j == 0 and st == 'cf70':
                    series(key, 0, name, values[:1], rr + ft)
                    series(key, 2, name, values[1:], rr + ft)
                else:
                    series(key, 4 if st == 'cf70' else 7 + 3 * j, name, values, rr + ft)
            if st == 'cf70':
                series(
                    'PEEK-style spatial gaps',
                    5 * j,
                    label + ' Deixis minus PEEK-style',
                    contrast(gap, task=True),
                    fixed + rr,
                )
                total = rate(fixed).value - rate(ft).value
                pt(
                    'PEEK-style spatial',
                    label + ' share of Deixis gain recovered',
                    'more than half',
                    total > 0 and gain['mean'] > total / 2,
                    f"{gain['mean']:.2f} of {total:.2f} points",
                    rr + ft + fixed,
                )
                by = {}
                for bowl in (True, False):
                    a, b = ([r for r in z if ('bowl' in r['instruction']) == bowl] for z in (rr, fixed))
                    assert len(a) == len(b) == (150 if bowl else 300)
                    by[bowl] = rate(a).value - rate(b).value
                    series(
                        'PEEK-style by object',
                        (0 if bowl else 4) + 2 * j,
                        label + (' bowl' if bowl else ' other'),
                        [('PEEK-style', rate(a).value), ('Deixis', rate(b).value)],
                        a + b,
                    )
                pt(
                    'PEEK-style spatial',
                    label + ' by object, PEEK-style minus Deixis',
                    'well below on the other objects' + (', above on bowls' if pol == 'x' else ''),
                    by[False] < -10 and (pol != 'x' or by[True] > 0),
                    str(by),
                    rr + fixed,
                )
            elif st == 'neg2':
                key = 'PEEK-style negation'
                target = 100 * float(exp_text(key, 0)) / float(exp_text(key, 1))
                # "About one in ten" at the stated resolution of one tenth.
                pt(
                    key,
                    label + ' success',
                    f'about {target:g}%',
                    abs(rate(rr).value - target) < 5,
                    f'{rate(rr).value:.2f}%',
                    rr,
                )
            elif pol == 'x':
                pt('PEEK-style object', label + ' successes', 'none', count(rr).value == 0, count(rr).value, rr)
            else:
                pt(
                    'PEEK-style object',
                    label + ' Deixis minus PEEK-style',
                    'state interval includes zero',
                    lo <= 0 <= hi,
                    str(gap),
                    fixed + rr,
                )
                key = 'PEEK-style object gap and wrong placements'
                series(key, 0, label + ' Deixis minus PEEK-style', contrast(gap), fixed + rr)
                X(key, 3, 'PEEK-style wrong (%)', lambda: rate(rr, 'biased'))
                X(key, 4, 'Deixis wrong (%)', lambda: rate(fixed, 'biased'))
                wrong = peek.estimate(data, 'peek', 'deixis', 'biased')
                pt(
                    key,
                    label + ' wrong placements',
                    'more with PEEK-style input',
                    wrong['mean'] > 0,
                    str(wrong),
                    rr + fixed,
                )


def new_tests():
    def series(key, rr, vals, offset=0):
        for i, v in enumerate(vals, offset):
            X(key, i, 'measurement ' + str(i + 1), lambda: V(v, rr))

    for j, (pol, f, i, h) in enumerate([('X-VLA', XD, XK, 'xvla_half_fixed'), ('pi0.5', PD, PK, 'pi05_half_fixed')]):
        for col, st in enumerate(('cf70', 'cfo2', 'neg2'), 1):

            def arm(a):
                return dt_neg2_rows(a) if st == 'neg2' else dt_arm(a, st)

            fixed = arm(f)
            words = arm(h)
            blank = b3rows(h, st, 'fixed')
            for train, test, rr in [
                ('fixed', 'fixed', fixed),
                ('half fixed', 'fixed', blank),
                ('half fixed', 'words', words),
                ('words', 'words', arm(i)),
            ]:
                row = pol + ' with the points | ' + train
                T('tab:prompt', row, col, st, lambda: rate(rr), c0=test)
                (cell,) = [
                    z['latex'].split('&')[col + 1]
                    for z in PV['tables']['tab:prompt']['rows']
                    if z['row'] == row and z['cells'][0] == test
                ]
                got = 'bold' if r'\textbf' in cell else 'underlined' if r'\underline' in cell else 'plain'
                d = study.contrast(rr, fixed)
                lo, hi = d['states']
                want = 'bold' if lo > 0 else 'underlined' if hi < 0 else 'plain'
                truth('tab:prompt style ' + row + ' / ' + test + ' ' + st, got, got == want, want, rr + fixed, str(d))
                if st == 'cfo2' and rr is words:
                    series('Half-fixed contrasts', rr + fixed, [d['change'], *d['states'], *d['tasks']], j * 5)
            if st == 'cf70':
                for rr in (words, arm(i)):
                    lo, hi = study.contrast(rr, blank if rr is words else fixed)['states']
                    pt(
                        'Abstract half-fixed training',
                        pol + ' cf70, reading the words',
                        'state interval includes zero',
                        lo <= 0 <= hi,
                        str((lo, hi)),
                        rr + fixed,
                    )
            if (not j and st == 'cfo2') or (j and st == 'neg2'):
                diff = study.contrast(blank, words)
                pt(
                    'Abstract half-fixed training',
                    pol + ' ' + st,
                    'words help' if not j else 'words hurt',
                    diff['states'][1] < 0 if not j else diff['states'][0] > 0,
                    str(diff),
                    blank + words,
                )
                if not j:
                    paired = pairs(words, blank)
                    assert len(paired) == 450
                    sub = [(x, y) for x, y, _, _ in paired if x['first_ref_hit'] == y['first_ref_hit'] == '1']
                    series(
                        'Half-fixed paired outcomes',
                        words + blank,
                        [len(sub), *[sum(int(pair[j]['success']) for pair in sub) for j in (0, 1)]],
                    )
                    change = collections.Counter()
                    for x, y, u, v in paired:
                        change[x['task_id']] += u - v
                    series(
                        'Half-fixed grocery changes',
                        words + blank,
                        [sum(v > 0 for v in change.values()), len(change), sum(v < 0 for v in change.values())],
                    )
                    series('B3 state intervals', blank + words, [-diff['change'], *diff['states'], *diff['tasks']], 2)
                else:
                    lo, hi, n = boot(pairs(blank, words), lambda x: x['episode_id'], seed=0)
                    series('B3 state intervals', blank + words, [lo, hi])
    series('Prompt design', words, [len(set(x['seed'] for x in words)), 100 * (1 - 2 * 0.025)])
    relations = study.relation_counts()
    (held,) = [k for k, v in relations.items() if not v['training']]
    assert 'between' in relations[held]['relation']
    series('Held-out relation', [dict(_t='negated_training_relations.json')], [len(relations) - 1, len(relations)])
    for j, a in enumerate((XD, PD)):
        rr = [x for x in main_arm(a, 'negation') if x['task_id'] == held]
        series('Held-out relation', rr, [rate(rr).value], 2 + j)
        pt(
            'Ninth negated instruction',
            a,
            'at least ' + exp_text('Ninth negated instruction', 0) + '%, below the other eight',
            float(exp_text('Ninth negated instruction', 0))
            <= rate(rr).value
            < rate([x for x in main_arm(a, 'negation') if x['task_id'] != held]).value,
            rate(rr).value,
            rr,
        )
    series('Held-out relation', rr, [len(set(x['ptr'] for x in rr))], 4)
    q = study.completion()
    base, method = q['pi05_finetuned_vlabench'], q['pi05_deixis_vlabench']
    rr = vb('pi05_finetuned_vlabench') + vb('pi05_deixis_vlabench')
    series('Pick-only tasks', rr, [base['pick'][2]])
    gains = {k: method[k][0] - base[k][0] for k in ('pick', 'other')}
    pt(
        'Pick-only tasks',
        'pi0.5 additional completions',
        'net gain confined to pick-only tasks',
        sum(gains.values()) > 0 and gains['other'] <= 0,
        str(gains),
        rr,
    )
    series('Pick-only completion', rr, [base['pick'][0], *method['pick'][:2], base['other'][0], *method['other']])
    rr = rows('dev_xvla_updated', seeds=(0,), cell='cf_spatial', arm=XD)
    dd = rows('test_cf_spatial_60_69', seeds=(0,), cell='cf_spatial', arm=PB)

    def bounds(q):
        states = sorted(set(int(x['initial_state']) for x in q))
        assert states == list(range(states[0], states[-1] + 1))
        return [states[0], states[-1]]

    series(
        'Validation and development',
        rr + dd,
        [*bounds(rr), len(rr), len({x['task_id'] for x in rr}), sum(x['group'] == 'bowl' for x in rr), *bounds(dd)],
    )
    path = CODE / 'pointer/scene_utils.py'
    size = int(re.search(r'def make_env.*cam=(\d+)', path.read_text(encoding='utf8'))[1])
    series('Pointer image', [dict(_t=path.name)], [size])
    gains = [
        abs(
            round(rate(main_arm(a, 'object')).value, 1)
            - round(rate(main_arm(b, 'object')).value, 1)
            - round(rate(main_arm(a, 'object')).value - rate(main_arm(b, 'object')).value, 1)
        )
        for a, b in ((XD, XB), (PD, PB))
    ]
    series('Rounding', main_arm(PD, 'object') + main_arm(PB, 'object'), [max(gains)])
    n = boot.__defaults__[-1]
    series('Interval levels', [], [100 * (9749 - 249) / n] * 6)
    decisions = {}
    geom = list(h7_states().values())
    stats = bowls.lookup(geom, 'balanced', axis=1, decisions=decisions)
    series('Vertical lookup', geom, [stats['percent']])
    for j, ok in enumerate((True, False), 1):
        part = [x for x in h7_pt('retrained + rewrite') if decisions[x['state_id'], x['slot']] == ok]
        series('Vertical lookup', part, [rate(part, 'correct').value], j)
    early = json.loads((ROOT / 'data/earlier_evaluations.json').read_bytes())
    rr = rows('vlabench_cf_test_40_59')
    ix = [int(x['k']) for x in rr]
    key = 'Earlier evaluations'

    def early_wrong(arm):
        run = early[arm]
        assert sum(run['success']) == sum(run['by_task'])
        assert len(run['success']) == len(run['wrong']) == 3
        return 100 * sum(run['wrong']) / (len(run['wrong']) * early['episodes_per_seed'])

    before, after = early_wrong('reference'), early_wrong('candidate')
    summary = [dict(_t='earlier_evaluations.json')]
    pt(
        key,
        'earlier CF-Object comparison',
        'success up, wrong beyond margin',
        sum(early['candidate']['success']) > sum(early['reference']['success'])
        and after - before > 100 * early['margin'],
        [before, after],
        summary,
        'Seed totals and protocol margin',
    )
    for j, v in enumerate(
        early['spatial'] + early['object'] + [after, before, 100 * early['margin'], min(ix), max(ix)]
    ):
        evidence = rr if j >= 9 else summary
        note = 'split inventory' if j < 6 else 'seed totals' if j < 8 else 'protocol threshold' if j == 8 else ''
        X(key, j, 'index or percentage', lambda: V(v, evidence, note))


def current_tables():
    main_extensions()
    prompt_checks()
    rates = {}
    for row, a in (
        ('no warping', 'xvla_without_warp'),
        ('no point tokens', 'xvla_without_tokens'),
        ('marker only', 'xvla_markers'),
    ):
        rates[a] = []
        for col, (st, f) in enumerate(
            [
                ('cf_spatial_70_79', 'success'),
                ('cf_spatial_70_79', 'biased'),
                ('cf_object_v2_test', 'success'),
                ('cf_object_v2_test', 'biased'),
                ('negation_test_2', 'success'),
            ]
        ):
            rr = rows('xvla_interface_split', arm=a, set=st)
            assert len(rr) == (324 if col == 4 else 450)
            T('tab:ablate_test', row, col, st + ' ' + f, lambda: rate(rr, f))
            rates[a].append(rate(rr, f).value)
    phrase('ablation claim')
    for a in ('xvla_without_warp', 'xvla_without_tokens'):
        dev = P('xvla_interface_split', 'success', arm=a, set='cf_spatial_dev').value
        assert dev < 53.6 and rates[a][0] < 52.9, (a, dev, rates[a][0])
    assert (
        P('xvla_interface_split', 'success', arm='xvla_markers', set='cf_object_dev').value == 0
        and rates['xvla_markers'][2] == 0
    )
    per = {}
    for col, a in enumerate((XB, XD, PB, PD), 1):
        rr = main_arm(a, 'spatial')
        per[a] = {}
        for k in range(1, 16):
            sub = [r for r in rr if int(r['task'].split('-')[0]) == k]
            assert len(sub) == (90 if a in (XD, PD) else 30) and len({r['task'] for r in sub}) == 1
            per[a][k] = rate(sub).value
            T('tab:cf_tasks', str(k), col, a, lambda: rate(sub))
    for b, d in ((XB, XD), (PB, PD)):
        key = 'CF gains and sample size'
        gain = sum(per[d][k] > per[b][k] for k in per[b])
        pt(key, d, 'at least ' + exp_text(key, 0), gain >= int(exp_text(key, 0)), gain, main_arm(d, 'spatial'))
        for i, n in enumerate(
            [len(per[b]), len(main_arm(b, 'spatial')) // len(per[b]), len(main_arm(d, 'spatial')) // len(per[d])], 1
        ):
            X(key, i, d + ' vs ' + b, lambda: V(n, main_arm(d, 'spatial') + main_arm(b, 'spatial')))
    for i, k in enumerate(('initial_state', 'seed', 'ptr')):
        X('CF task caption', i, k, lambda: V(len({r[k] for r in sub}), sub))

    a = rows('libero_pro_official', arm=PB, cell='spa_swap')
    ns = len({r['initial_state'] for r in a})
    X('PRO appendix states', 0, 'states', lambda: V(ns, a))
    for i, n in enumerate(
        (ns, len({r['initial_state'] for r in a if int(r['initial_state']) < 40}), len({r['seed'] for r in a}))
    ):
        X('PRO caption', i, 'states or seeds', lambda: V(n, a))

    for i, f in enumerate(('success', 'correct_first_grasp')):
        X('pi05_deixis_vlabench crop on test', i, f, lambda: rate(rows(VB, arm='pi05_fixed_crop', family=CFF), f))

    def conflict(a):
        return [r for r in vb(a, ('CF-REL',)) if r['target'] != r['favoured']]

    rel = vb('pi05_deixis_vlabench', ('CF-REL',))
    for i, rr in enumerate((conflict('pi05_deixis_vlabench'), rel)):
        X(
            'pi05_deixis_vlabench unusual instance',
            i,
            'distinct states',
            lambda: V(len({(r['primitive'], r['k']) for r in rr}), rr),
        )
    for i, a0 in enumerate(('pi05_deixis_vlabench', 'pi05_finetuned_vlabench')):
        X('pi05_deixis_vlabench unusual instance', 2 + i, a0, lambda: rate(conflict(a0), 'correct_first_grasp'))
    X(
        'VLABench pooled denominator',
        0,
        'three counterfactual kinds',
        lambda: V(len(vb('pi05_deixis_vlabench')), vb('pi05_deixis_vlabench')),
    )
    c = lambda a: rate([r for r in vb(a) if r['correct_first_grasp'] == '1']).value
    pt(
        'VLABench conditional completion',
        'conditional task success',
        'X-VLA lower, pi0.5 within five points',
        c('xvla_deixis_vlabench') < c('xvla_finetuned_vlabench')
        and abs(c('pi05_deixis_vlabench') - c('pi05_finetuned_vlabench')) <= 5,
        str([c(a) for pair in VLB_ARMS.values() for a in pair]),
        rel,
    )
    b1_checks()
    camera_checks()
    matched_checks()
    recipes()
    configuration()


def recipes():
    def source(path):
        return ((CODE if path.endswith(".py") else ROOT) / path).read_text(encoding='utf8')

    md = ast.literal_eval(
        next(
            x.value
            for x in ast.parse(source('pointer/train_pointer.py')).body
            if isinstance(x, ast.Assign) and x.targets[0].id == 'MIX_D'
        )
    )
    me = source('pointer/train_negation.py').split('MIX_E = {**{k: round(')[1].split('\n')[0]
    mix = list(md.values()) + [float(me.split()[0])] + [float(x) for x in re.findall(r"'neg_\w+': ([\d.]+)", me)]
    assert len(mix) == 12 and all(abs(sum(q) - 1) < 1e-8 for q in (mix[:8], mix[8:]))
    for i, x in enumerate(mix):
        T(
            'tab:pointers',
            PV['tables']['tab:pointers']['rows'][i]['row'],
            0,
            'training mix (%)',
            lambda: V(100 * x, note='pointer/train_pointer.py and train_negation.py'),
        )
    meta = [
        json.loads(source('data/training/' + f + '.json'))
        for f in (
            'pointer/base_pointer_s0_train_meta',
            'policy/xvla_deixis_s0_run_meta',
            'policy/pi05_deixis_s0_run_info',
        )
    ]
    p, x, q = [m['args'] for m in meta]

    vals = {
        'Steps': [m['args']['steps'] for m in meta],
        'Batch': [p['bs'], x['grad_accum'] * x['batch_size'], q['global_bs']],
        'Learning rate': [z['lr'] for z in (p, x, q)],
        'Warm-up steps': [p['warmup'], x['warmup_steps'], q['warmup_steps']],
        'Final LR factor': [0, x['min_lr_ratio'], q['min_lr_ratio']],
    }
    for row, seq in vals.items():
        for j, n in enumerate(seq):
            T(
                'tab:hparams',
                row,
                j,
                ['pointer', 'X-VLA', 'pi0.5'][j],
                lambda: V(n, note='training configuration and cosine schedule'),
            )
    logs = json.loads(source('data/training_summary.json'))
    assert meta[0]['n_params'] == logs['pointer']['parameters']
    assert meta[1]['n_params'] == meta[1]['n_trainable_params'] == logs['xvla'][0]['trainable_parameters']


def current_figures():

    import measurements

    vals = PV['figures']['values']
    computed = {r['fig'] + ' | ' + r['key']: r for r in measurements.measurements(HERE)}
    assert set(vals) == set(computed)
    for k, v in vals.items():
        note = 'numeric label' if v['label'] else 'plotted measurement'
        F(k, v['printed'], lambda: V(float(computed[k]['printed']), note='figures/measurements.py, ' + note))


def configuration():
    def src(f):
        return ((CODE if f.endswith(".py") else ROOT) / f).read_text(encoding='utf8')

    def js(f):
        return json.loads(src(f))

    def values(key, seq, note, rr=()):
        assert len(seq) == len(PV['text'][key]['values']), key
        for j, n in enumerate(seq):
            X(key, j, note, lambda: V(n, rr, note))

    ptr = js('data/training/pointer/base_pointer_s0_train_meta.json')
    xv = js('data/training/policy/xvla_deixis_s0_run_meta.json')
    xx = js('data/training/policy/xvla_deixis_s0_u1_config.json')
    x = xv['args']
    b5 = js('experiments/control_results/pi05_deixis_vlabench_protocol.json')
    masks = src('pi05/pi05_mask.py')
    crop = src('pi05/pi05_crop.py')
    side, res = [int(k) for k in re.search(r'CROP_SIDE_FRAC = (\d+) / (\d+)', crop).groups()]
    size = int(re.search(r'CROP_OUT = (\d+)', crop)[1])
    radii = ast.literal_eval(re.search(r'R256 = (\{[^\n]+\})', masks)[1])
    ring = float(re.search(r'RING = ([\d.]+)', masks)[1])
    nr = js('data/training/policy/gen_demos_stats.json')
    demos = sum(nr['by_task'].values())
    assert demos == nr['n_episodes']
    coord = list(map(int, re.search(r'(\d+)-(\d+) norm', ptr['prompt_pick']).groups()))
    for key in ('Coordinate grid', 'Pointer response grid'):
        values(key, coord, 'pointer training prompt')
    values('Crop size', [side], 'pi05/pi05_crop.py')
    values(
        'Masks and crop',
        [radii['pick'], radii['place'], radii['ee'], res, ring, side, radii['pick'], radii['place'], size],
        'mask and close-up configuration',
    )
    values('Scripted demonstrations', [demos], 'successful demonstrations by task')
    pro = rows('libero_pro_official', arm=PB, cell='spa_swap')
    states = {int(r['initial_state']) for r in pro}
    values('Official range', [min(states), max(states)], 'LIBERO-PRO state indices', pro)
    sample = (SETTINGS / 'sampling.py').read_text(encoding='utf8')
    xy, dup = map(float, re.search(r'STAB_XY, DUP_M = ([\d.]+), ([\d.]+)', sample).groups())
    wait = int(re.search(r'wait_steps=(\d+)', (SETTINGS / 'sample_objects.py').read_text(encoding='utf8'))[1])
    values('Sampler thresholds', [100 * xy, wait, 1000 * dup], 'sampling protocol, metres to cm and mm')
    cf = extension_rows('xvla_warped_baseline', 'cf')
    (horizon,) = {int(r['max_steps']) for r in cf}
    values('CF horizon', [horizon, wait], 'CF jobs and sampler', cf)
    values(
        'VLABench horizon',
        [int(re.search(r'MAXLEN = (\d+)', (SETTINGS / 'vlabench_jobs.py').read_text(encoding='utf8'))[1])],
        'settings/vlabench_jobs.py',
    )
    margin = float(
        re.search(
            r'QN, MARGIN, MIN_PX = \d+, ([\d.]+)', (SETTINGS / 'negation_examples.py').read_text(encoding='utf8')
        )[1]
    )
    values('Negation training margin', [100 * margin], 'generator margin in cm')
    mix = [float(k.split('@')[1].split('#')[0]) for k in x['data']]
    for i, v in enumerate([mix[2], mix[0], mix[1], mix[3], xx['warp_p'], 100 * xx['warp_rmax']], 1):
        X(
            'X-VLA recipe',
            i,
            'X-VLA run metadata and warp configuration',
            lambda: V(v, note='X-VLA run metadata and warp configuration'),
        )
    X('pi0.5 recipe', 1, 'successful demonstrations', lambda: V(demos, note='gen_demos_stats.json'))

    values(
        'Optimisation',
        [
            *x['betas'],
            x['max_grad_norm'],
            x['grad_accum'],
            x['batch_size'],
            x['lr_coef'],
            ptr['args']['vis_lr_mult'],
            ptr['res'],
            b5['steps'],
            b5['lr'],
        ],
        'policy and pointer metadata and pi05_deixis_vlabench launch settings',
    )
    (seed,) = {int(r['seed']) for r in rows(RB, set='pointer_noise')}
    values('Noise seed', [seed], 'validation seed')
    values('Robustness runs', [seed, res], 'validation seed and native resolution')
    values('Wrist seed', [seed], 'seed used by the wrist comparison')
    values('Policy repetitions', [len({r['seed'] for r in cf})], 'number of policy seeds', cf)
    values('CF ablation seeds', [len({r['seed'] for r in rows('xvla_interface_split')})], 'number of ablation seeds')
    paired = (SETTINGS / 'paired_states.py').read_text(encoding='utf8')
    ee = rows('paired_negation_updated', arm=XD, variant='aff_R', seeds=(0,))
    (states,) = set(collections.Counter(r['task_id'] for r in ee).values())
    keep, _, pool, _, _, sep = ast.literal_eval(
        re.search(r'N_KEEP, MIN_KEEP, POOL, MAX_SEEDS, N_WAIT, DUP_M = (.*)', paired)[1]
    )
    assert keep == states
    values('Paired test exclusion', [pool, states], 'paired generator and retained states per task', ee)
    values('Paired separation', [100 * sep], 'paired generator exclusion in cm')
    values('Negation candidates', [sum(history.DATA['trials'])], 'trials per task in aggregate_counts.json')
    values('Negation separation', [1000 * history.DATA['dup_m']], 'recorded separation in mm')
    values(
        'Pointer distance',
        [100 * float(re.search(r'return dist <= ([\d.]+), dist', src('pointer/point_utils.py'))[1])],
        'pointer hit tolerance in cm',
    )
    test_pro = rows('pro_counts', arm=XD, cell=('spa_swap', 'spa_task_bddl'))
    indices = {int(r['initial_state']) for r in test_pro}
    values(
        'Supervision exclusion',
        [min(indices), max(indices)],
        'test state range only, no re-audit of training data',
        test_pro,
    )


# Additional paper assertions. Compare unrounded rates and preserve the original text.
R13 = ROOT / 'experiments/additional_results'


def supplementary(f):
    return json.loads((R13 / f).read_bytes())


def checked(key, what, ok, value, rr=()):
    pt(key, what, 'yes', ok, str(value), rr)


def placement_interval(a, b):
    def counts(rr):
        groups = collections.defaultdict(list)
        for r in rr:
            groups[r['state_id']].append(r)
        out = {}
        for s, rs in groups.items():
            wb = [r for r in rs if int(r['n_placed'])]
            neg = [r for r in wb if r['polarity'] == 'neg']
            out[s] = (
                sum(int(r['success']) for r in wb),
                len(wb),
                sum(bool(set(r['placed'].split(';')) & set(r['distractors'].split(';'))) for r in neg),
                len(neg),
            )
        return out

    x, y = counts(a), counts(b)
    assert len(x) == 90 and x.keys() == y.keys()
    pairs_ = [x[s] + y[s] for s in sorted(x)]
    gen = random.Random(20261130)
    draws = {'correct': [], 'excl': []}
    for _ in range(10000):
        totals = list(map(sum, zip(*(pairs_[gen.randrange(90)] for _ in range(90)))))
        for off, k in ((0, 'correct'), (2, 'excl')):
            ha, na, hb, nb = totals[off : off + 2] + totals[off + 4 : off + 6]
            if na and nb:
                draws[k].append(100 * (ha / na - hb / nb))

    def ends(v):
        v.sort()
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    return {k: ends(v) for k, v in draws.items()}


def b1_checks():
    st = h7_states()

    from parse_relations import restate

    rule = json.loads((bowls.V7 / 'restate_balanced.json').read_bytes())
    texts = [r['instruction'] for r in st.values()]
    g = json.loads((bowls.V7 / 'RESULTS_BOWLS7.json').read_bytes())['rw3_geometry']
    checked(
        'Three bowls text rule',
        'text rule and recorded geometry counts',
        all(restate(t) == rule[t] for t in texts) and len(texts) == g['both_pass'] == g['n_jobs'] and not g['failures'],
        (len(texts), len(set(texts)), g['both_pass']),
        st.values(),
    )
    early = json.loads((ROOT / 'three_bowls/expanded/REPORT_expanded.json').read_bytes())
    protocol = supplementary('bowls_protocol.json')
    test_use = ' '.join((HERE / 'paper/sections/appendix.tex').read_text(encoding='utf8').split())
    retry = 'A test episode that stopped on such an error before its outcome was recorded was run a second time, and the second run counts whatever its outcome.'
    vlb = rows(VB, where=lambda r: r['arm'] != 'pi05_fixed_crop') + rows(VB, arm='pi05_deixis_vlabench')
    errors = sum(r['physics_error'] == '1' for r in vlb)
    checked(
        'Three bowls test-use exceptions',
        'VLABench retry rule and second three-bowl run',
        retry in test_use and errors > 0 and early['time_utc'] < protocol['decision_utc'] < protocol['time_utc'],
        f'{errors}/{len(vlb)} final physics errors; earlier-set runs at {early["time_utc"]} and {protocol["time_utc"]}',
        vlb,
    )
    ptr = {r: h7_ptr(h7_pt(q)) for r, q in H1P}
    ptr['Outermost-bowl rule'] = h7_ptr(h7_rule(H1RULE))
    for j, k, _ in H1COLS:
        p, n = ptr['Three-bowl + restate'][k], ptr['Negation + restate'][k]
        checked(
            'app:h1: restated three-bowl pointer leads in every column',
            k,
            p > n,
            (p, n),
            h7_pt('retrained + rewrite') + h7_pt('negation + rewrite'),
        )
        for r, v in ptr.items():
            want = v[k] == max(t[k] for t in ptr.values())
            truth(f'tab:h1 bold {r} {k}', str(is_bold('tab:h1', r, j)), is_bold('tab:h1', r, j) == want, str(want), [])

    swap = {r['id']: r for r in load('h1c_pointer_test')}
    for model, key in [
        ('three_bowls_s0', 'picked_three_bowls_pointer'),
        ('negation_original_s0', 'picked_negation_pointer'),
    ]:
        predictions = rows('h1c_pointer_test_b1', pointer=model, restate='rw3')
        equal = sum(r['picked'] == swap[r['id']][key] for r in predictions)
        assert len(predictions) == len(swap) == equal == 1648
        truth('text relation-swap predictions ' + model, 'unchanged', True, f'{equal} of {len(swap)}', predictions)
    for model, control in [('retrained + rewrite', 'retrained'), ('negation + rewrite', 'negation pointer')]:
        new, oldp = h7_ptr(h7_pt(model)), h7_ptr(h7_pt(control))
        assert new['all'] > oldp['all'] and new['neg'] - oldp['neg'] > new['aff'] - oldp['aff']
    ci = json.loads((bowls.V7 / 'intervals_balanced.json').read_bytes())['points']
    for i, (pol, b, d) in enumerate((('X-VLA', XB, XD), ('pi0.5', PB, PD)), 1):
        base, after = h7_cl(b), h7_cl(d)
        before = rows(H7C, arm=d, restate='none')
        assert len(before) == len(base) == len(after) == 1080
        assert all(len(pairs(q, base)) == 1080 for q in (before, after))
        for j, k in enumerate(('succ', 'correct', 'wrong', 'none', 'excl')):
            label = H1CL + ' | ' + pol + ', baseline'
            bold = is_bold('tab:h1', label, j)
            truth(f'tab:h1 bold {label} {k}', str(bold), not bold, 'False', base)
        # Equal paired denominators let us test the inclusive boundary without rounding.
        b0, b1, b2 = [sum(int(r['success']) for r in q) for q in (base, before, after)]
        gain, full = b1 - b0, b2 - b0

        bare = H1CL + ' | ' + pol + ', no restating'
        assert {r['pointer'] for r in before} == {'three_bowls_pointer'} and {r['policy_row'] for r in before} == {
            pol + ', Deixis'
        }
        for j, k in enumerate(('succ', 'correct', 'wrong', 'none', 'excl')):
            T('tab:h1', bare, j, k, lambda: V(h1_cl(before)[k], before))
        for mode, data, label in [('none', before, bare), ('rw3', after, H1CL + ' | ' + pol + ', Deixis')]:
            intervals = placement_interval(data, base)
            intervals['succ'] = boot(pairs(data, base), lambda r: r['state_id'])[:2]
            for k, (lo, hi) in intervals.items():
                ref = ci[pol][mode + ' - baseline'][k]
                assert abs(lo - ref['lo']) < 1e-9 and abs(hi - ref['hi']) < 1e-9
            for j, k in enumerate(('succ', 'correct', 'wrong', 'none', 'excl')):
                want = k in intervals and (intervals[k][0] > 0 or intervals[k][1] < 0)
                bold = is_bold('tab:h1', label, j)
                truth(
                    f'tab:h1 bold {label} {k}',
                    str(bold),
                    bold == want,
                    str(want),
                    data + base,
                    str(intervals.get(k, '')),
                )
    counts = collections.Counter(r['task_key'] for r in {r['state_id']: r for r in after}.values())
    for j, x in enumerate((min(counts.values()), len({r['slot'] for r in after}), len({r['seed'] for r in after}))):
        X('Three bowls state count', j, 'states per layout, slots and seeds', lambda: V(x, after))
    for arm, target in ((XD, 'cookie box'), (PD, 'ramekin')):
        fails = [r for r in rows(C70, arm=arm, variant=notcag) if not int(r['success'])]
        names = collections.Counter(obj(r['task']) for r in fails)
        checked(
            'sec5.1: failures fall on the cookie box and the ramekin, and the two policies fail on different objects (phrase)',
            arm + ' majority on ' + target,
            2 * names[target] > len(fails),
            dict(names),
            fails,
        )


def camera_checks():
    import camera_study

    rr = rows('vlabench_diag_dev_s0', arm=('pi05_fixed_camera', 'pi05_fixed_crop'), seeds=(0,))
    vals = camera_study.readout(rr, supplementary('validation_stream.json'))
    for j, x in enumerate(vals):
        X(
            'pi05_deixis_vlabench crop on validation',
            j,
            ('success difference', 'seed', 'lower percentile', 'upper percentile')[j],
            lambda: V(x, rr),
        )
    info = supplementary('camera_runs.json')
    crop = json.loads((ROOT / 'vlabench/test_80_99/RESULTS_VLB_v3_PHYS_v1.json').read_bytes())['done']
    early = [crop[f'pi05_fixed_crop_s{k}'] for k in K3]
    late = [info['test'][f's{k}'] for k in K3]
    assert all(p['jobs_sha256'] == q['jobs_sha256'] for p, q in zip(early, late))
    assert info['validation']['pi05_fixed_camera']['model_sha256'] == late[0]['model_sha256']
    t = (max(x['time_utc'] for x in early), info['validation_report_utc'], min(x['time_utc'] for x in late))
    x, y = vb('pi05_fixed_crop'), vb('pi05_deixis_vlabench')
    assert (
        len(x) == len(y) == 900
        and {r['second_view'] for r in x} == {'crop'}
        and {r['second_view'] for r in y} == {'cam'}
    )
    checked(
        'VLABench test chronology',
        'close-up tested before the second camera, same seed-zero model as validation',
        t[0] < t[1] < t[2] and vals[0] > 0 and vals[2] > 0,
        t,
        x + y + rr,
    )
    for lab, end, j in [
        ('tab:main', 'pi0.5 | Deixis', 10),
        ('tab:ci', 'VLABench, first grasp', 5),
        ('tab:vlb', 'pi0.5 + Deixis', 0),
    ]:
        (row,) = [r for r in PV['tables'][lab]['rows'] if r['row'].endswith(end)]
        marks = [i for i, c in enumerate(row['latex'].split('&')) if r'$^\dagger$' in c]
        wanted = list(range(j, j + 4)) if lab == 'tab:main' else [j]
        truth(lab + ' pi0.5 VLABench dagger', str(marks), marks == wanted, str(wanted), y)
    for r in PV['tables']['tab:h1']['rows']:
        q = r['row']
        want = False
        truth(
            'tab:h1 dagger ' + q, str(want), (r'$^\dagger$' in r['latex']) == want, str(r'$^\dagger$' in r['latex']), []
        )


def matched_checks():
    d = ROOT / 'data/training/controls/matched_data'
    loads = lambda f: json.loads((d / f).read_bytes())
    amounts = loads('COVERAGE_v3.json')['by_src']
    a, n = [amounts[k]['kept'] for k in ('matched_LAYOUT', 'matched_NEGATION')]
    assert a + n == loads('manifest_counts.json')['n_kept']
    for j, x in enumerate((a + n, a, n)):
        X('Matched data training', j, 'kept trajectories', lambda: V(x, note='matched_data/COVERAGE_v3.json'))
    for k in K3:
        for arm in ('matched_xvla', 'matched_pi05'):
            f = f'{arm}_s{k}/' + ('run_meta.json' if arm == 'matched_xvla' else 'run_info.json')
            meta = loads(f)
            data = meta['args']['data'] if arm == 'matched_xvla' else meta['data_specs']
            weights = {s.split('@')[0].split('/')[-1]: float(s.split('@')[1].split('#')[0]) for s in data}
            share = sum(weights[t] for t in ('matched_LAYOUT', 'matched_NEGATION_neg', 'matched_NEGATION_pos')) / sum(
                weights.values()
            )
            X('Matched data training', 3, f, lambda: V(100 * share, note='normalised training source weights'))

    # Verify reported non-episode quantities against their own records.
    full = json.loads((ROOT / 'data/training/policy/xvla_deixis_s0_run_meta.json').read_bytes())
    for k in K3:
        reduced = json.loads((d.parent / f'interface/xvla_without_tokens_s{k}/run_meta.json').read_bytes())
        diff = full['n_trainable_params'] - reduced['n_trainable_params']
        assert diff == full['groups']['point_module'] - reduced['groups']['point_module']
        X(
            'Additional token parameters',
            0,
            f'full minus no point tokens, seed {k}',
            lambda: V(diff / 1e6, note='parameter counts from the two training configurations'),
        )
    n = json.loads((TBD / 'training/H1_TRAIN_v1_MANIFEST.json').read_bytes())['summary']['n_states_used']
    X(
        'app:h1: three-bowl training scenes added to the three-bowl pointer',
        0,
        'used states',
        lambda: V(n, note='H1_TRAIN_v1_MANIFEST.json'),
    )
    text = (ROOT / 'protocols/vlabench_test_80_99/TEST_PLAN_VLB_v3.txt').read_text(encoding='utf8')
    n = int(re.search(r'"reltrain_scenes": (\d+)', text)[1])
    X(
        'app:frame0: relational training scenes added to the VLABench pointer',
        0,
        'scene count',
        lambda: V(n, note='documentary only, TEST_PLAN_VLB_v3 overlap census'),
    )
    code = (SETTINGS / 'bowl_relations.py').read_text(encoding='utf8')
    margin = float(re.search(r"FAM, MD, MB = 'SIDE', ([\d.]+)", code)[1])
    X(
        'app:h1: direction margin of an instruction (cm)',
        0,
        'SIDE margin',
        lambda: V(100 * margin, note='bowl_relations.py and recomputed target-only geometry'),
    )
    code = (SETTINGS / 'bowl_states.py').read_text(encoding='utf8')
    gap = float(re.search(r'NEAR_OFF, DRIFT, MAX_TRY = \d+, ([\d.]+)', code)[1])
    pos = json.loads(gzip.decompress((bowls.V7 / 'geometry_balanced.json.gz').read_bytes()))
    within = min(p['dmin_official_init_task_m'] for p in pos.values())
    assert len(pos) == 270 and set(pos) == {sid for sid, slot in h7_states()}
    assert all(p['dmin_official_init_task_m'] >= gap for p in pos.values())
    X(
        'Distance from official positions',
        0,
        'generator threshold within each task',
        lambda: V(
            100 * gap,
            note=f'bowl_states.py and geometry_balanced.json.gz, minimum {100 * within:g} cm over {len(pos)} states',
        ),
    )
    for task in {r['task_key'] for r in pos.values()}:
        expected = sorted(
            [sid for sid, q in pos.items() if q['task_key'] == task], key=lambda sid: pos[sid]['init_index']
        )[:10]
        for arm in (XD, PD):
            got = {r['state_id'] for r in h7_cl(arm) if r['task_key'] == task}
            assert got == set(expected)


def additional_checks():
    from parse_relations import restate

    rule = json.loads((bowls.V7 / 'restate_balanced.json').read_bytes())
    texts = [r['instruction'] for r in h7_states().values()]
    checked(
        'Fixed three-bowl rule',
        'all test instructions, text-only restating and preserved negation',
        all(restate(t) == rule[t] for t in texts)
        and all(
            ('not ' in rule[t]) == any(s in t for s in ("not ", "isn't ", "leave the two", "neither")) for t in texts
        ),
        f'{len(texts)} instructions, {len(set(texts))} distinct',
    )

    def keys(rr):
        return {(r['arm'], r['seed'], r['episode_id'], r['env_seed']) for r in rr}

    def matched(*groups):
        ref = keys(groups[0])
        return all(len(g) == len(ref) and keys(g) == ref for g in groups)

    provenance = (ROOT / 'experiments/control_results/prompt_protocol.txt').read_text(encoding='utf8')
    for j, (pol, f, i, h, train) in enumerate(
        [
            ('X-VLA', XD, XK, 'xvla_half_fixed', 'dropout_xvla.py'),
            ('pi0.5', PD, PK, 'pi05_half_fixed', 'dropout_pi05.py'),
        ]
    ):
        trainer = (SETTINGS / train).read_text(encoding='utf8')
        vi, fx, nt = dt_arm(i, 'cf70'), b3rows(i, 'cf70', 'fixed'), b3rows(i, 'cf70', 'neutral')
        assert matched(vi, fx, nt) and len(vi) == 450
        fixed = (
            'pick up the object and place it in the basket',
            'pick up the marked object and place it on the marked target',
        )[j]
        neutral = 'pick up the black bowl and place it on the plate'
        for prompt, rr in [(fixed, fx), (neutral, nt)]:
            assert prompt in provenance and {r['text_to_policy'] for r in rr} == {prompt}
            assert {r['text_to_policy'] for r in b3rows(i, 'neg2', rr[0]['test_prompt'])} == {prompt}
        for k, (rr, name) in enumerate([(vi, 'instruction'), (fx, 'fixed'), (nt, 'neutral')]):
            X('Training prompt CF-Spatial', 3 * j + k, pol + ' ' + name, lambda: rate(rr))
        for rr, name in ((fx, 'fixed'), (nt, 'neutral')):
            checked(
                'Training prompt CF-Spatial',
                pol + ' ' + name + ' reduces success on the same jobs',
                count(rr).value < count(vi).value and all(r['text_to_policy'] != r['instruction'] for r in rr),
                f'{count(vi).value} to {count(rr).value} of {len(rr)}',
                vi + rr,
            )
        u, v = dt_neg2_rows(h), b3rows(h, 'neg2', 'fixed')
        checked(
            'Training prompt comparison design',
            pol + ' half-fixed training, matched arm, seeds and states',
            matched(u, v)
            and len(u) == 324
            and {r['text_to_policy'] for r in v} == {fixed}
            and 'rate=0.5' in trainer
            and '< rate' in trainer
            and 'same checkpoints' in provenance,
            'p=0.5, ' + h + ', paired by seed and state. Checkpoint identity from B3 run records.',
            u + v,
        )
        gain = rate(v).value - rate(u).value
        if j == 0:
            ref = dt_neg2(f).value
            checked(
                'sec5.3: half-fixed prompts on negation',
                'X-VLA both test prompts within 3 points of fixed training and each other',
                max(abs(gain), abs(rate(u).value - ref), abs(rate(v).value - ref)) <= 3,
                f'{rate(u).value:.3f}, {rate(v).value:.3f} vs {ref:.3f}',
                u + v + dt_neg2_rows(f),
            )
        else:
            checked(
                'sec5.3: half-fixed prompts on negation',
                'pi0.5 fixed minus instruction above 20 points',
                gain > float(exp_text('sec5.3: half-fixed prompts on negation', 0)),
                f'{gain:.3f} points',
                u + v,
            )


def language_checks():
    check_training_and_validation()

    code = (CODE / 'xvla/train_xvla.py').read_text(encoding='utf8')
    X(
        'Wrist threshold',
        0,
        'effective cm',
        lambda: 100 * float(re.search(r'k / ep\._kc\) >= ([\d.]+):\s*wrist', code)[1]),
    )
    UB('Pointer sides', 'No individual training queries with side labels.')
    USED.add('Pointer sides')


def seed_checks():
    import pointer_seeds as ps

    d = ps.compute()
    for task, name in [
        ('spatial', 'CF-Spatial, base pointer'),
        ('object', 'CF-Object, base pointer'),
        ('third', 'Negation, third set, negation pointer'),
        ('before', 'Negation, third set, negation pointer before rewording'),
        ('negation', 'Negation, second set, negation pointer before rewording'),
    ]:
        for row, stats in d['table'][task].items():
            groups = ps.runs(task, 'X-VLA' if row == 'On target' else row)
            if task in ('spatial', 'object') and row != 'On target':
                for i, g in enumerate(groups + [sum(groups, [])]):
                    T(
                        'tab:seed',
                        name + ' | Wrong, X-VLA / pi0.5',
                        i,
                        row + ' wrong',
                        lambda: rate(g, 'biased'),
                        k=current.POL.index(row),
                    )
            label = name + ' | ' + row
            for i, value in enumerate(stats['rates']):
                T('tab:seed', label, i, 'pointer ' + str(i + 1), lambda: V(value, groups[i]))
            T(
                'tab:seed',
                label,
                3,
                'mean',
                lambda: V(stats['mean'], sum(groups, []), 'Unrounded rates, equal group sizes.'),
            )
            for i, delta in enumerate(stats.get('changes', [])):
                for k, edge in enumerate(('lower', 'upper')):
                    T(
                        'tab:seed',
                        label,
                        4 + i,
                        'change ' + str(i + 2) + ' vs 1 ' + edge,
                        lambda: V(
                            delta[k + 1],
                            groups[i + 1] + groups[0],
                            'Paired by initial state, three policy seeds together.',
                        ),
                        k=k,
                    )
            if task == 'object' and row != 'On target':
                objects = stats['objects']
                for j in (1, 2):
                    rr = groups[j]
                    for item in ['tomato_sauce'] + (['alphabet_soup'] if j == 2 else []):
                        n = objects[item][j]
                        pt('Seed objects', row + ' pointer ' + str(j + 1) + ' ' + item, 'zero successes', n == 0, n, rr)
                    b = objects['bbq_sauce']
                    X(
                        'Seed objects',
                        0,
                        row + ' pointer ' + str(j + 1) + ' barbecue ratio',
                        lambda: V(b[j] / b[0], groups[0] + rr),
                    )
            if task == 'spatial' and row == 'On target':
                truth(
                    'text all spatial first picks',
                    'every pick correct',
                    all(x == stats['total'] for x in stats['hits']),
                    str(stats['hits']),
                    sum(groups, []),
                )
    table = d['table']['third']
    for pol in current.POL:
        groups = ps.runs('third', pol)
        base = neg3.rows('base', pol, 'base_pointer')
        rates = table[pol]['rates']
        prior = d['table']['before'][pol]['rates']
        # The abstract gives one shared denominator for both rates.
        for anchor, n, a, b in [
            ('Abstract negation swap', None, 1, 2),
            ('Introduction negation swap', 4, 2, 3),
            ('Results pointer mean', 2, 0, 1),
        ]:
            if a:
                denominator = float(exp_text(anchor, b if a == 1 else 1))
                bound = 100 * float(exp_text(anchor, 0)) / denominator
                pt(
                    anchor,
                    pol + ' base, third set',
                    'about ' + str(bound),
                    abs(rate(base).value - bound) <= 50 / denominator,
                    rate(base).value,
                    base,
                )
            target = 100 * float(exp_text(anchor, a)) / float(exp_text(anchor, b))
            width = 50 / float(exp_text(anchor, b))
            if n is not None:
                X(anchor, n, pol + ' pointer count', lambda: V(len(groups), sum(groups, [])))
            pt(
                anchor,
                pol + ' mean on third set',
                'about ' + str(target) + '%',
                abs(table[pol]['mean'] - target) <= width,
                table[pol]['mean'],
                sum(groups, []),
                'Mean of unrounded success rates, third set.',
            )
        k = 'Reworded weakest'
        pt(k, pol, 'above ' + exp_text(k, 0), min(rates) > float(exp_text(k, 0)), min(rates), sum(groups, []))
        X(k, 1, pol + ' before', lambda: V(min(prior), sum(ps.runs('before', pol), [])))
        if pol == 'X-VLA':
            X(k, 2, 'second run loss', lambda: V(prior[1] - rates[1], ps.runs('before', pol)[1] + groups[1]))
            # A miss identifies a state, but the binary flag does not identify the object marked.
            failed = []
            for group in groups:
                misses = {x['task_id'] for x in group if x['first_pick_on_target'] == '0'}
                if not misses:
                    continue
                failed.append(misses)
                for seed in K3:
                    sub = [x for x in group if x['seed'] == str(seed)]
                    missed = [x for x in sub if x['first_pick_on_target'] == '0']
                    assert all('not in the top layer of the wooden cabinet' in x['instruction'] for x in missed)
                    X(
                        'Reworded first frames',
                        0,
                        group[0]['pointer'] + ' misses, seed ' + str(seed),
                        lambda: V(len(missed), sub, 'Misses by task only. The marked object is not recorded.'),
                    )
            assert len(set.union(*failed)) == 1
            X(
                'Cabinet misses',
                0,
                'pointer seeds that miss the cabinet instruction',
                lambda: V(len(failed), sum(groups, [])),
            )
    table = d['table']['negation']
    groups = ps.runs('negation', 'X-VLA')
    X('Seed design', 0, 'additional pointer runs per family', lambda: V(len(groups) - 1, sum(groups[1:], [])))
    X('Seed caption', 0, 'pointer seeds', lambda: V(len(groups), sum(groups, [])))
    X('Seed caption', 1, 'policy seeds', lambda: V(len({r['seed'] for r in groups[0]}), groups[0]))
    X(
        'Seed caption',
        2,
        'central interval level',
        lambda: V(100 * (1 - 2 * 250 / current.N), note='paired state resampling'),
    )
    picks = table['X-VLA']['third_pick']
    named = {t for t, u in picks.items() if u['landmark'] in ('cookies', 'cabinet')}
    for j, val in enumerate([len(named), len(picks)]):
        X('Seed misread', j, 'tasks identified by landmark', lambda: V(val, groups[2]))
    truth(
        'text third pointer errors by landmark',
        'four lowest hit rates are the named tasks',
        max(picks[t]['correct'] / picks[t]['total'] for t in named)
        < min(v['correct'] / v['total'] for t, v in picks.items() if t not in named),
        str({t: (u['correct'], u['total']) for t, u in picks.items()}),
        groups[2],
    )
    q = [r for r in groups[2] if r['task_id'] in named]
    truth(
        'text third pointer on ramekin',
        'majority of picks on the named tasks',
        current.hits(q, 'first_ramekin') > len(q) / 2,
        current.pct(q, 'first_ramekin'),
        q,
    )
    anchor = 'Noun diagnostic'
    src = 'data/pointer_accuracy/noun_queries.csv.gz'
    first, second, third = d['nouns']
    for j, value in enumerate((third['n'], third['before'], third['after'], len(d['nouns']) - 1)):
        X(
            anchor,
            j,
            ['paired queries', 'third plain', 'third akita', 'other pointers'][j],
            lambda: V(value, [dict(_t=src)]),
        )
    for run in [first, second]:
        note = (
            'Paired negated queries. Plain {plain}/{n}, akita {akita}/{n}. Signed change {change:+.9f} points. '
            'Compare magnitude at the printed precision.'
        ).format(**run)
        X(
            anchor,
            4,
            'pointer ' + str(run['pointer']) + ' absolute change (points)',
            lambda: V(abs(run['change']), [dict(_t=src)], note),
        )


def training_evidence():
    path = 'data/training_summary.json'
    z = json.loads((ROOT / path).read_bytes())

    def ev(x, note):
        return V(x, [dict(_t=path)], note)

    for label in ('Multilingual', 'VLABench'):
        T(
            'tab:pointers',
            'block 2 | ' + label,
            1,
            'queries',
            lambda: ev(z['pool_totals'][label], 'Pool totals from the training summary.'),
        )
    ptr, xv, pi = z['pointer'], z['xvla'], z['pi05']
    X('Pointer duration', 0, 'hours from recorded seconds', lambda: ev(ptr['seconds'] / 3600, 'Final logged sec.'))
    T(
        'tab:hparams',
        'Peak memory',
        0,
        'pointer',
        lambda: ev(ptr['peak_allocated_GiB'], 'Peak PyTorch allocation, mem_gb in GiB.'),
    )
    counts = [ptr['parameters']]
    for col, name, runs in [(1, 'X-VLA', xv), (2, 'pi0.5', pi)]:
        assert tuple(r['seed'] for r in runs) == K3
        assert all(
            r['steps'] == ptr['steps'] and 0 < r['step_seconds'] <= r['elapsed_seconds'] <= r['wall_seconds']
            for r in runs
        )
        (count,) = {r['trainable_parameters'] for r in runs}
        counts.append(count)
        peak = max(r['max_alloc_mib'] for r in runs) / 1024
        T(
            'tab:hparams',
            'Peak memory',
            col,
            name,
            lambda: ev(peak, 'Max PyTorch max_alloc_mib across steps and seeds 0-2, divided by 1024.'),
        )
    assert counts[2] == z['checkpoint_parameters']
    for col, (name, anchor, field) in enumerate(
        [
            ('pointer', 'Pointer parameters', 'train_meta n_params'),
            ('X-VLA', 'X-VLA recipe', 'run_meta n_trainable_params, seeds 0-2'),
            ('pi0.5', 'pi0.5 recipe', 'run_end n_trainable_params, seeds 0-2 and checkpoint count'),
        ]
    ):

        def params():
            return ev(counts[col] / 1e9, field)

        T('tab:hparams', 'Trained params', col, name + ' billions', params)
        X(anchor, 0, 'parameter count', params)
    for r in xv:
        X(
            'X-VLA duration',
            0,
            'seed ' + str(r['seed']),
            lambda: ev(r['elapsed_seconds'] / 3600, 'Final metric wall minus run start.'),
        )
    hours = [r['elapsed_seconds'] / 3600 for r in pi]
    for i, value in enumerate([min(hours), max(hours)]):
        X(
            'Policy duration',
            i,
            'observed range, seeds 0-2',
            lambda: ev(value, 'Final elapsed_min in hours, seeds 0-2: ' + str(hours)),
        )
    rates = z['published_rates_from_notes']
    for tag, label in [('3D point', 'pi0.5, fine-tuned > + 3D point++'), ('GAM', 'GAM++')]:
        for i, desc in enumerate(('Plate', 'Goal')):
            T(
                'tab:pointing',
                label,
                i,
                desc,
                lambda: ev(rates[tag][i], 'External result transcribed in comparison notes.'),
            )
    ours = [pro_union(PD, c, 'dev_pi05_updated', 'libero_pro_official_updated') for c in ('spa_swap', 'spa_task_bddl')]
    gap = max(abs(x - y.value) for x, y in zip(rates['3D point'], ours))
    bound = exp_text('PRO comparison', 0)
    pt(
        'PRO comparison',
        'maximum absolute difference, Table 10',
        '<= ' + bound,
        gap <= float(bound),
        gap,
        ours[0].rows + ours[1].rows + [dict(_t=path)],
        'Conditional on externally reported rates.',
    )
    lang = z['language']
    X('Language schedules', 0, 'long schedule', lambda: ev(lang['long_steps'], 'Training progress entry.'))
    X('Short training', 0, 'short schedule', lambda: ev(lang['short_steps'], 'Training completion entry.'))
    # The fraction is documented for the short run. Equal exposure is a design calculation only.
    share = lang['translated_share_short']
    frac = 1 / float(exp_text('Translation share', 0))
    pt(
        'Translation share',
        'short recipe',
        'about ' + str(frac),
        round(share, 1) == frac,
        share,
        path,
        'Short schedule sampling weight.',
    )
    meta = 'data/training/pointer/negation_original_s0_train_meta.json'
    steps = json.loads((ROOT / meta).read_bytes())['args']['steps']
    inferred = lang['long_steps'] * (1 - share)
    pt(
        'Language schedules',
        'English step equivalents',
        'within one scheduled step of ' + str(steps),
        abs(inferred - steps) < 1,
        inferred,
        path + ' + ' + meta,
        'Conditional on the short recipe weight and equal batch size. Realized sample counts unavailable.',
    )
    UB('Language schedules', 'No sample ledger or independent long-run mixture weights.')


def restored_checks(m):
    d = json.loads((ROOT / 'data/supplementary_counts.json').read_bytes())
    source = 'supplementary_counts.json'

    def agg(x):
        return V(x, [dict(_t=source)], 'Summary only. Individual observations unavailable.')

    sides = d['pointer_sides']['counts']
    for i, n in enumerate(sides):
        X('Pointer sides', i, 'server-side count', lambda: agg(100 * n / sum(sides)))
    v = d['validation']
    X(
        'Current validation first grasp',
        0,
        'fixed prompt count',
        lambda: agg(100 * v['relational_first_grasps'] / v['n'][2]),
    )
    rr = rows('vlabench_diag_dev_s0', arm='xvla_prompt_camera', family=CFF)
    assert len(rr) == sum(v['n']) and {int(r['seed']) for r in rr} == {0}
    X(
        'Instruction validation',
        0,
        'paired arms, fixed prompt totals only',
        lambda: V(
            rate(rr).value - 100 * sum(v['success']) / sum(v['n']), rr + [dict(_t=source)], 'Fixed prompt totals only.'
        ),
    )
    UB(
        'Fixed prompt validation',
        'First grasps and success change use reported counts, without individual fixed-prompt outcomes.',
    )
    training_evidence()
    b5 = json.loads((ROOT / 'experiments/control_results/pi05_deixis_vlabench_protocol.json').read_bytes())
    seed, delta, lo, hi = map(float, b5['validation_reference'])
    for i, n in enumerate([delta, seed, lo, hi]):
        X(
            'pi05_deixis_vlabench crop on validation',
            i,
            'additional documentary comparison with the pi05_deixis_vlabench design',
            lambda: V(n, note='pi05_deixis_vlabench protocol only. Separate comparisons use the validation episodes.'),
        )
    for j, pol in enumerate(current.POL):
        arm = (XD, PD)[j]
        for lg in ('zh', 'de'):
            long = m['language'][pol + ' ' + lg + ' multi0']
            short = m['language'][pol + ' ' + lg + ' short']
            if not j:
                pb(
                    'Language doubles',
                    'X-VLA ' + lg,
                    long['rate'] / long['base_rate'],
                    1.7,
                    2.3,
                    rows('language_validation', lang=lg, policy=pol, pointer=('multi0', 'before')),
                )
            diff = long['rate'] - short['rate']
            center = (
                float(exp_text('Language schedules change', 0))
                if lg == 'de'
                else -float(exp_text('Language schedules change', 1))
            )
            pb(
                'Language schedules change',
                pol + ' ' + lg,
                diff,
                center - 2.5,
                center + 2.5,
                rows('language_validation', lang=lg, policy=pol, pointer=('multi0', 'short')),
            )
        a, b = (m['three_bowls'][pol + ' ' + t]['delta'] for t in ('single', 'joined'))
        truth(
            'text relation subgroups ' + pol,
            'larger gain on single relation',
            a[0] > b[0],
            str((a[0], b[0])),
            'three_bowl_closed_loop_test_balanced.csv.gz',
        )
        if j:
            pt(
                'Joined gain',
                'pi0.5',
                'includes zero',
                b[1] <= 0 <= b[2],
                str(b),
                'three_bowl_closed_loop_test_balanced.csv.gz',
            )
        data = h7_cl(arm)
        pb('Three bowls limit', pol, rate(data).value, 0, 27.5, data)

    # The former schedule is still used for the comparison between training durations.
    lang = json.loads((ROOT / 'experiments/language_closed_loop/RESULTS_language.json').read_bytes())
    design = None
    for pol, label in [('x', 'X-VLA'), ('pi', 'pi0.5')]:
        for lg in ('en', 'es', 'zh', 'de'):
            reference = lang['SUMMARY_' + lg.upper() + '_' + pol.upper()]['pooled']
            for p, kind in [('negation_original', 'before'), ('multilingual', 'short')]:
                rr = rows('language_validation', policy=label, lang=lg, pointer=kind)
                ids = {(r['episode_id'], r['seed']) for r in rr}
                if design is None:
                    design = ids
                assert ids == design and len(rr) == len(design) == 1200
                saved = reference[p]
                truth(
                    'supplement: ' + pol + ' ' + lg + ' ' + p + ' pooled success and wrong counts',
                    'matched summary',
                    all(count(rr, f).value == saved[f + '_count'] for f in ('success', 'biased'))
                    and len(rr) == saved['n'],
                    f"{count(rr).value} successes, {count(rr, 'biased').value} wrong in {len(rr)}",
                    rr,
                )
            before, after = [rows('language_validation', policy=label, lang=lg, pointer=p) for p in ('before', 'short')]
            gain, lo, hi, n = fig_boot(after, before, seed=0, n=10000)
            got = dict(d=gain, lo=lo, hi=hi, n_clusters=n, n_boot=10000, n_pairs=len(ids))
            truth(
                'supplement: ' + label + ' ' + lg + ' paired gain and interval',
                'episode recomputation',
                got == reference['gain'],
                f'{gain:+.6f} [{lo:.6f}, {hi:.6f}]',
                before + after,
                'Short training schedule, 600 states, 10000 draws, seed 0.',
            )
    truth(
        'supplement: language policy seeds',
        'three seeds',
        len({s for k, s in design}) == 3,
        len({s for k, s in design}),
        'language_validation.csv.gz',
    )


ABSENT = set()


def missing_table(label, name, col):
    r = next(x for x in PV['tables'][label]['rows'] if x['row'] == name)
    ABSENT.update((label, name, col, i) for i in range(len(r['nums'][col])))


def check_training_and_validation():
    def values(key, seq, src, offset=0):
        for j, v in enumerate(seq):
            X(key, offset + j, src, lambda: V(v, [dict(_t=src)]))

    def absent(key, why):
        USED.add(key)
        UB(key, ' / '.join(PV['text'][key]['values']) + ' | ' + why)

    def meta(name):
        return json.loads((ROOT / name).read_bytes())

    for label, path in [
        ('Base', 'data/training/pointer/base_pointer_s0_train_meta.json'),
        ('Negation', 'data/training/pointer/negation_original_s0_train_meta.json'),
        ('Three-bowl', 'three_bowls/data/training/pointer/three_bowls_s0_train_meta.json'),
    ]:
        T('tab:pointers', 'block 2 | ' + label, 1, 'queries', lambda: V(sum(meta(path)['pools'].values()), note=path))
    m = current.summary()
    seed_checks()
    restored_checks(m)
    lang = m['language']
    frame = m['frames']
    src = 'data/episodes/language_validation.csv.gz'
    acc = 'data/pointer_accuracy/language_pick.csv.gz'
    old = 'data/pointer_accuracy/cf_object_english_pointer.csv'
    item = lang['X-VLA en multi0']
    assert item['seeds'][1] == item['seeds'][2]
    values('Language design', [item['n'], *item['seeds'][:2]], src)
    values('Language level', [100 * (1 - 2 * 250 / current.N)], src)
    for j, pol in enumerate(current.POL):
        for lg in current.LANG:
            row = lang[pol + ' ' + lg + ' multi0']
            key = {'en': 'Language gains en', 'es': 'Language Spanish'}.get(lg, 'Language gains zh de')
            off = j * 3 + (6 if lg == 'de' else 0)
            values(key, row['delta'], src + ' ' + pol + ' ' + lg, off)
            if lg in ('de', 'zh'):
                values(
                    'Language second seed', lang[pol + ' ' + lg + ' multi1']['delta'], src + ' ' + pol + ' ' + lg, off
                )
                checked('Language rises', pol + ' ' + lg, row['delta'][0] > 0, row['delta'][0], src)
            if lg == 'es':
                pt('Language Spanish before', pol, 'majority success', row['base_rate'] > 50, row['base_rate'], src)
        for lg in ('en', 'es', 'de', 'zh'):
            assert lang[pol + ' ' + lg + ' multi0']['seeds'] == item['seeds']
    X(
        'Language frames',
        0,
        'accepted scenes',
        lambda: sum(
            meta('data/training/pointer/negation_pointer_data_negval_negval_w0%d.json' % k)['stats']['ok']
            for k in (1, 2)
        ),
    )
    for ptr in ('multi0', 'multi1'):
        for lg in ('zh', 'de'):
            d = frame[ptr + ' cf ' + lg][0][2] - frame['before cf ' + lg][0][2]
            phrase('Language threshold')
            truth(
                'text Language threshold ' + ptr + ' ' + lg,
                '>= ' + exp_text('Language threshold', 0),
                d >= float(exp_text('Language threshold', 0)),
                d,
                acc,
            )
        for lg in ('en', 'es'):
            x, y = frame[ptr + ' cf ' + lg][0], frame['before cf ' + lg][0]
            truth('text unchanged CF-Spatial ' + ptr + ' ' + lg, 'unchanged', x == y, str((x[2], y[2])), acc)

    def grocery(ptr):
        return prate(pa_rows('cf_object_english_pointer.csv', pointer=ptr, kind='cfo', lang='en'), 'hit').value

    values('Language groceries', [grocery('negation_original')], old)
    values('Language groceries', [frame[p + ' cfo en'][0][2] for p in ('multi0', 'multi1')], acc, 1)
    X(
        'Language seed 1 in results',
        0,
        'largest English CF-Object first-point drop',
        lambda: V(
            grocery('negation_original') - min(frame[p + ' cfo en'][0][2] for p in ('multi0', 'multi1')),
            [dict(_t=acc), dict(_t=old)],
        ),
    )
    for ptr, label in [('multi1', 'ketchup_1'), ('multi1', 'tomato_sauce_1'), ('multi0', 'bbq_sauce_1')]:
        k, n = frame[ptr + ' objects'][label]
        truth('text misses ' + ptr + ' ' + label, 'none correct', k == 0, f'{k}/{n}', acc)
    k, n = frame['multi1 objects']['bbq_sauce_1']
    values('Barbecue sauce', [n - k, n], acc)
    values('Short training', [frame['short cf ' + lg][0][2] for lg in ('zh', 'de')], acc, 1)
    values('Short training', [grocery('multilingual')], old, 3)
    values(
        'Language schedules',
        [meta('data/training/pointer/negation_original_s0_train_meta.json')['args']['steps']],
        'negation training metadata',
        1,
    )
    for j, pol in enumerate(current.POL):
        v = m['spatial'][pol]
        for typ, key in [('single', 'Single relation'), ('joined', 'Joined relations')]:
            v = m['three_bowls'][pol + ' ' + typ]
            src = 'three_bowl_closed_loop_test_balanced.csv.gz'
            if not j:
                values(key, [v['n']], src)
            values(key, v['delta'], src + ' ' + pol, 1 + j * 3)
        a = rows('neg_counts', arm=(XD, PD)[j], pointer='base_pointer')
        h = collections.Counter()
        for x in a:
            h[x['task_id']] += x['success']
        values('Negation tasks', [sum(v == 0 for v in h.values()), len(h)], 'aggregate_counts.json first set ' + pol)
        values('First negation caption', [len(a) * a[0]['cluster_size'] / len(h)], 'aggregate_counts.json ' + pol)
        label = 'negation pointer - base pointer | Negation, third set'
        if 'negation_base' not in m:
            for k in range(4):
                missing_table('tab:ci', label, 4 * j + k)
        else:
            v = m['negation_base'][pol]
            for i, xs in enumerate([[v['delta']], v['seeds'], v['state'], v['task']]):
                for k, x in enumerate(xs):
                    T(
                        'tab:ci',
                        label,
                        4 * j + i,
                        pol + ' ' + str(i) + ' ' + str(k),
                        lambda: V(
                            x,
                            note='negation_third.csv.gz, mean of reworded_seed0, reworded_seed1 and reworded_seed2 versus B',
                        ),
                        k=k,
                    )
            q = neg3.rows('base', pol, 'base_pointer')
            other = [x for x in q if x['task_id'] != 'T9']
            X('Base negation tasks', 0, pol + ' other tasks', lambda: V(ntasks(other), other))
            X('Base negation tasks', 2, pol + ' other episodes', lambda: V(len(other), other))
            X('Base negation tasks', 1 + 2 * j, pol + ' other successes', lambda: count(other))
    both = sum([neg3.rows('base', pol, 'base_pointer') for pol in current.POL], [])
    X('Cabinet successes', 0, 'on cabinet', lambda: count([x for x in both if x['task_id'] == 'T9']))
    X('Cabinet successes', 1, 'all tasks', lambda: count(both))
    for seed in range(3):
        name = f'data/training/pointer/negation_reworded_s{seed}/negation_augmentation_TRAIN_DATA.json'
        X(
            'Rewording probability',
            0,
            'configured probability',
            lambda: V(json.loads((ROOT / name).read_bytes())['aug_p'] * 100, [dict(_t=name)]),
        )
    UB(
        'Reworded first frames',
        'Episode flags identify every missed state. They do not identify the object under a missed point.',
    )
    X(
        'Negation generation',
        0,
        'settling steps',
        lambda: V(
            int(
                re.search(
                    r'N_KEEP, MAX_SEEDS, N_WAIT = .*?, (\d+)\n', (SETTINGS / 'negation_states.py').read_text()
                ).group(1)
            ),
            note='settings/negation_states.py',
        ),
    )
    assert all(k in m for k in ('negation_base', 'negation', 'instruction'))
    pick = current.read('pointer_accuracy/negation_seed_pick.csv.gz')
    current.keyed(pick, ('task_id', 'initial_state'))
    assert {(x['task_id'], x['initial_state']) for x in pick} == {
        (x['task_id'], x['initial_state']) for x in rows(NEG2, arm=XD)
    }
    tasks = {x['task_id'] for x in pick}
    wrong = {x['task_id'] for x in pick if x['excluded_bowl'] == '1'}
    assert all(int(x['second_hit']) + int(x['excluded_bowl']) == 1 for x in pick)
    sub = [x for x in pick if x['task_id'] == 'T2']
    assert len(wrong) <= len(tasks)
    values('Negation seed errors', [current.hits(sub, 'excluded_bowl'), len(sub)], 'negation_seed_pick.csv.gz')
    neg = dt_neg2_rows('pi05_half_fixed')
    fixed = b3rows('pi05_half_fixed', 'neg2', 'fixed')
    d = 1 - rate(neg).value / rate(fixed).value
    pt('Half fixed introduction', 'pi0.5 success loss', 'more than a quarter', d > 1 / 4, d, neg + fixed)

    X(
        'Earlier relational pointer',
        0,
        'earlier camera setup',
        lambda: P(
            'vlabench_cf_dev', 'correct_first_grasp', arm='xvla_pointer', pointer='vlabench_initial', family='CF-REL'
        ),
    )
    X(
        'Instruction validation',
        1,
        'instruction arm',
        lambda: V(int(rows('vlabench_diag_dev_s0', arm='xvla_prompt_camera')[0]['seed'])),
    )
    for i, fam in enumerate(['CF-NEG', 'CF-ID', 'CF-REL', 'ID']):
        X('Instruction test', 4 * i, 'fixed prompt ' + fam, lambda: rate(vb('xvla_deixis_vlabench', (fam,))))
    X(
        'Grasp failures',
        1,
        'fixed prompt',
        lambda: V(
            100
            * sum(not x['first_stable_grasp'] for x in vb('xvla_deixis_vlabench'))
            / len(vb('xvla_deixis_vlabench')),
            vb('xvla_deixis_vlabench'),
        ),
    )
    if 'instruction' in m:
        z = m['instruction']
        src = 'instruction_vlabench.csv.gz + vlabench_cf_test_80_99.csv.gz'
        for i, fam in enumerate(['CF-NEG', 'CF-ID', 'CF-REL', 'ID']):
            values('Instruction test', [z[fam]['after'], *z[fam]['delta'][1:]], src + ' ' + fam, 4 * i + 1)
        values('Instruction test', z['all_cf']['delta'], src, 16)
        values('Grasp failures', [z['all_cf']['no_grasp'][0]], src)
        values('Instruction seeds', [len({r['seed'] for r in rows('instruction_vlabench')})], src)
    else:
        absent('Instruction seeds', 'Missing instruction-prompt test episodes.')
        UB('Instruction test and Grasp failures', 'Only the fixed-prompt arm is available.')


def destination_checks():
    '''Check the destination clause, not mentions of landmarks in the pick clause.'''
    jobs = [dict(job, _t='experiments/negation_third/jobs.json') for job in neg3.jsonfile(neg3.EXP / 'jobs.json')]
    pro = rows('libero_pro_official_updated', seeds=None, where=lambda x: 40 <= int(x['initial_state']) <= 49)
    for name, data, size in [
        ('CF-Spatial', rows('test_cf_spatial_70_79'), 150),
        ('Original Spatial', rows('original_instructions_test_70_79'), 150),
        ('CF-Object', rows('test_cf_object_resampled'), 150),
        ('Negation 1', rows('data_matched_xvla_baseline', set='negation_first'), 108),
        ('Negation 2', rows('test_negation_second'), 108),
        ('Negation 3', jobs, 108),
        ('Paired negation', rows('paired_negation'), 360),
        ('PRO moved plate', [x for x in pro if x['cell'] == 'spa_swap'], 100),
        ('PRO changed goal', [x for x in pro if x['cell'] == 'spa_task_bddl'], 100),
        ('Three bowls expanded', rows('three_bowl_states_test_expanded'), 2188),
        ('Three bowls balanced', rows('three_bowl_states_test_balanced'), 1080),
    ]:
        # Pool repetitions of the same job over arms and seeds, keeping different slots.
        texts = collections.defaultdict(set)
        for row in data:
            key = (row['state_id'], row['slot']) if 'slot' in row else row.get('episode_id', row.get('id'))
            texts[key].add(row['instruction'].lower().rstrip(' .'))
        end = 'in the basket' if name == 'CF-Object' else 'on the plate'
        hits = sum(len(t) == 1 and next(iter(t)).endswith('place it ' + end) for t in texts.values())
        pt(
            'LIBERO destinations',
            name,
            end,
            hits == len(texts) == size,
            f'{hits}/{len(texts)} jobs',
            data,
            'One instruction per job across repetitions.',
        )


def approach_check():
    '''Trace the configured approach path from the frame origin to the offset.'''
    policy = ROOT / 'data/training/policy'
    cfg = json.loads((policy / 'xvla_absolute_actions_s0_u1_config.json').read_bytes())
    train = (CODE / 'xvla/train_xvla.py').read_text(encoding='utf8')
    frame = (CODE / 'xvla/reference_frame.py').read_text(encoding='utf8')
    sample = train.split('def make_sample(', 1)[1].split('if a.u9_p', 1)[0]
    steps = [
        'o = U.origin(uv, closed, cfg, ep.M, z0k)',
        'prop, act = U.to_frame(prop, act, o)',
        "a.warp_mode == 'u8' and train and not closed",
        'u = prop[:2].astype(np.float64)',
        'nu = float(np.linalg.norm(u))',
        'delta = (u / nu * r)',
        'U.approach_warp(prop, act, k, ep._kc, delta)',
    ]
    offsets = [sample.find(s) for s in steps]
    ok = (
        cfg['u1']
        and cfg['act_frame'] == 'abs'
        and cfg['warp_mode'] == 'u8'
        and cfg['warp_p'] > 0
        and "if cfg['act_frame'] == 'abs' or grip_closed: return np.zeros(3)" in ' '.join(frame.split())
        and 'prop[:3] -= o' in frame
        and 'prop[:2] += delta * w(k)' in frame
        and 'act[i, :2] += delta * w(k + 1 + i)' in frame
        and offsets[0] >= 0
        and offsets == sorted(offsets)
    )
    pt(
        'Robot-frame approach',
        'approach displacement direction',
        'absolute origin to end effector',
        ok,
        f"o=(0,0,0), p={cfg['warp_p']}, max radius={cfg['warp_rmax']} m",
        'data/training/policy/xvla_absolute_actions_s0_u1_config.json, xvla/train_xvla.py, xvla/reference_frame.py',
        'The code checks the coordinate origin. The physical base pose in the simulator is not established here.',
    )


def main():
    from locations import options as a

    for f in (
        tab_main,
        new_tests,
        peek_checks,
        tab_fixes,
        tab_robust,
        tab_dropout,
        tab_ablate,
        tab_sets,
        tab_ci,
        tab_e1,
        tab_pointing,
        tab_vlb,
        tab_lang,
        tab_h1,
        figures,
        current_tables,
        check_text,
        check_appendix,
        additional_checks,
        language_checks,
        destination_checks,
        approach_check,
    ):
        print(f.__name__, flush=True)
        f()
    for label, row, col, k in sorted(ABSENT):
        cell = next(r for r in PV['tables'][label]['rows'] if r['row'] == row)
        UB(label + ' ' + row + ' col ' + str(col + 1) + ' #' + str(k + 1), cell['nums'][col][k] + ' | missing source')
    for row in RES:
        key, src = row['key'], row['sources']
        if 'earlier_evaluations.json' in src:
            scope = 'aggregates' if 'seed totals' in row['note'].lower() else 'documentary'
        elif 'negated_training_relations.json' in src:
            scope = 'aggregates'
        elif 'Noun diagnostic' in key:
            scope = 'observations'
        elif (
            'External result' in row['note']
            or 'pi05_deixis_vlabench protocol only' in row['note']
            or 'Conditional on externally' in row['note']
        ):
            scope = 'documentary'
        elif 'training_summary.json' in src:
            scope = 'metadata' if 'parameter' in key or 'billions' in key else 'summaries'
        elif (
            re.search(
                'neg_counts|pro_counts|language_counts|gate_counts|aggregate_counts|supplementary_counts',
                src + ' ' + row['note'],
            )
            or key.startswith('fig:edits | a ')
            or ('PRO-spatial' in key and key.startswith('fig:outcomes | b X-VLA'))
        ):
            scope = 'aggregates'
        elif key.startswith(('tab:hparams', 'tab:pointers')) or ('text ' in key and not src and row['note']):
            scope = 'configuration'
        elif key.startswith(('tab:', 'fig:')) and (' row ' in key or key.startswith('fig:')):
            scope = 'observations'
        elif key.startswith('text ') and re.fullmatch(r'[+\d.\-e]+', str(row['paper'])) and src and '#' in key:
            scope = 'observations'
        else:
            scope = 'additional'
        row['scope'] = scope
    auxiliary = [r for r in RES if r['key'].startswith('supplement:')]
    out = [row for row in RES if not row['key'].startswith('supplement:')]
    failed = [row for row in RES if row['status'] != 'OK']
    for row in failed:
        print(row)
    for label, tab in PV['tables'].items():
        print(label, sum(len(ns) for row in tab['rows'] for ns in row['nums']), 'numbers')
    unused = sorted(k for k in PV['text'] if k not in USED and not any(f'"{k}' in u for u, _ in UNBACKED))
    if unused or uncovered():
        print("Missing comparisons", unused, uncovered())
    print("Evidence", dict(collections.Counter(r["scope"] for r in out)))
    print(f"{len(out)} paper comparisons, {len(auxiliary)} additional checks, {len(failed)} mismatches")
    if a.csv:
        with open(a.csv, 'w', newline='', encoding='utf-8') as fo:
            wr = csv.DictWriter(fo, fieldnames=['key', 'paper', 'value', 'status', 'sources', 'note', 'scope'])
            wr.writeheader()
            wr.writerows(out)
    return int(bool(failed or unused or uncovered()))
