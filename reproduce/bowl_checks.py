import locations
import collections
import gzip
import json
from pathlib import Path

ROOT = locations.ROOT
V7 = ROOT / 'three_bowls/balanced'
HISTORY = ROOT / 'experiments/additional_results'
SLOTS = {'R1', 'R1p', 'notR2', 'notR2p'}


def geometry(version):
    folder = V7 if version == 'balanced' else HISTORY
    return json.loads(gzip.decompress((folder / f'geometry_{version}.json.gz').read_bytes()))


def joined(states, rules):
    def key(r):
        return r['state_id'], r['slot']

    picks = {key(r): r for r in rules}
    assert len(picks) == len(rules) == len(states) == 1080
    result = {}
    for r in states:
        q = picks[key(r)]
        assert r['pick_S3'] == q['pick_S3'] and key(r) not in result
        result[key(r)] = {**q, **r}
    return result


def lookup(rows, version, fold='task_key', axis=0, decisions=None):
    """Hold out all states of each layout. The optional state fold is a sensitivity check."""
    pos = geometry(version)
    ranks = {s: sorted(p['bowl_uv_proj'], key=lambda b: (p['bowl_uv_proj'][b][axis], b)) for s, p in pos.items()}
    counts = collections.defaultdict(collections.Counter)
    held = collections.defaultdict(collections.Counter)
    queries = []
    assert len(rows) == len(pos) * 4 and set(pos) == {r['state_id'] for r in rows}
    assert len({(r['state_id'], r['slot']) for r in rows if r['slot'] in SLOTS}) == len(rows)
    for r in rows:
        s = r['state_id']
        assert pos[s]['task_key'] == r['task_key'] and len(ranks[s]) == 3
        rank = ranks[s].index(r['target'])
        rel, landmarks, sign = r['combo'].split('|')
        assert rel == r['rel'] and sign == ('neg' if r['polarity'] == 'neg' else 'pos')
        keys = ((rel, landmarks, r['polarity']), (rel, r['polarity']))
        for k in keys:
            counts[k][rank] += 1
            held[r[fold], k][rank] += 1
        queries.append((keys, r[fold], rank, r['polarity']))
    hits = negative = unseen = 0
    for row, (keys, f, y, pol) in zip(rows, queries):
        for k in keys:
            c = counts[k] - held[f, k]
            if c:
                pred = max(range(3), key=lambda x: (c[x], -x))
                break
            if k == keys[0]:
                unseen += 1
        else:
            pred = 1
        if decisions is not None:
            decisions[row['state_id'], row['slot']] = pred == y
        hits += pred == y
        negative += pred == y and pol == 'neg'
    nneg = sum(r['polarity'] == 'neg' for r in rows)
    return dict(
        states=len(pos),
        n=len(rows),
        hits=hits,
        unseen=unseen,
        percent=100 * hits / len(rows),
        neg_hits=negative,
        neg_percent=100 * negative / nneg,
    )


def validate(st, ptr, episodes):
    pos = geometry('balanced')
    by_layout = collections.defaultdict(list)
    for sid, p in pos.items():
        by_layout[p['task_key']].append((p['init_index'], sid))
    assert len(pos) == 270 and len(by_layout) == 9
    assert [len(by_layout[t]) for t in sorted(by_layout)] == [26, 25, 31, 22, 26, 35, 31, 36, 38]
    subset = {s for a in by_layout.values() for _, s in sorted(a)[:10]}
    assert len(subset) == 90
    assert st.keys() == {(s, k) for s in pos for k in SLOTS}
    assert len({r['id'] for r in st.values()}) == len(st)
    solvers = set(json.loads((HISTORY / 'bowls_protocol.json').read_bytes())['solvers'])
    assert len(solvers) == 25
    for (sid, k), r in st.items():
        assert int(r['init_index']) == pos[sid]['init_index'] and r['task_key'] == pos[sid]['task_key']
        assert (sid in subset) == (r['in_loop'] == '1')
        assert {k[5:] for k in r if k.startswith('pick_')} == solvers
        assert (r['polarity'] == 'neg') == k.startswith('not')
        if k.endswith('p'):
            q = st[sid, k[:-1]]
            assert q['rel'] == r['rel'] and q['target'] != r['target'] and q['combo'] != r['combo']
    seen = collections.Counter()
    for r in ptr:
        key = r['state_id'], r['slot']
        meta = st[key]
        assert r['id'] == meta['id'] and r['target'] == meta['target']
        assert int(r['correct']) == (r['picked'] == meta['target'])
        seen[r['pointer'], r['restate'], key] += 1
    assert set(seen) == {
        (m, t, k) for m in ('three_bowls_s0', 'negation_excluded_pairs_s0') for t in ('none', 'rw3') for k in st
    }
    assert len(ptr) == len(seen) == 4320
    arms = {'xvla_finetuned': 'X-VLA', 'pi05_finetuned': 'pi0.5', 'xvla_deixis': 'X-VLA', 'pi05_deixis': 'pi0.5'}
    modes = {a: ([''] if a in ('xvla_finetuned', 'pi05_finetuned') else ['none', 'rw3']) for a in arms}
    seen = set()
    for r in episodes:
        k = r['state_id'], r['slot']
        meta = st[k]
        m, a = r['restate'], r['arm']
        assert r['episode_id'] == meta['id'] and r['referent'] == meta['target']
        assert all(
            meta[f] == r[f] for f in ('instruction', 'task_key', 'excluded', 'polarity', 'neg_template', 'rel_kind')
        )
        assert r['pointer'] == {'': 'none', 'none': 'three_bowls_pointer', 'rw3': 'three_bowls_rewritten'}[m]
        assert r['policy_row'] == arms[a] + (', Deixis' if m else ', baseline')
        placed = set(filter(None, r['placed'].split(';')))
        others = set(r['distractors'].split(';'))
        assert len(others) == 2 and others == set(pos[k[0]]['bowl_uv_proj']) - {meta['target']}
        assert len(placed) == int(r['n_placed']) and int(r['success']) == (meta['target'] in placed)
        assert int(r['biased']) == bool(others & placed)
        if m:
            assert int(r['first_pick_hit']) == (r['first_pick_bowl'] == meta['target'])
        seen.add((a, m, r['seed'], k))
    expected = {(a, m, str(seed), k) for a in arms for m in modes[a] for seed in range(3) for k in st if k[0] in subset}
    assert seen == expected and len(episodes) == len(seen) == 6480
    for flag in json.loads((V7 / 'run_flags_balanced.json').read_bytes()):
        (row,) = [r for r in episodes if r['episode_id'] == flag['id'] and r['source_run'] == flag['run']]
        assert int(row['steps']) == flag['max_steps'] and int(row['success']) == flag['success']
    return len(subset), len(seen)
