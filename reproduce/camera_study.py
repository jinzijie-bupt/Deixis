from pathlib import Path
import csv, gzip, json, sys


def camera(rows):
    idx = {}
    for a in ('pi05_fixed_camera', 'pi05_fixed_crop'):
        data = [r for r in rows if r['arm'] == a]
        idx[a] = {r['episode_id']: r for r in data}
        assert len(idx[a]) == len(data) == 800
        assert all(
            r['status'] == 'complete'
            and r['seed'] == '0'
            and r['second_view'] == ('cam' if a == 'pi05_fixed_camera' else 'crop')
            for r in data
        )
    a, b = idx.values()
    assert a.keys() == b.keys()
    for uid in a:
        assert all(a[uid][k] == b[uid][k] for k in ('family', 'primitive', 'k', 'target', 'favoured')), uid
    ids = sorted(a, key=lambda i: (a[i]['family'], a[i]['primitive'], int(a[i]['k'])))
    cf = [i for i in ids if a[i]['family'] != 'ID']
    assert len(cf) == 600
    return a, b, ids, cf


def subsets(a, ids, cf):
    yield [i for i in ids if i not in set(cf)]
    yield cf
    for kind in ('CF-ID', 'CF-NEG', 'CF-REL'):
        yield [i for i in cf if a[i]['family'] == kind]
    yield [i for i in cf if a[i]['favoured'] and a[i]['target'] != a[i]['favoured']]
    for t in sorted({r['primitive'] for r in a.values()}):
        for orig in (True, False):
            yield [i for i in ids if a[i]['primitive'] == t and (a[i]['family'] == 'ID') == orig]


def difference(a, b, cf):
    return [int(a[i]['success']) - int(b[i]['success']) for i in cf]


def readout(rr, meta):
    import np_pcg64 as pcg

    a, b, ids, cf = camera(rr)
    sizes = list(map(len, subsets(a, ids, cf)))
    rng = pcg.Generator(0)
    # Advance PCG64 by repeated squaring, including the rejected bounded draws.
    step = meta['draw_offset']
    assert step * 2 + meta['buffered'] == (sum(sizes) * 4 + sizes[0]) * 10000 + meta['rejected']
    m, c = pcg.PCG_MULT, rng.inc
    while step:
        if step & 1:
            rng.state = (rng.state * m + c) & pcg.M128
        c = (m + 1) * c & pcg.M128
        m = m * m & pcg.M128
        step >>= 1
    if meta['buffered']:
        rng.next32()
    assert rng.state == meta['state']
    d = difference(a, b, cf)
    draws = sorted(sum(d[rng._bounded(600)] for _ in range(600)) for _ in range(10000))

    def pct(p):
        x = p * 9999
        j = int(x)
        return 100 * round((draws[j] + (x - j) * (draws[j + 1] - draws[j])) / 600, 4)

    return (100 * sum(d) / 600, int(a[cf[0]]['seed']), pct(0.025), pct(0.975))


def recompute(root):
    import numpy as np

    sub = root / 'experiments/additional_results'
    with gzip.open(root / 'data/episodes/vlabench_diag_dev_s0.csv.gz', 'rt', encoding='utf8') as f:
        rr = list(csv.DictReader(f))
    a, b, ids, cf = camera(rr)
    sizes = list(map(len, subsets(a, ids, cf)))
    rng = np.random.default_rng(0)
    prior = (
        sizes * 4 + sizes[:1]
    )  # C_xvla_deixis_vlabench, camera_reference, xvla_prompt_camera, pi05_prompt_camera, then pi05_fixed_camera on original instructions
    for n in prior:
        for _ in range(10):
            rng.integers(0, n, size=(1000, n))
    bit = rng.bit_generator.state
    used = sum(prior) * 10000
    for rejected in range(1000):
        off, buf = divmod(used + rejected, 2)
        check = np.random.default_rng(0)
        check.bit_generator.advance(off)
        if buf:
            check.integers(0, 600)
        cur = check.bit_generator.state
        if cur['state'] == bit['state'] and cur['has_uint32'] == bit['has_uint32']:
            break
    else:
        raise AssertionError('stream offset')
    meta = dict(draw_offset=off, buffered=buf, rejected=rejected, state=bit['state']['state'])
    d = np.array(difference(a, b, cf), float)
    draws = np.concatenate([d[rng.integers(0, len(d), size=(1000, len(d)))].mean(1) for _ in range(10)])
    result = [round(float(x), 4) for x in (d.mean(), *np.percentile(draws, [2.5, 97.5]))]
    return meta, result, (sum(int(a[i]['success']) for i in cf), sum(int(b[i]['success']) for i in cf))
