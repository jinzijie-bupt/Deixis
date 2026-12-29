import json, sys
from pathlib import Path


def measurements(folder):
    sys.path.insert(0, str(Path(folder).resolve()))
    import figure_data as D, figure_outcomes as V, figure_edits as E

    records = []

    def put(panel, key, x, places=1, label=True):
        records.append(dict(fig='fig:' + panel, key=key, printed=f'{float(x):.{places}f}', label=label))

    def p(kn):
        return 100 * kn[0] / kn[1]

    def r1(v):
        return round(v + 1e-9, 1)

    tasks = V.cf_by_task()
    for pol, tt in tasks.items():
        for role in ('base', 'deixis'):
            for t in tt:
                put('outcomes', f'a {pol} {role} task {t["layout"]}', p(t[role]), label=False)
            for o, oname in D.OBJ:
                sub = [t[role] for t in tt if t['object'] == o]
                assert len(sub) == 5
                put('outcomes', f'a {pol} {role} {oname}', p(tuple(map(sum, zip(*sub)))))
    for (st, pol), r in V.ci_rows().items():
        put('outcomes', f'b {pol} {st}', V.r1(r['d']))
        for stat in ('seeds', 'states', 'tasks'):
            for i, x in enumerate(r[stat]):
                put('outcomes', f'b {pol} {st} {stat} {i}', V.r1(x), label=False)
    kinds, completion = V.vlb_outcomes4()
    for pol, groups in kinds.items():
        for role in ('base', 'deixis'):
            put('outcomes', f'c {pol} {role} completion', p(completion[pol][role]))
            for kind, g in groups.items():
                for f in ('instructed', 'done', 'other', 'none'):
                    put('outcomes', f'c {pol} {role} {kind} {f}', 100 * g[role][f] / 300, label=f == 'instructed')
    for pol in ('baseline', 'deixis'):
        for cond in ('original', 'counterfactual'):
            q = D.rows("illustration", policy=pol, condition=cond, seeds=None)
            field = 'success'
            put('teaser', f'{pol} {cond} outcomes', sum(int(r[field]) for r in q), 0)
            put('teaser', f'{pol} {cond} rollouts', len(q), 0)
    NEG = E.paired_negation()
    LG = E.translation()
    tasks, ids = D.negation_tasks()
    for pol, rr in tasks.items():
        for key, (_, n) in zip(ids, rr):
            put('edits', f'a {pol} {key}', 100 * n / 36, 0)
        put('edits', f'a {pol} all', 100 * sum(x[1] for x in rr) / 324, 0)
    for pol, roles in NEG.items():
        for role, cells in roles.items():
            for v, kn in cells.items():
                if v == 'same' and role == 'instr':
                    continue
                put('edits', f'b {pol} {role} {v}', p(kn), 0)
    for mode in ('pointer', 'X-VLA', 'pi0.5'):
        for lg, _ in E.LANGS:
            for role in ('before', 'after'):
                rate = p(LG[mode][lg][role])
                put('edits', f'c {mode} {lg} {role}', r1(rate), 0 if rate == 100 else 1)
    for arm, conds in D.conflict().items():
        for cond, c in conds.items():
            for f in ('points',) if cond == 'agree' else ('points', 'words', 'neither'):
                show = cond != 'agree' and (f == 'points' or (f == 'words' and arm == D.PK and cond == 'mirror'))
                put('trade', f'a {arm} {cond} {f}', 100 * c[f] / c['n'], 0 if show else 1, label=show)
    noise, para = V.robust()
    for pol, row in noise.items():
        for k in ('sigma0', 'px4', 'px8', 'rerun'):
            put('robust', f'a {pol} {k}', V.r1(row[k]), label=k != 'rerun')
    low = min(c[0] for row, rr in para.items() if row.endswith('Deixis') for c in rr)
    for row, rr in para.items():
        for i, c in enumerate(rr):
            put('robust', f'b {row} {i}', c[0], 0, label=row.endswith('Deixis') and c[0] == low)
    assert len({(r['fig'], r['key']) for r in records}) == len(records)
    return records


if __name__ == '__main__':
    vals = measurements(sys.argv[1])
    Path(sys.argv[2]).write_bytes((json.dumps(dict(n=len(vals), values=vals), indent=1) + '\n').encode())
    print(len(vals), 'figure values')
