import hashlib, json, re
import os
from pathlib import Path
import numpy as np


SP = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.')) / 'spatial'))
NA = SP / 'pointers' / 'negation_augmentation'
WORDING = Path(os.environ['DEIXIS_WORDING'])
if (
    hashlib.sha256(WORDING.read_bytes()).hexdigest()
    != '82f452caa64d169e38cabfdd6ad119475064290cd58e1aa57f79791aac0ce8c9'
):
    raise ValueError('Wording digest differs from the recorded training input')
W = json.loads(WORDING.read_text(encoding='utf8'))
NEG_BUCKETS = ('neg_pick', 'neg_contrast', 'neg_place')
RELS = sorted(W['relation'], key=len, reverse=True)
PAT = re.compile(
    r'^pick up the (?P<n>black bowl)(?P<that> that is| which is)? (?P<neg>not )?(?P<rel>'
    + '|'.join(map(re.escape, RELS))
    + r') the (?P<anc>.+?) (?P<pc>and place it on|and put it in) the (?P<dst>plate|tray)$'
)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rng_for(*key):
    return np.random.default_rng(int(hashlib.sha256(':'.join(map(str, key)).encode()).hexdigest()[:16], 16))


def parse(t):
    m = PAT.match(t)
    assert m, ('unparsed', t)
    d = m.groupdict()
    d['anchors'] = d['anc'].split(' and the ') if d['rel'] == 'between' else [d['anc']]
    for a in d['anchors'] + [d['dst']]:
        assert a in W['anchor'], ('unknown anchor', a, t)
    head = f"pick up the {d['n']}{d['that'] or ''} {d['neg'] or ''}{d['rel']} the "
    assert head + ' and the '.join(d['anchors']) + f" {d['pc']} the {d['dst']}" == t
    return d


def two_member(alt):
    return alt is not None and str(alt) not in ('', 'None')


def rewrite(t, alt, split, R):

    d = parse(t)
    pick = lambda L: L[int(R.integers(len(L)))]
    neg = bool(d['neg'])
    verb = pick(W['verb'][split])
    noun = pick(W['noun'][split])
    anc = [pick(W['anchor'][a][split]) for a in d['anchors']]
    tail = ' and the '.join(anc)
    if neg:
        F = W['negation_frame'][split]
        frames = [k for k in F if two_member(alt) or k not in W['negation_frame_needs_two_member_group']]
        if d['rel'] == 'next to':
            frames.append('distance')
        fr = pick(frames)
    else:
        F = W['positive_frame'][split]
        fr = pick(list(F))
    if fr == 'distance':
        rel = pick(W['distance_relation_negated_next_to_only'][split])
        tmpl = 'the {n} that is {R}' if R.random() < 0.5 else 'the {n} {R}'
    else:
        rel = pick(W['relation'][d['rel']][split])
        tmpl = F[fr]
    head = tmpl.format(n=noun, R=f'{rel} the {tail}')
    pc = pick(W['place_clause_on_plate' if d['dst'] == 'plate' else 'place_clause_in_tray'][split])
    dst = pick(W['anchor'][d['dst']][split])
    out = f'{verb} {head} {pc} the {dst}'
    return out, dict(
        anchors=d['anchors'],
        rel=d['rel'],
        neg=neg,
        frame=fr if neg else 'positive_' + fr,
        rel_variant=rel,
        anchor_variants=anc,
        verb=verb,
        noun=noun,
    )


FRAME_MARKERS = {
    'train': ("that isn't", "that's not", 'other than the one', "that's"),
    'val': ('except the one', 'apart from the one', 'whichever', 'which is'),
}
NOT_AFTER = {'which is': r'(?! not)'}


def pattern(phrases_):
    return (
        r'(?<![\w-])('
        + '|'.join(re.escape(p) + NOT_AFTER.get(p, '') for p in sorted(phrases_, key=len, reverse=True))
        + r')(?![\w-])'
    )


def phrases(split):

    S = set()
    for g in ('anchor', 'relation'):
        for v in W[g].values():
            S.update(v[split])
    S.update(W['distance_relation_negated_next_to_only'][split])
    S.update(W['verb'][split])
    S.update(W['place_clause_on_plate'][split])
    S.update(W['place_clause_in_tray'][split])
    S.update(W['noun'][split])
    S.update(FRAME_MARKERS[split])
    return S


def found(phrase, text):
    return re.search(pattern([phrase]), text) is not None
