import hashlib, json, re, sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent / 'paper'
FIGSRC = PAPER / 'figures' / 'src'
METHOD = re.search(r'\\newcommand\{\\method\}\{([^}]*)\}', (PAPER / 'main.tex').read_text(encoding='utf-8')).group(1)
FILES = sorted((PAPER / 'sections').glob('*.tex'))
NUM = re.compile(r'(?<![\w^])-?\d+(?:\.\d+)?')


def clean(s):
    s = s.replace(r'$^\dagger$', '')
    s = re.sub(r'(?<!\\)%.*', '', s)
    for a, b in (
        (r'\method{}', METHOD),
        (r'\pizf{}', 'pi0.5'),
        (r'\ldots{}', '...'),
        ('~', ' '),
        (r'\%', '%'),
        (r'\,', ' '),
        (r'$\times$', 'x'),
        (r'\times', 'x'),
        (r'\quad', ' '),
    ):
        s = s.replace(a, b)
    s = re.sub(
        r'\$\^\{?\\?(ast|dagger|ddagger|S)\}?\$',
        lambda m: {'ast': '*', 'dagger': '+', 'ddagger': '++', 'S': '§'}[m.group(1)],
        s,
    )
    s = re.sub(r'\$\^\{?([a-z])\}?\$', r'^\1', s)
    for _ in range(2):
        s = re.sub(r'\\(textbf|textit|emph|underline)\{([^{}]*)\}', r'\2', s)
    s = re.sub(r'\$([^$]*)\$', r'\1', s)
    s = s.replace('\\', '').replace('{', '').replace('}', '')
    return re.sub(r'\s+', ' ', s).strip()


def nums(cell):
    if re.fullmatch(r'after, seed \d+', cell):
        return []
    cell = re.sub(r'(?<=\d),(?=\d{3}\b)', '', cell)
    cell = re.sub(r'^multirow\d+\*', '', cell)
    if re.fullmatch(r'\d+e-\d+', cell):
        return [cell]
    c = re.sub(r'\^[a-z]|\*|\++|§', '', cell).replace('--', ' -- ')
    c = re.sub(r'(\d)\s*--\s*(\d)', r'\1 \2', c)  # intervals "41.3--54.4"
    return NUM.findall(c)


def tables(text, fname):
    out = {}
    for m in re.finditer(r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}', text, re.S):
        blk = m.group(1)
        lab = re.search(r'\\label\{([^}]*)\}', blk)
        tabs = re.findall(r'\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}', blk, re.S)
        if not lab or not tabs:
            continue
        rows, heads = [], []
        for ti, body in enumerate(tabs):
            head, _, rest = body.partition('\\midrule')
            heads.append(clean(head))
            rows += _rows(rest, f'block {ti + 1} | ' if len(tabs) > 1 else '')
        if lab.group(1) == 'tab:seed':
            assert len(rows) == 17
            for row in rows:
                label = row['row'].split(' | ')[-1]
                shape = (
                    [2] * 4 + [0, 0]
                    if label.startswith('Wrong')
                    else [1] * 4 + ([0, 0] if label == 'On target' else [2, 2])
                )
                assert list(map(len, row['nums'])) == shape, row
        out[lab.group(1)] = dict(file=fname, header=' || '.join(heads), rows=rows, blocks=len(tabs))
    return out


def _rows(rest, prefix):
    """body rows of one tabular (the part after its first \\midrule); prefix names the tabular when a table holds several"""
    rows, stack, carry, group = [], [], {}, ''
    rest = re.sub(r'(?<!\\)%[^\n]*', '', rest)
    if True:
        for raw in re.split(r'\\\\', rest):
            r = re.sub(r'\\(toprule|midrule|bottomrule)|\\cmidrule(\([a-z]*\))?\{[^}]*\}', '', raw).strip()
            if not r:
                continue
            g = re.fullmatch(r'\\multicolumn\{\d+\}\{l\}\{\\textit\{(.*)\}\}', r, re.S)
            if g:
                group = clean(g.group(1))
                stack = []
                carry = {}
                continue
            cells = [c.strip() for c in r.split('&')]
            first = cells[0]
            level = first.count('\\quad')
            span = re.fullmatch(r'\\multicolumn\{2\}\{l\}\{([^{}]+)\}', first)
            if span:
                first = span.group(1)
            mr = re.search(r'\\multirow\{(\d+)\}\{\*\}\{(.*)\}\s*$', first, re.S)
            if mr:
                level = mr.group(2).count('\\quad')
                label = clean(mr.group(2))
                carry = dict(label=label, left=int(mr.group(1)) - 1, level=level)
            elif clean(first) == '' and carry.get('left', 0) > 0:
                label = carry['label']
                level = carry['level']
                carry['left'] -= 1
            else:
                label = clean(first)
                carry = {}
            stack = stack[:level] + [label]
            name = prefix + ((group + ' | ') if group else '') + ' > '.join(stack)
            cc = [clean(c) for c in cells[1:]]
            rows.append(dict(row=name, cells=cc, nums=[nums(c) for c in cc], latex=re.sub(r'\s+', ' ', r)))
    return rows


M, PI = r'\\method\{\}', r'\\pizf\{\}'
A, R6, R9 = 'appendix.tex', '06_results.tex', '09_limitations.tex'
# (key, file, anchor regex with capture groups); each group is one number.  The keys name the method "Deixis".
TEXT = [
    (
        'abstract: CF-Spatial success, X-VLA baseline and Deixis',
        '00_abstract.tex',
        r'from (\d+)\\% to (\d+)\\% for X-VLA',
    ),
    (
        'abstract: CF-Spatial success, pi0.5 baseline and Deixis',
        '00_abstract.tex',
        r'and from (\d+)\\% to (\d+)\\% for \\pizf\{\}',
    ),
    (
        'abstract: both improve first grasp and pi0.5 improves task success (phrase)',
        '00_abstract.tex',
        'On VLABench, the first object grasped is more often the instructed one, .*? completes more tasks',
    ),
    (
        'intro: fine-tuned X-VLA puts a different object on the plate in more than half of such episodes (phrase)',
        '01_introduction.tex',
        'puts a different object on the plate than the one it was asked for in more than half of such episodes',
    ),
    (
        'intro: both policies gain over forty points (phrase)',
        '01_introduction.tex',
        'raises the success rate of both policies by more than forty points',
    ),
    (
        'intro: on VLABench both first grasp the instructed object more often (phrase)',
        '01_introduction.tex',
        'On VLABench the first object that either policy grasps is the instructed one more often',
    ),
    (
        'sec3: fine-tuned VLAs succeed in almost every original episode, few counterfactual, more than half wrong (phrase)',
        '03_diagnosis.tex',
        'Each succeeds in almost every episode with the original instruction and in few with a counterfactual one, and in more than half of the counterfactual episodes it places the wrong object',
    ),
    (
        'sec3: original episodes of released X-VLA',
        'appendix.tex',
        'released X-VLA checkpoint ran (\\d+) episodes with the original instructions',
    ),
    (
        'sec3: CF-Spatial alternative instructions / bowl tasks / other tasks (words)',
        '03_diagnosis.tex',
        '(\\w+) alternative instructions on LIBERO-Spatial layouts\\. (\\w+) of them, the bowl tasks.*?The other (\\w+) ask for the cookie box or the ramekin',
    ),
    (
        'sec3: negation tasks / VLABench pick-and-place tasks (words)',
        '03_diagnosis.tex',
        'For negation we write (\\w+) tasks.*?counterfactual instructions for (\\w+) pick-and-place tasks',
    ),
    (
        'sec3: validation states per task / official initial states per task',
        '03_diagnosis.tex',
        'validation states, mainly (\\d+) of the (\\d+) official initial states of each task',
    ),
    ('fig:outcomes caption: episodes per bar in (c)', '05_setup.tex', 'VLABench test, (\\d+) episodes per bar'),
    (
        'sec5.1: both policies with Deixis follow counterfactual instructions far more often and seldom leave a wrong object (phrase)',
        '06_results.tex',
        'succeed in more than half of the counterfactual episodes and seldom leave a wrong object on the plate',
    ),
    (
        'sec5.1: the gain holds on CF-Object and on LIBERO-PRO when the plate moves or the goal changes; pi0.5 on the moved plate is the exception (phrase)',
        '06_results.tex',
        'Both also gain on CF-Object, where the instruction names a grocery item, and on LIBERO-PRO when the goal changes, and X-VLA also when the plate moves',
    ),
    (
        'sec5.1: with the original instructions alone, X-VLA matches its baseline and pi0.5 loses a few points (phrase)',
        '06_results.tex',
        'With the original LIBERO-Spatial instructions, X-VLA matches its baseline and .*? loses about three points',
    ),
    ('sec5.1: both solve most bowl tasks (phrase)', '06_results.tex', 'both policies solve most bowl tasks'),
    (
        'sec5.1: failures fall on the cookie box and the ramekin, and the two policies fail on different objects (phrase)',
        '06_results.tex',
        'remaining failures of X-VLA are mostly on the cookie box and those of .*? on the ramekin',
    ),
    (
        'appendix: high ramekin and low cookie box success for X-VLA (phrase)',
        'appendix.tex',
        'X-VLA with \\\\method\\{\\} completes most ramekin tasks and almost no cookie-box task',
    ),
    (
        'sec5.1: correct first point and no wrong placement in most failures',
        R6,
        r'In most of them the first pick point is right and no wrong object reaches the plate',
    ),
    (
        "sec5.1: TF-CAG lowers the baselines' wrong placements while their success stays within four points (phrase)",
        '06_results.tex',
        "lowers the baselines' wrong placements but moves their success by at most four points",
    ),
    (
        'sec5.1: rewriting helps more, some rewrites name a wrong place, and affirmative instructions for the other bowl also fail the baselines (phrase)',
        '06_results.tex',
        'Having Qwen3-VL-8B rewrite each negated instruction as an affirmative one helps more, but some rewrites name a wrong place, and the baselines follow even correct affirmative instructions for the other bowl in only about a third of episodes',
    ),
    (
        'app: rewrites of the cabinet instruction (phrase)',
        'appendix.tex',
        'Every rewrite of ``not in the top layer of the wooden cabinet\'\' names the middle or lower drawer',
    ),
    ('sec5.1: pi0.5 completes more tasks (phrase)', R6, r'\\pizf\{\} still completes more tasks in total'),
    ('VLABench counterfactual completion', R6, r'X-VLA completes no more, and fewer with the original instructions'),
    ('VLABench negated grasp gain', '06_results.tex', r'For \\pizf\{\} this gain comes from the negated instructions'),
    ('VLABench first point', '06_results.tex', r'The first point is almost always on the instructed object'),
    (
        'VLABench no stable grasp',
        '06_results.tex',
        r'with \\method\{\} more episodes end without a stable grasp, (\d+)\\% for X-VLA and (\d+)\\% for \\pizf\{\}',
    ),
    (
        'LIBERO destinations',
        '09_limitations.tex',
        r'the destination they name stays the plate or the basket within a test set',
    ),
    (
        'Robot-frame approach',
        'appendix.tex',
        r'robot-frame actions train X-VLA with actions in the usual absolute frame, where the approach is also bent along the line from the origin of that frame instead of the line from the target',
    ),
    (
        'sec5.1: X-VLA succeeds less often on original instructions (phrase)',
        R6,
        r'X-VLA completes no more, and fewer with the original instructions',
    ),
    (
        'sec5.2: the base pointer marks the excluded bowl and both policies follow the mark (phrase)',
        '06_results.tex',
        'The base pointer marks the bowl that the instruction excludes, and both policies follow the mark',
    ),
    (
        'sec5.2: same-bowl pairs, none and about one in twelve (phrase)',
        '06_results.tex',
        'This happens in most pairs with the baselines, in none with X-VLA and .*? in about one of twelve',
    ),
    (
        'sec5.2: the baselines put the same bowl on the plate in most pairs (phrase)',
        '06_results.tex',
        'This happens in most pairs with the baselines',
    ),
    (
        'sec5.3: second negation set, X-VLA loses about two fifths of its success and pi0.5 nearly two thirds (phrase)',
        '06_results.tex',
        'X-VLA about two fifths and \\\\pizf\\{\\} nearly two thirds',
    ),
    (
        'sec5.3: on the paired set both put the excluded bowl on the plate more often (phrase)',
        '06_results.tex',
        'on the paired set both put the excluded bowl on the plate more often',
    ),
    (
        'sec5.4: actions in the usual robot frame halve the success of X-VLA (phrase)',
        '06_results.tex',
        'With actions in the usual robot frame, X-VLA loses about half',
    ),
    (
        'app:sets: accepted states per task in each CF-Spatial test set (word)',
        'appendix.tex',
        'The first (\\w+) accepted states per task form a set of new CF-Spatial states',
    ),
    ('app:sets: new CF-Object states per task (word)', 'appendix.tex', 'new CF-Object states, (\\w+) per task'),
    (
        'app:sets: negation states that passed the acceptance test; states of the second set',
        'appendix.tex',
        'For the first set (\\d+) of \\d+ candidates met these rules\\. The second and the third set of (\\d+) states',
    ),
    (
        'app:sets: paired negation states',
        'appendix.tex',
        'Each of the (\\d+) states is evaluated under four instructions',
    ),
    (
        'app:leak: negation test instructions that follow the training template / all (words)',
        'appendix.tex',
        'but (\\w+) of the (\\w+) follow the template of the negated training expressions',
    ),
    (
        'app:training: pointer query time (median), X-VLA (s), X-VLA queries per episode (word), pi0.5 (s)',
        'appendix.tex',
        'pointer query took a median of ([\\d.]+)\\\\,s for X-VLA, which asks about (\\w+) times per episode, and ([\\d.]+)\\\\,s',
    ),
    (
        'app:training: pointer share of the pi0.5 wall-clock time (%), pi0.5 environment steps per second',
        'appendix.tex',
        'Pointer time is then (\\d+)\\\\% of the wall-clock time of a \\\\pizf\\{\\} episode, and the \\\\pizf\\{\\} loop runs at ([\\d.]+) environment steps per second',
    ),
    (
        'app:training: two-query speed and query count',
        'appendix.tex',
        'raises this to ([\\d.]+) steps per second with (\\w+) queries per episode',
    ),
    (
        'app:lang: distinct CF-Spatial instructions per language (word)',
        'appendix.tex',
        '(\\w+) distinct CF-Spatial instructions per language',
    ),
    (
        'app:h1: relation-swap pairs, new states and pairs',
        'appendix.tex',
        'Each of (\\d+) new states carries four instructions.*?which gives (\\d+) pairs',
    ),
    (
        'app:h1: relation-swap pairs, three-bowl pointer (with or without the restating step): instructions right, pairs right on both, chance',
        'appendix.tex',
        'the three-bowl pointer picks the instructed bowl for ([\\d.]+)\\\\% of the instructions and for both instructions of ([\\d.]+)\\\\% of the pairs, against ([\\d.]+)\\\\% and ([\\d.]+)\\\\% by chance',
    ),
    (
        'app:h1: relation-swap pairs, pairs that swap front and behind are harder than pairs that swap left and right (phrase)',
        'appendix.tex',
        'Pairs that swap front and behind are harder than pairs that swap left and right',
    ),
    (
        'app:h1: relation-swap pairs, negation pointer, and closed loop on N states: X-VLA / pi0.5 success',
        'appendix.tex',
        'The negation pointer .*?reaches ([\\d.]+)\\\\% and ([\\d.]+)\\\\%\\. On (\\d+) of these states with all four instructions and three seeds, X-VLA succeeds in ([\\d.]+)\\\\% of the episodes and \\\\pizf\\{\\} in ([\\d.]+)\\\\%',
    ),
    (
        'app:protocol: pi0.5 moved plate, both intervals include zero; changed goal, the task interval does (phrase)',
        'appendix.tex',
        'On the moved plate both of its intervals include zero, and on the changed goal the task interval does',
    ),
    (
        'app:protocol: VLABench task success, Deixis - baseline, X-VLA / pi0.5 (points, 95% state-bootstrap interval)',
        'appendix.tex',
        'Task success on VLABench changes by \\$([+-]?[\\d.]+)\\$ points for X-VLA \\(95\\\\% state-bootstrap interval \\$\\[([+-]?[\\d.]+), ([+-]?[\\d.]+)\\]\\$\\) and by \\$([+-]?[\\d.]+)\\$ for \\\\pizf\\{\\} \\(\\$\\[([+-]?[\\d.]+), ([+-]?[\\d.]+)\\]\\$, and \\$\\[[+-]?[\\d.]+, [+-]?[\\d.]+\\]\\$ over tasks\\)',
    ),
    (
        'VLABench task success, pi0.5 task interval',
        'appendix.tex',
        r'Task success on VLABench changes by [^\n]*?for \\pizf\{\} \(\$\[[^\]]+\]\$, and \$\[([+-]?[\d.]+), ([+-]?[\d.]+)\]\$ over tasks\)',
    ),
    (
        'app:intervals: task clusters for CF-Spatial, Object and PRO, negation, VLABench',
        'appendix.tex',
        'The task bootstrap resamples the (\\d+) CF-Spatial tasks, the (\\d+) tasks of CF-Object and of each PRO-spatial perturbation, the (\\d+) negation tasks and the (\\d+) pairs of VLABench primitive and instruction kind',
    ),
    ('tab:ci caption: bootstrap resamples', 'appendix.tex', 'and over tasks, ([\\d,]+) resamples'),
    ('app:fixes: TF-CAG guidance scale', 'appendix.tex', 'TF-CAG at its published guidance scale of ([\\d.]+)'),
    (
        'app:robust: kinds of rule-based paraphrase (word)',
        'appendix.tex',
        'We also rewrote the bowl instructions with (\\w+) kinds of rule-based paraphrase',
    ),
    (
        'app:robust: both policies with Deixis stay within five points of their success with the original instructions under every kind; both baselines place the wrong bowl in more than half of the paraphrased episodes (phrase)',
        'appendix.tex',
        'Both policies with \\\\method\\{\\} stay within five points of their success with the original instructions under every kind, and both fine-tuned baselines place the wrong bowl in more than half of the paraphrased episodes',
    ),
    (
        'app:e1 text: the pointer of Deixis marks the denoted bowl for all N instructions',
        'appendix.tex',
        'The pointer of \\\\method\\{\\} marks the denoted bowl for all (\\d+) instructions',
    ),
    (
        'app:e1 text: the base pointer marks the bowl that satisfies the relation for N of the M negated instructions',
        'appendix.tex',
        'the base pointer marks the bowl that satisfies the relation for (\\d+) of the (\\d+) negated instructions',
    ),
    (
        'app:e1 text: policies that also read the instruction keep the affirmative R and lose much of the negated ones (phrase)',
        'appendix.tex',
        'Policies that also read the instruction keep the affirmative \\$R\\$, the training instruction, and lose much of the negated ones',
    ),
    (
        'app:e1 text: under not R pi0.5 with the instruction puts the excluded bowl on the plate in more than a third, X-VLA rarely (phrase)',
        'appendix.tex',
        'Under .*?R.*?\\\\pizf\\{\\} with the instruction puts the excluded bowl on the plate in more than a third of its episodes, and X-VLA rarely does',
    ),
    (
        'tab:e1 caption: states per instruction type and seed; pairs; states and seeds',
        'appendix.tex',
        '(\\d+) states per instruction and seed\\. Same bowl: pairs \\(of (\\d+)\\).*?All four: states and seeds \\(of (\\d+)\\)',
    ),
    (
        'app:dropout: paired CF-Object episodes with both first pick points on the item / all paired; touches with the fixed prompt / with the instruction',
        'appendix.tex',
        'These are (\\d+) of the (\\d+) paired episodes, and the gripper touches the instructed item in (\\d+) of them with the fixed prompt and in (\\d+) with the instruction',
    ),
    (
        'tab:dropout caption: bold where the 95% state-bootstrap interval of the difference to each other variant with per-episode records excludes zero (rule)',
        'appendix.tex',
        'Bold: the best variant, whose 95\\\\% state-bootstrap interval against each other one excludes zero',
    ),
    (
        'app:wrist: with the full wrist image, pi0.5 with Deixis places a wrong object in a third of the CF-Spatial validation episodes (phrase)',
        'appendix.tex',
        'With the full wrist image, \\\\pizf\\{\\} with \\\\method\\{\\} places a wrong object in a third of the CF-Spatial validation episodes',
    ),
    (
        'app:wrist: gated wrist image, wrong placements full -> gated (seed 0)',
        'appendix.tex',
        'cuts wrong placements from ([\\d.]+)\\\\% to ([\\d.]+)\\\\% \\(seed 0\\)',
    ),
    (
        'app:wrist: the close-up raises success further (phrase)',
        'appendix.tex',
        'and the close-up raises success further',
    ),
    (
        'app:wrist: without the wrist image the baseline loses nearly half of its counterfactual successes (phrase)',
        'appendix.tex',
        'Taking the wrist image away from the baseline does not help it, since it then loses nearly half of its counterfactual successes',
    ),
    (
        'app:cfo: X-VLA with Deixis touches the instructed CF-Object (validation, %); more than half of the touches end outside the basket',
        'appendix.tex',
        'touches the instructed object in ([\\d.]+)\\\\% of episodes, but more than half of these touches end with the object outside the basket',
    ),
    (
        'app:cfo: success of the alphabet soup (validation, Deixis) / under this value for the butter, orange juice and salad dressing',
        'appendix.tex',
        'from (\\d+)\\\\% for the alphabet soup to under (\\d+)\\\\% for the butter, the orange juice and the salad dressing',
    ),
    (
        'app:cfo: test states, wrong placements of X-VLA with the first pick point off the instructed object / all wrong placements',
        'appendix.tex',
        'the first pick point lay off the instructed object in (\\d+) of the (\\d+) wrong placements of X-VLA',
    ),
    (
        'app:cfo: another set of new CF-Object states, states / ground-truth points success (%) / wrong placements / episodes',
        'appendix.tex',
        'On another (\\d+) new CF-Object states drawn the same way, X-VLA with ground-truth points succeeds in ([\\d.]+)\\\\% of episodes and places the wrong object in (\\d+) of (\\d+)',
    ),
    (
        'app: unfamiliar objects, X-VLA touches the instructed object (CF-Spatial test states, cookie box / ramekin tasks, %)',
        'appendix.tex',
        'On the CF-Spatial test states the X-VLA gripper touches the instructed object in ([\\d.]+)\\\\% of these episodes',
    ),
    (
        'app: unfamiliar objects, yet most end with no object on the plate (phrase)',
        'appendix.tex',
        'yet most end with no object on the plate',
    ),
    (
        'app: unfamiliar objects, X-VLA with Deixis completes most ramekin tasks and almost no cookie-box task (phrase)',
        'appendix.tex',
        'X-VLA with \\\\method\\{\\} completes most ramekin tasks and almost no cookie-box task',
    ),
    (
        'app: unfamiliar objects, the scripted controller completes nearly every ramekin task and no cookie-box task (phrase)',
        'appendix.tex',
        'completes nearly every ramekin task and no cookie-box task',
    ),
    (
        'app:pointing: LIBERO-PRO initial states of tab:pointing',
        'appendix.tex',
        'over all (\\d+) LIBERO-PRO initial states, the protocol of prior work',
    ),
    (
        'app:vlb: test episodes ending on a physics error / all test episodes',
        'appendix.tex',
        'counts as a failure \\((\\d+) of (\\d+) test episodes\\)',
    ),
    (
        'app:vlb: pointer check on held-out frames of the five evaluated tasks, pick / place points within 3 pixels of the target mask (%)',
        'appendix.tex',
        'the pointer places ([\\d.]+)\\\\% of pick and (\\d+)\\\\% of place points within 3 pixels of the target mask',
    ),
    (
        'app:vlb: the pointer does worse on mahjong tiles and playing cards (phrase)',
        'appendix.tex',
        'It does worse on mahjong tiles and playing cards, which differ only by the printed symbol\\.',
    ),
    (
        'app:vlb: largest grasp gain on negation, fewer relational completions and X-VLA grasp gain',
        A,
        r'On the test states \\method\{\} gains most on negation, and on relational instructions both policies with \\method\{\} complete fewer tasks than their baselines, although X-VLA grasps the instructed object first more often',
    ),
    (
        'app:vlb: both policies with Deixis more often end without any stable grasp (phrase)',
        'appendix.tex',
        'Both policies with \\\\method\\{\\} more often end without any stable grasp',
    ),
    (
        'app:vlb: after a first stable grasp on the instructed object, completed / episodes (%): X-VLA Deixis, baseline; pi0.5 Deixis, baseline',
        'appendix.tex',
        'does so in (\\d+) of (\\d+) counterfactual episodes \\(([\\d.]+)\\\\%\\) and its baseline in (\\d+) of (\\d+) \\(([\\d.]+)\\\\%\\)\\. For \\\\pizf\\{\\} the counts are (\\d+) of (\\d+) \\(([\\d.]+)\\\\%\\) and (\\d+) of (\\d+) \\(([\\d.]+)\\\\%\\)',
    ),
    (
        'app:frame0: pointer before relational training on the instructed object, relational validation first frames / relation asks for the unusual instance (%)',
        'appendix.tex',
        'before relational training marks the instructed object on ([\\d.]+)\\\\% of the first frames of relational validation episodes, and on ([\\d.]+)\\\\%',
    ),
    (
        'app:frame0: relational training scenes added to the VLABench pointer',
        'appendix.tex',
        'Retrained on (\\d+) further relational scenes',
    ),
    (
        'app:frame0: relational frames right after retraining / rare-object points lost',
        'appendix.tex',
        'it is right on all (\\d+) relational frames and loses (\\d+) points on rarely requested objects',
    ),
    (
        'tab:vlb caption: episodes per cell; states of the original instructions',
        'appendix.tex',
        '(\\d+) episodes per cell and \\d+ for No grasp.*?original instructions on (\\d+) further states',
    ),
    (
        'app:h1: layouts of the negation test set used (word)',
        'appendix.tex',
        'The three-bowl test uses the (\\w+) layouts of the negation test set',
    ),
    (
        'app:h1: direction margin of an instruction (cm)',
        'appendix.tex',
        'at least (\\d+)\\\\,cm on the named side of the landmark for a direction word',
    ),
    (
        'app:h1: most instructions join two direction words with two different landmarks, the rest use between or next to (phrase)',
        'appendix.tex',
        'Most instructions join two direction words \\(left of, right of, in front of, behind\\) with two different landmarks, and the rest use between or next to',
    ),
    (
        'app:h1: no nearest or farthest rule is right on both instructions of a pair that joins two relations; none of the N shortcut rules gets all four of any state',
        'appendix.tex',
        'no rule that picks the bowl nearest to or farthest from the named objects is right on both instructions, and none of (\\d+) shortcut rules',
    ),
    (
        'app:h1: negated phrasings that never occur in training (word)',
        'appendix.tex',
        'in one of (\\w+) phrasings that never occur in training',
    ),
    ('app:h1: test set states', 'appendix.tex', 'The test set has (\\d+) states, drawn from seeds disjoint'),
    (
        'app:h1: three-bowl training scenes added to the three-bowl pointer',
        'appendix.tex',
        'with ([\\d,]+) three-bowl training scenes added',
    ),
    (
        'app:h1: the restating step helps mostly on negated instructions (phrase)',
        'appendix.tex',
        'The restating step helps mostly on negated instructions',
    ),
    (
        'app:h1: between and next to are almost always right; the misses fall on instructions that join two relations (phrase)',
        'appendix.tex',
        'Between and next to are almost always right, and the misses fall on instructions that join two relations',
    ),
    (
        'app:h1: restated three-bowl pointer leads in every column',
        'appendix.tex',
        'with it the three-bowl pointer is ahead of the negation pointer in every column',
    ),
    ('app:h1: closed loop, episodes per seed', 'appendix.tex', '(\\d+) episodes per seed with all four instructions'),
    (
        'app:h1: closed loop, Deixis - baseline success, X-VLA / pi0.5 (points, 95% interval)',
        'appendix.tex',
        'raises success by ([\\d.]+) points for X-VLA \\(95\\\\% interval \\$\\[([\\d.]+), ([\\d.]+)\\]\\$\\) and by ([\\d.]+) points for \\\\pizf\\{\\} \\(\\$\\[([\\d.]+), ([\\d.]+)\\]\\$\\)',
    ),
    ('tab:h1: pointer block, test states', 'appendix.tex', 'Pointer on the first frame of all (\\d+) test states'),
    (
        'tab:h1 caption: closed loop, episodes per row',
        'appendix.tex',
        'Bottom: (\\d+) episodes per row; no restating: the instruction as written',
    ),
    (
        'B3 neutral prompt',
        'appendix.tex',
        'policies trained with the instruction do no better on negation than with the fixed prompt',
    ),
    (
        'pi05_deixis_vlabench crop on test',
        'appendix.tex',
        'close-up variant succeeds in ([\\d.]+)\\\\% of counterfactual episodes and first grasps the instructed object in ([\\d.]+)\\\\%',
    ),
    (
        'pi05_deixis_vlabench crop on validation',
        'appendix.tex',
        'succeeded ([\\d.]+) points less often on counterfactual validation states \\(seed (\\d+), interval \\$\\[([-\\d.]+), ([-\\d.]+)\\]\\$\\)',
    ),
    (
        'pi05_deixis_vlabench unusual instance',
        'appendix.tex',
        'In (\\d+) of the (\\d+) relational test states.*?first grasps the instructed instance in ([\\d.]+)\\\\% of episodes against ([\\d.]+)\\\\%',
    ),
    ('VLABench pooled denominator', 'appendix.tex', 'episodes per cell and (\\d+) for No grasp'),
    (
        'CF gains and sample size',
        '05_setup.tex',
        'at least (\\d+) of (\\d+) CF-Spatial tasks.*?CF-Spatial test, (\\d+) baseline or (\\d+) \\\\method\\{\\} episodes per point',
    ),
    (
        'CF task caption',
        'appendix.tex',
        'CF-Spatial test success per task .*? (\\w+) states and (\\w+) policy seeds per cell, \\\\method\\{\\} averaged over (\\w+) pointer seeds',
    ),
    ('PRO appendix states', 'appendix.tex', 'reports \\\\pizf\\{\\} over all (\\d+) LIBERO-PRO initial states'),
    (
        'PRO caption',
        'appendix.tex',
        'LIBERO-PRO over all (\\d+) official initial states .*? (\\w+) of them our validation states, (\\w+) seeds pooled',
    ),
    (
        'VLABench conditional completion',
        'appendix.tex',
        'completes the task less often than its baseline and \\\\pizf\\{\\} with \\\\method\\{\\} about as often',
    ),
    (
        'ablation claim',
        'appendix.tex',
        'Three X-VLA variants also ran on the test sets .*?As on validation, removing the warping or the point tokens lowers CF-Spatial success, and marker only fails on CF-Object',
    ),
    ('Coordinate grid', '04_method.tex', 'on a (\\d+)--(\\d+) grid'),
    ('Crop size', '04_method.tex', 'third slot shows a (\\d+)-pixel crop'),
    ('Scripted demonstrations', '04_method.tex', 'also train on (\\d+) scripted pick-and-place demonstrations'),
    ('Official range', 'appendix.tex', 'States (\\d+)--(\\d+) are the official initial states'),
    ('CF horizon', 'appendix.tex', 'An episode lasts at most (\\d+) steps after (\\d+) waiting steps'),
    (
        'Sampler thresholds',
        'appendix.tex',
        'at most (\\d+)\\\\,cm horizontally during (\\d+) no-op steps.*?more than (\\d+)\\\\,mm',
    ),
    ('VLABench horizon', 'appendix.tex', 'Episodes run for at most (\\d+) policy steps'),
    ('Pointer parameters', 'appendix.tex', 'with all ([\\d.]+)B parameters trained'),
    ('Pointer response grid', 'appendix.tex', 'in (\\d+)-(\\d+) normalized image coordinates'),
    ('Negation training margin', 'appendix.tex', 'satisfies .*? with a (\\d+)\\\\,cm margin'),
    (
        'X-VLA recipe',
        'appendix.tex',
        'fine-tune all ([\\d.]+)B parameters of the released X-VLA.*?relative sampling weights ([\\d.]+), ([\\d.]+), ([\\d.]+) and (\\d+\\.\\d+).*?With probability ([\\d.]+) the approach segment is warped by up to (\\d+)\\\\,cm',
    ),
    (
        'pi0.5 recipe',
        'appendix.tex',
        'fine-tune all ([\\d.]+)B parameters of the released \\\\pizf\\{\\} LIBERO.*?The (\\d+) scripted demonstrations',
    ),
    (
        'Masks and crop',
        'appendix.tex',
        'radii of (\\d+) \\(pick\\), (\\d+) \\(place\\) and (\\d+) \\(gripper\\) pixels in the (\\d+)-pixel view, with (\\d+)-pixel rings.*?render, (\\d+) pixels wide.*?beyond (\\d+) \\(pick\\) or (\\d+) \\(place\\) pixels, and resized to (\\d+) pixels',
    ),
    (
        'Optimisation',
        'appendix.tex',
        'beta=\\(([\\d.]+), ([\\d.]+)\\).*?gradient clipping at (\\d+\\.\\d+).*?over (\\w+) batches of (\\d+).*?by (\\d+\\.\\d+), as in its released recipe.*?a (\\d+\\.\\d+) learning-rate multiplier.*?and (\\d+)-pixel inputs.*?train for (\\d+) steps.*?peak learning rate of (\\d+\\.\\d+e-\\d+)',
    ),
    ('Noise seed', '06_results.tex', 'CF-Spatial validation, policy seed (\\d+)'),
    (
        'Robustness runs',
        'appendix.tex',
        'CF-Spatial validation, seed (\\d+)\\. Top: success .*?on every point of the (\\d+)-pixel front image',
    ),
    ('Wrist seed', 'appendix.tex', 'cuts wrong placements .*?\\(seed (\\d+)\\)'),
    ('Policy repetitions', '05_setup.tex', 'Test sets, (\\w+) policy seeds pooled'),
    ('CF ablation seeds', 'appendix.tex', 'X-VLA ablations on the test sets .*?, (\\w+) policy seeds pooled'),
    ('Paired test exclusion', 'appendix.tex', 'up to (\\d+) states, takes as .*?keeps the first (\\w+) states'),
    ('Negation candidates', 'appendix.tex', 'of (\\d+) candidates met these rules'),
    ('Negation separation', 'appendix.tex', 'kept more than (\\d+)\\\\,mm from every state of the earlier sets'),
    ('Paired separation', 'appendix.tex', 'each layout differs by at least (\\d+)\\\\,cm'),
    ('Pointer distance', 'appendix.tex', 'inside the instructed object or within (\\d+)\\\\,cm of it'),
    ('Supervision exclusion', 'appendix.tex', 'no initial state (\\d+)--(\\d+) of any suite'),
    ('Additional token parameters', 'appendix.tex', 'which add ([\\d.]+)M parameters'),
    (
        'Three bowls test-use exceptions',
        'appendix.tex',
        'Every other test set was drawn after development, checked against earlier states as described below and run once per policy with fixed code and checkpoints, apart from the VLABench episodes stopped by a simulator error \\(see VLABench-CF below\\) and the second run of the three-bowl test \\(Appendix~\\\\ref\\{app:h1\\}\\)\\.',
    ),
    (
        'Distance from official positions',
        'appendix.tex',
        'every bowl at least (\\d+)\\\\,cm from every bowl position of the official initial states of its task\\.',
    ),
    (
        'Three bowls text rule',
        'appendix.tex',
        'A fixed rule reads only the instruction text and restates it in the words the pointer was trained on.*?Every restated test instruction is true of the instructed bowl and false of the other two',
    ),
    (
        'Three bowls state count',
        'appendix.tex',
        'first (\\w+) test states of each layout, \\d+ episodes per seed with all (\\w+) instructions, and (\\w+) seeds',
    ),
    (
        'VLABench test chronology',
        'appendix.tex',
        'the variant with the close-up was tested first and the variant with the second camera, chosen on validation states, second.*?these cells also carry \\$\\\\dagger\\$',
    ),
    (
        'Matched data training',
        'appendix.tex',
        'keeps the ([\\d,]+) that end with the object on the plate \\(([\\d,]+) layouts, ([\\d,]+) negation scenes\\).*?same scenes, ([\\d.]+)\\\\%',
    ),
    (
        'Training prompt CF-Spatial',
        'appendix.tex',
        'Both prompts are new to these policies and also lower their CF-Spatial success, for X-VLA from ([\\d.]+)\\\\% to ([\\d.]+)\\\\% \\(fixed\\) and ([\\d.]+)\\\\% \\(neutral\\) and for \\\\pizf\\{\\} from ([\\d.]+)\\\\% to ([\\d.]+)\\\\% and ([\\d.]+)\\\\%',
    ),
    (
        'Fixed three-bowl rule',
        '04_method.tex',
        "For three bowls, a fixed rule first restates each instruction in the words of the pointer's training data",
    ),
    (
        'Training prompt comparison design',
        'appendix.tex',
        'Section~\\\\ref\\{sec:keep\\} therefore compares prompts on the half-fixed weights\\.',
    ),
    (
        'Language gains zh de',
        'appendix.tex',
        'In Chinese, the retrained pointer adds ([+-]?\\d+\\.\\d+) points \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$ for X-VLA and ([+-]?\\d+\\.\\d+) \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$ for \\\\pizf\\{\\}, and in German ([+-]?\\d+\\.\\d+) \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$ and ([+-]?\\d+\\.\\d+) \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$',
    ),
    (
        'Language gains en',
        'appendix.tex',
        'English success changes by \\$([+-]?\\d+\\.\\d+)\\$ \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$ for X-VLA and \\$([+-]?\\d+\\.\\d+)\\$ \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$ for \\\\pizf\\{\\}',
    ),
    ('Language level', 'appendix.tex', 'Brackets are (\\d+)\\\\% state-bootstrap intervals'),
    ('Language Spanish before', '06_results.tex', 'Spanish already works without retraining'),
    (
        'Pointer sides',
        'appendix.tex',
        'relational referent is on one side of the other bowl in (\\d+)\\\\% of the pick queries and on the other side in (\\d+)\\\\%',
    ),
    ('Wrist threshold', 'appendix.tex', 'greyed where the warp moves the gripper by at least (\\d+)\\\\,cm'),
    (
        'Three bowls position lookup',
        'appendix.tex',
        'A lookup from the relations, landmarks and polarity of an instruction to the left-to-right rank of its bowl, fitted on the other eight layouts, .*?is right on ([+-]?\\d+\\.\\d+)\\\\% of the instructions',
    ),
    (
        'Three bowls earlier set',
        'appendix.tex',
        'The restating rule was fixed on an earlier test set of (\\d+) states, built the same way without the balancing, where the lookup above is right on ([+-]?\\d+\\.\\d+)\\\\% of the instructions\\. On that set the three-bowl pointer reaches ([+-]?\\d+\\.\\d+)\\\\% as written and ([+-]?\\d+\\.\\d+)\\\\% with restating, and \\\\method\\{\\} succeeds in ([+-]?\\d+\\.\\d+)\\\\% of the episodes for X-VLA and ([+-]?\\d+\\.\\d+)\\\\% for \\\\pizf\\{\\}, against ([+-]?\\d+\\.\\d+)\\\\% and ([+-]?\\d+\\.\\d+)\\\\% for the baselines',
    ),
    (
        'Three bowls without restating',
        'appendix.tex',
        'Without restating, the gains are ([+-]?\\d+\\.\\d+) \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$ and ([+-]?\\d+\\.\\d+) \\$\\[([+-]?\\d+\\.\\d+), ([+-]?\\d+\\.\\d+)\\]\\$',
    ),
    (
        'Abstract half-fixed training',
        '00_abstract.tex',
        'Also reading the words changes little on LIBERO-CF Spatial, helps X-VLA with grocery items and hurts .*? under negation',
    ),
    (
        'sec5.1: more correct first grasps on VLABench',
        R6,
        r'On VLABench, the first object grasped is the instructed one more often with \\method\{\} than for the baselines',
    ),
    (
        'sec5.2: most test instructions name the bowl by two relations to two landmarks (phrase)',
        '06_results.tex',
        'Most instructions there join two relations',
    ),
    (
        'sec5.3: neither bowl in more than a third of conflict episodes',
        '06_results.tex',
        'When the points mark one bowl and the instruction names the other, they place neither bowl in over a third of episodes',
    ),
    (
        'sec5.3: on CF-Object the words nearly double the success of X-VLA (phrase)',
        '06_results.tex',
        'The success of X-VLA on CF-Object nearly doubles',
    ),
    (
        'sec5.3: success ratio among paired hits (phrase)',
        R6,
        r'It also rises when the first pick point is on the instructed item',
    ),
    (
        'sec5.4: ground-truth points change success by little more than a point at most (phrase)',
        '06_results.tex',
        'ground-truth points changes success by at most (\\d+\\.\\d) points',
    ),
    (
        'sec5.4: a zero-shot pointer loses much of the gain, mostly on bowl tasks (phrase)',
        '06_results.tex',
        'as a zero\\-shot pointer loses much of the gain, mostly on the relational bowl tasks',
    ),
    (
        'sec5.4: the controller of the scripted demonstrations, driven by the two points, does worse than either policy (phrase)',
        '06_results.tex',
        'a scripted controller given the same points succeeds less often than either policy',
    ),
    (
        'sec5.4: the close-up nearly doubles the CF-Object success of pi0.5 (phrase)',
        '06_results.tex',
        'loses about half of its CF\\-Object success',
    ),
    (
        'limitations: querying the pointer before every action chunk takes most of the time of a pi0.5 episode (phrase)',
        '09_limitations.tex',
        'before every action chunk, which takes most of the time',
    ),
    (
        'limitations: X-VLA conditional and overall task success (phrase)',
        '09_limitations.tex',
        'does not differ measurably from that of its baseline',
    ),
    (
        'app:protocol: every gain of a policy with Deixis over its baseline in tab:main holds for each seed and under bootstrap, with the listed exceptions (phrase)',
        'appendix.tex',
        'Every gain in Table',
    ),
    (
        'app:protocol: bold in tab:main where the 95% state-bootstrap interval of the difference excludes zero (rule)',
        '05_setup.tex',
        'where the 95\\\\% state\\-bootstrap interval of their difference excludes zero',
    ),
    (
        'matched_data matched data',
        '06_results.tex',
        'closes about a third of the gap at most and almost none of it on negation',
    ),
    (
        'sec5.3: half-fixed prompts on negation',
        '06_results.tex',
        'succeed over (twenty) points less often when they are shown the words',
    ),
    (
        'Language rises',
        '06_results.tex',
        'Closed\\-loop validation success rises in Chinese and German for both policies',
    ),
    (
        'Three bowls placement and first pick',
        'appendix.tex',
        'When a bowl reaches the plate it is the instructed one in about half of the episodes',
    ),
    ('Three bowls ahead (phrase)', '06_results.tex', 'Both policies beat their baselines'),
    ('Two-query throughput (word)', '09_limitations.tex', 'Two queries per episode run about (\\w+) times faster'),
    ('Shift in pixels', 'appendix.tex', 'A shift of every point by (\\d+) pixels leaves X-VLA unchanged'),
    (
        'app:robust: rerun values, noise sample size, shift, paraphrase sample size',
        'appendix.tex',
        'The second unperturbed run gives ([\\d.]+) for X-VLA and ([\\d.]+) for \\\\pizf\\{\\}.*?perturbed points, (\\d+) episodes per cell.*?Shift: (\\d+) pixels.*?under paraphrases, (\\d+) episodes per cell',
    ),
    (
        'Earlier policy, relational and ground-truth points',
        'appendix.tex',
        'its first grasp lands on the instructed object in ([\\d.]+)\\\\% of relational validation episodes, against [\\d.]+\\\\% with the earlier pointer and ([\\d.]+)\\\\% with ground-truth points',
    ),
    (
        'tab:lang caption: CF-Spatial validation episodes / negated pick queries / affirmative counterparts',
        'appendix.tex',
        'first frames of the (\\d+) CF-Spatial validation episodes.*?Neg\\.: (\\d+) negated pick queries on .*?training\\. Aff\\.: their (\\d+) affirmative counterparts',
    ),
    (
        'app:h1: held-out relation and landmark pairs',
        'appendix.tex',
        'Most instructions use one of (\\d+) relation and landmark pairs that are absent from the training data',
    ),
    (
        'B3 state intervals',
        'appendix.tex',
        'half-fixed \\\\pizf\\{\\} recovers most of its negation success .*?\\[([-\\d.]+), ([-\\d.]+)\\].*?X-VLA falls by ([\\d.]+) points .*?\\[([-\\d.]+), ([-\\d.]+)\\]\\$ over states, .*?\\[([-\\d.]+), ([-\\d.]+)\\]\\$ over tasks',
    ),
    (
        'PRO comparison',
        '06_results.tex',
        r'On LIBERO-PRO, .*? is within (\w+) points of a policy given simulator 3D points',
    ),
    (
        'Language design',
        'appendix.tex',
        'each policy runs the same ([\\d,]+) validation episodes with both pointers in each language, (\\d+) for seed 0 and (\\d+) for each of seeds 1 and 2',
    ),
    (
        'Wrist erase',
        'appendix.tex',
        'turns (\\d+) of (\\d+) such episodes on states 0--19 \\(seed 0\\) into successes, against (\\d+) when another object is removed',
    ),
    (
        'Shift differences',
        'appendix.tex',
        'puts .*? (\\d+\\.\\d+) points below the lower of two unperturbed runs, which themselves differ by (\\d+\\.\\d+) points',
    ),
    ('Earlier relational pointer', 'appendix.tex', 'against (\\d+\\.\\d+)\\\\% with the earlier pointer'),
    ('Current validation first grasp', 'appendix.tex', 'reaches (\\d+\\.\\d+)\\\\% on the same validation states'),
    ('Language frames', 'appendix.tex', 'negated pick queries on (\\d+) generated scenes'),
    ('Language threshold', 'appendix.tex', 'over all CF-Spatial tasks by at least (\\d+) points'),
    (
        'Language groceries',
        'appendix.tex',
        'English accuracy is (\\d+\\.\\d+)\\\\% before retraining, (\\d+\\.\\d+)\\\\% after it with seed 0 and (\\d+\\.\\d+)\\\\% with seed 1',
    ),
    ('Barbecue sauce', 'appendix.tex', 'misses the barbecue sauce on (\\d+) of (\\d+) frames'),
    (
        'Short training',
        'appendix.tex',
        'The same data with ([\\d,]+) training steps gives (\\d+\\.\\d+)\\\\% on Chinese frames, (\\d+\\.\\d+)\\\\% on German frames and (\\d+\\.\\d+)\\\\% on English CF-Object frames',
    ),
    (
        'Language schedules',
        'appendix.tex',
        'It trains for ([\\d,]+) steps, which gives it as many English samples as the negation pointer sees in ([\\d,]+)',
    ),
    (
        'Base negation tasks',
        'appendix.tex',
        'the other (\\w+) tasks have (\\w+) in (\\d+) episodes for X-VLA and (\\w+) for',
    ),
    ('Negation seed errors', 'appendix.tex', 'marks the excluded bowl in (\\d+) of (\\d+) initial states'),
    ('Instruction seeds', 'appendix.tex', 'test states of Table~\\\\ref\\{tab:vlb\\} with (\\w+) seeds'),
    ('Instruction validation', 'appendix.tex', 'after a gain of (\\d+\\.\\d+) on validation states with seed (\\d+)'),
    ('Grasp failures', 'appendix.tex', 'without a stable grasp, (\\d+\\.\\d+)\\\\% against (\\d+\\.\\d+)\\\\%'),
    (
        'Language Spanish',
        'appendix.tex',
        'Spanish success changes by [^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)',
    ),
    (
        'Language second seed',
        'appendix.tex',
        'The seed-1 pointer ran on the same episodes in Chinese and German\\. It adds [^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)',
    ),
    (
        'Seed objects',
        'appendix.tex',
        'Neither policy succeeds on tomato sauce with the second or third pointer, or on alphabet soup with the third, while both succeed about (\\w+) times as often on barbecue sauce with either',
    ),
    (
        'Instruction test',
        'appendix.tex',
        'Negation success falls from [^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)',
    ),
    (
        'Single relation',
        'appendix.tex',
        'The gain is largest on the (\\d+) episodes whose instruction uses between or next to[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)',
    ),
    (
        'Joined relations',
        'appendix.tex',
        'On the (\\d+) episodes whose instruction joins two relations[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)[^\\n]*?([+-]?\\d+\\.\\d+)',
    ),
    ('Language seed 1 in results', '06_results.tex', 'up to (\\d+\\.\\d) points on the first frames of CF-Object'),
    ('Negation tasks', '06_results.tex', 'fail almost every episode in (\\w+) of the (\\w+) negation tasks'),
    ('First negation caption', '05_setup.tex', '(\\d+) episodes per task\\. \\(b\\)~Paired negation'),
    ('Half fixed introduction', '01_introduction.tex', 'costs more than a quarter of its success'),
    (
        'Seed misread',
        'appendix.tex',
        'The third pointer fails almost completely on (\\w+) of the (\\w+) instructions, those with the cookie box or the wooden cabinet',
    ),
    (
        'Abstract negation swap',
        '00_abstract.tex',
        r'with two candidate bowls, from about (\w+) to about (\w+) in (\w+)',
    ),
    (
        'Introduction negation swap',
        '01_introduction.tex',
        'follow about (\\w+) in (\\w+) instructions .*?same policy weights follow about (\\w+) in (\\w+), averaged over (\\w+) pointer seeds',
    ),
    ('Language doubles', '06_results.tex', 'for X-VLA it about doubles in each'),
    (
        'Language schedules change',
        'appendix.tex',
        'it adds about (\\w+) points in German and loses about (\\w+) in Chinese',
    ),
    ('Three bowls limit', '06_results.tex', 'succeed in at most about a quarter of episodes'),
    ('Joined gain', '06_results.tex', 'and on these .*? does no better than its baseline'),
    (
        'Results pointer mean',
        '06_results.tex',
        r'both succeed in about (\w+) of (\w+) episodes, averaged over (\w+) pointer seeds',
    ),
    (
        'Cabinet misses',
        '06_results.tex',
        r'(\w+) of the seeds always miss ``not in the top layer of the wooden cabinet',
    ),
    (
        'Half-fixed grocery changes',
        'appendix.tex',
        r"words raise X-VLA's success on (\w+) of the (\w+) groceries,.*?and lower it on (\w+) by smaller amounts",
    ),
    (
        'Half-fixed paired outcomes',
        'appendix.tex',
        r'Of the (\d+) paired episodes with both first pick points on the instructed item, (\d+) succeed with the words and (\d+) without them',
    ),
    ('Seed design', 'appendix.tex', 'trained the base and the negation pointer with (\\w+) more seeds each'),
    (
        'Seed caption',
        'appendix.tex',
        'with (\\w+) training seeds of each pointer and the same policies, (\\w+) policy seeds pooled\\. Change: (\\d+)\\\\% bootstrap intervals',
    ),
    (
        'Noun diagnostic',
        'appendix.tex',
        'On (\\d+) negated validation queries, changing .*? to the LIBERO name lowers the accuracy of the third pointer from ([\\d.]+)\\\\% to ([\\d.]+)\\\\% and moves that of the other (\\w+) by about (\\d+\\.\\d+) points',
    ),
    ('Translation share', 'appendix.tex', 'about a (\\w+) of the training mixture'),
    ('Pointer duration', 'appendix.tex', 'Training takes about ([\\d.]+) hours'),
    ('X-VLA duration', 'appendix.tex', 'Training takes about (\\w+) hours'),
    ('Policy duration', 'appendix.tex', 'Training takes (\\d+) to (\\d+) hours'),
    (
        'Held-out relation',
        'appendix.tex',
        'but (\\w+) of the (\\w+) follow the template.*?On it X-VLA succeeds in ([\\d.]+)\\\\% and \\\\pizf\\{\\} in ([\\d.]+)\\\\% of the third-set episodes, averaged over the (\\w+) pointer seeds',
    ),
    (
        'Pick-only completion',
        'appendix.tex',
        'successes rise from (\\d+) to (\\d+) of (\\d+) on add condiment and select drink.*?go from (\\d+) to (\\d+) of (\\d+) on the other (\\w+) tasks',
    ),
    (
        'Half-fixed contrasts',
        'appendix.tex',
        'Against the fixed-prompt version, the CF-Object success .*?rises by ([\\d.]+) points for X-VLA .*?\\[([-\\d.]+), ([-\\d.]+)\\]\\$ over states, .*?\\[([-\\d.]+), ([-\\d.]+)\\]\\$ over tasks.*?and by ([\\d.]+) for \\\\pizf\\{\\} .*?\\[([-\\d.]+), ([-\\d.]+)\\]\\$ and .*?\\[([-\\d.]+), ([-\\d.]+)\\]',
    ),
    (
        'Earlier evaluations',
        'appendix.tex',
        'An X-VLA version on CF-Spatial states (\\d+)--(\\d+) and a \\\\pizf\\{\\} version on states (\\d+)--(\\d+).*?On CF-Object states (\\d+)--(\\d+).*?in ([\\d.]+)\\\\% of episodes against (\\w+), above the margin of (\\w+) points.*?VLABench-CF states (\\d+)--(\\d+)',
    ),
    ('Pick-only tasks', R6, r'all of them on the (\w+) tasks that use only the pick point'),
    (
        'Prompt design',
        '06_results.tex',
        r'(\w+) policy seeds, first pointer seed\..*?Bold, underlined:.*?(\d+)\\% state-bootstrap interval',
    ),
    (
        'Vertical lookup',
        A,
        r'the same lookup for it is right on ([\d.]+)\\%.*?right on ([\d.]+)\\% of the instructions that this second lookup gets right and on ([\d.]+)\\% of the others',
    ),
    (
        'Validation and development',
        A,
        r'uses states (\d+)--(\d+), which gives (\d+) episodes for the (\d+) tasks and (\d+) for the bowl tasks alone.*?States (\d+)--(\d+) only compared',
    ),
    ('Pointer image', A, r'destination in the (\d+)-pixel front view'),
    ('Rounding', A, r'can deviate by ([\d.]+) from the difference'),
    (
        'Interval levels',
        A,
        r'Task success on VLABench changes.*?\((\d+)\\% state-bootstrap.*?pooled and per seed, with (\d+)\\% bootstrap intervals.*?points for X-VLA \((\d+)\\% interval.*?recovers most of its negation success \((\d+)\\% state-bootstrap.*?Negation success falls from .*?\((\d+)\\% state-bootstrap.*?variant, whose (\d+)\\% state-bootstrap interval against each other one excludes zero',
    ),
]

TEXT.extend(
    [
        ('Rewording probability', A, r'For the negation pointer, (\d+)\\% of the negated queries'),
        ('Cabinet successes', A, r'With the base pointer, (\d+) of the (\d+) successes'),
        (
            'Reworded weakest',
            A,
            r'weakest pointer seed reaches more than (\d+)\\% success with both policies, against about (\d+)\\% before the rewording, while X-VLA loses ([\d.]+) points with the second seed',
        ),
        (
            'Reworded first frames',
            A,
            r'second and third reworded pointers still mark the excluded bowl in all (\d+) states',
        ),
        ('Wrist subset', A, r'such episodes on states (\d+)--(\d+) \(seed (\d+)\)'),
        ('Negation generation', A, r'After (\d+) no-op steps a state was kept'),
    ]
)


# The PEEK-style rows span the two prompt columns. Appendix D reports
# PEEK minus fine-tuned, then Deixis minus PEEK, in policy order.
POINTS = r'([+-]?\d+(?:\.\d+)?)'
BOUNDS = r'\$\[' + POINTS + ', ' + POINTS + r'\]\$'
TEXT.extend(
    [
        ('VLABench relational completion', R6, r'on relational ones both policies complete fewer tasks'),
        (
            'PEEK-style spatial',
            R6,
            r'Input in the style of PEEK [^\n]*?masks the image around the same points and keeps the instruction [^\n]*?On CF-Spatial it recovers most of the gain\. X-VLA even does somewhat better on the bowl tasks than with '
            + M
            + ', but both policies fall well behind on the cookie box and the ramekin',
        ),
        (
            'PEEK-style by object',
            A,
            r'On the five bowl tasks X-VLA succeeds in ([\d.]+)\\% of episodes against ([\d.]+)\\% with '
            + M
            + ' and '
            + PI
            + r' in ([\d.]+)\\% against ([\d.]+)\\%, and on the other ten tasks X-VLA in ([\d.]+)\\% against ([\d.]+)\\% and '
            + PI
            + r' in ([\d.]+)\\% against ([\d.]+)\\%',
        ),
        (
            'Ninth negated instruction',
            R6,
            r'Both policies follow the ninth less often, in at least (\d+)\\% of episodes',
        ),
        ('PEEK-style negation', R6, r'Under negation both succeed in only about (\w+) episode in (\w+)'),
        ('PEEK-style object', R6, r'On CF-Object ' + PI + ' matches ' + M + ' and X-VLA never succeeds'),
        (
            'PEEK-style mask',
            A,
            r'The PEEK-style policies of Table~\\ref\{tab:prompt\} train with the recipe, demonstrations and seeds of the fine-tuned baselines and keep the instruction and the wrist view\. Only the front view changes, [^\n]*?with the same (\w+) discs, rings and pointer',
        ),
        (
            'PEEK-style baseline gains',
            A,
            'Against the fine-tuned baselines, CF-Spatial success rises by '
            + POINTS
            + r' points for X-VLA \((\d+)\\% state-bootstrap interval '
            + BOUNDS
            + r'\) and by '
            + POINTS
            + ' for '
            + PI
            + r' \('
            + BOUNDS
            + r'\), and negation success by '
            + POINTS
            + r' \('
            + BOUNDS
            + r'\) and '
            + POINTS
            + r' \('
            + BOUNDS
            + r'\)',
        ),
        (
            'PEEK-style spatial gaps',
            A,
            'Against '
            + M
            + ', CF-Spatial success is lower by '
            + POINTS
            + r' \('
            + BOUNDS
            + ' over states, '
            + BOUNDS
            + r' over tasks\) and '
            + POINTS
            + r' points \('
            + BOUNDS
            + ' and '
            + BOUNDS
            + r'\)',
        ),
        (
            'PEEK-style object gap and wrong placements',
            A,
            'On CF-Object '
            + PI
            + ' is within '
            + POINTS
            + ' points of '
            + M
            + r' \('
            + BOUNDS
            + r'\) and leaves a wrong item in the basket more often, '
            + POINTS
            + r'\\% against '
            + POINTS
            + r'\\%',
        ),
    ]
)


def main():
    src = {f.name: f.read_text(encoding='utf-8') for f in FILES}
    if 'Peak memory is what PyTorch allocates.' not in src['appendix.tex']:
        raise ValueError('Check the peak memory definition before using allocated GiB.')
    res = dict(
        method=METHOD,
        source={n: hashlib.sha256(t.encode('utf-8')).hexdigest() for n, t in src.items()},
        tables={},
        text={},
        figures={},
    )
    for n, t in src.items():
        res['tables'].update(tables(t, n))
    keys = [k for k, _, _ in TEXT]
    assert len(keys) == len(set(keys)), 'duplicate anchor keys'
    for key, fn, rx in TEXT:
        m = re.search(rx.replace(' ', r'\s+'), src[fn], re.S)
        res['text'][key] = dict(
            file=fn,
            line=src[fn].count("\n", 0, m.start()) + 1 if m else None,
            anchor=rx,
            values=list(m.groups()) if m else None,
            context=re.sub(r'\s+', ' ', src[fn][max(0, m.start() - 60) : m.end() + 20]) if m else None,
        )
    fg = res['figures']
    fr = FIGSRC / 'figdata_restructure.json'
    fg['restructure_sha256'] = hashlib.sha256(fr.read_bytes()).hexdigest()
    fg['gap'] = json.loads(fr.read_text(encoding='utf-8'))['gap']
    fv = FIGSRC / 'figvalues.json'
    d = json.loads(fv.read_text(encoding='utf-8'))
    fg['figvalues_sha256'] = hashlib.sha256(fv.read_bytes()).hexdigest()
    fg['values'] = {f"{r['fig']} | {r['key']}": r for r in d['values']}
    assert len(fg['values']) == len(d['values']), 'duplicate figure value keys'

    miss = [k for k, v in res['text'].items() if v['values'] is None]
    print(
        len(res['tables']),
        'tables,',
        sum(len(v['rows']) for v in res['tables'].values()),
        'rows,',
        len(res['text']),
        'text anchors,',
        len(miss),
        'not found',
    )
    for k in miss:
        print('  anchor not found:', k)

    if miss:
        raise ValueError('Missing text anchors')
    return res
