import argparse, collections, hashlib, json, re, sys, time
import os
from pathlib import Path
import numpy as np

ROOT = Path(str(Path(os.environ.get('DEIXIS_PROJECT_ROOT', '.'))))
R = ROOT / 'runs'
B = R / 'geometry'
SPLITS = Path(os.environ['DEIXIS_SPLITS'])
BDDL_DIR = Path(os.environ['DEIXIS_BDDL'])
HALF, TOL_MARGIN = 0.025, 0.010
TOL = HALF + TOL_MARGIN
TEST = set(range(40, 50))
TASK_FILES = [
    'pick_up_the_alphabet_soup_and_place_it_in_the_basket',
    'pick_up_the_cream_cheese_and_place_it_in_the_basket',
    'pick_up_the_salad_dressing_and_place_it_in_the_basket',
    'pick_up_the_bbq_sauce_and_place_it_in_the_basket',
    'pick_up_the_ketchup_and_place_it_in_the_basket',
    'pick_up_the_tomato_sauce_and_place_it_in_the_basket',
    'pick_up_the_butter_and_place_it_in_the_basket',
    'pick_up_the_milk_and_place_it_in_the_basket',
    'pick_up_the_chocolate_pudding_and_place_it_in_the_basket',
    'pick_up_the_orange_juice_and_place_it_in_the_basket',
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def parse_bddl(path):
    txt = Path(path).read_text()
    regs = {}
    for m in re.finditer(r'\((\w+)\s*\(:target floor\)\s*\(:ranges \(\s*\(([-\d.e ]+)\)', txt):
        x0, y0, x1, y1 = map(float, m.group(2).split())
        regs[m.group(1)] = ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2)
    init = txt[txt.index('(:init') :]
    place = {}
    for m in re.finditer(r'\(On (\w+) floor_(\w+)\)', init):
        place[m.group(1)] = m.group(2)
    return regs, place


def geometry():
    sp = rd(SPLITS)
    obj = {int(k): v + '_1' for k, v in sp['object_of_task'].items()}
    centres = {}
    scene_slot = {}
    for s, f in enumerate(TASK_FILES):
        regs, place = parse_bddl(BDDL_DIR / (f + '.bddl'))
        assert obj[s] in place, (s, obj[s])
        m = {}
        for o, rn in place.items():
            cx, cy, hx, hy = regs[rn]
            if o.startswith('basket'):
                continue
            assert abs(hx - HALF) < 1e-6 and abs(hy - HALF) < 1e-6, (s, o, hx, hy)
            key = (round(cx, 3), round(cy, 3))
            centres.setdefault(key, None)
            m[o] = key
        scene_slot[s] = m
    names = {}
    for n, key in enumerate(sorted(centres, key=lambda c: (c[1], c[0]))):
        names[key] = 'ABCDEF'[n]
    assert len(names) == 6, names
    slot_xy = {v: np.array(k) for k, v in names.items()}
    dmin = min(np.linalg.norm(slot_xy[a] - slot_xy[b]) for a in slot_xy for b in slot_xy if a < b)
    assert dmin > 2 * TOL * np.sqrt(2), dmin
    scene_slot = {s: {o: names[k] for o, k in m.items()} for s, m in scene_slot.items()}
    held = [tuple(map(int, c)) for c in sp['heldout_cross']]
    train = [tuple(map(int, c)) for c in sp['train_cross']]
    native = [tuple(map(int, c)) for c in sp['native']]
    HP = {}
    for s, t in held:
        o = obj[t]
        assert o in scene_slot[s], (s, t)
        HP.setdefault((o, scene_slot[s][o]), []).append((s, t))
    TP = collections.defaultdict(list)
    for s, t in train + native:
        TP[(obj[t], scene_slot[s][obj[t]])].append((s, t))
    return dict(
        obj=obj,
        slot_xy=slot_xy,
        scene_slot=scene_slot,
        held=held,
        train=train,
        native=native,
        HP=HP,
        TP=dict(TP),
        min_centre_distance_m=float(dmin),
        splits=sp,
    )
