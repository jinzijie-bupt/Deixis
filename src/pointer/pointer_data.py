import hashlib, io, json, re, sys, time
import os
from pathlib import Path
import numpy as np

POLICY = Path(str(Path(os.environ.get('DEIXIS_WORK_ROOT', '.'))))
SP = POLICY / 'spatial'
OUT = SP / 'pointer_data'
REPLAY = {'libero_spatial': SP / 'data' / 'replay_spatial', 'libero_90': SP / 'data' / 'replay_l90rel'}
U3 = {'train': POLICY / 'pointer_u3/data/id_train.npz', 'val': POLICY / 'pointer_u3/data/id_val.npz'}
LIB = Path(os.environ.get('DEIXIS_BDDL', 'libero_object')).parent
CFB = Path(str(Path(os.environ.get('DEIXIS_BENCH_ROOT', '.')) / 'LIBERO-CF/libero/libero/bddl_files/libero_cf_spatial'))
TABLES = {'kitchen_table', 'living_room_table', 'main_table', 'floor', 'study_table', 'coffee_table'}
FIXTURES = {
    'flat_stove',
    'wooden_cabinet',
    'white_cabinet',
    'kitchen_table',
    'living_room_table',
    'main_table',
    'microwave',
    'wooden_two_layer_shelf',
    'wine_rack',
    'short_cabinet',
    'short_fridge',
    'desk_caddy',
    'basin_faucet',
}
NOUN = {
    'akita_black_bowl': 'black bowl',
    'cookies': 'cookie box',
    'glazed_rim_porcelain_ramekin': 'ramekin',
    'plate': 'plate',
    'flat_stove': 'stove',
    'wooden_cabinet': 'wooden cabinet',
    'white_cabinet': 'white cabinet',
    'wooden_tray': 'tray',
    'chocolate_pudding': 'chocolate pudding',
    'new_salad_dressing': 'salad dressing',
    'salad_dressing': 'salad dressing',
    'basket': 'basket',
    'wine_bottle': 'wine bottle',
    'microwave': 'microwave',
}
DEST = {'plate': 'place it on the plate', 'wooden_tray': 'put it in the tray', 'basket': 'put it in the basket'}
STRIDE_OFF, STRIDE_SYN, MIN_MASK, MARGIN, QPF = 4, 8, 15, 0.03, 3
rng = np.random.default_rng(20261103)


def cls(n):
    return re.sub(r'_\d+$', '', n)


def noun(n):
    return NOUN.get(cls(n), cls(n).replace('_', ' '))


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def bddl_parts(fp):
    s = Path(fp).read_text()
    reg = s.split('(:regions')[1].split('(:objects')[0] if '(:regions' in s else ''
    init = s.split('(:init')[1].split('(:goal')[0]
    goal = s.split('(:goal')[1]
    return ' '.join(reg.split()), ' '.join(init.split()), goal, s


def init_facts(fp):
    _r, init, _g, _s = bddl_parts(fp)
    return [tuple(x.split()) for x in re.findall(r'\(((?:On|In) [^()]*?)\)', init)]


def goal_referent(fp):
    _r, _i, goal, _s = bddl_parts(fp)
    m = re.search(r'\((?:On|In) (\S+) ', goal)
    return m.group(1) if m else None
