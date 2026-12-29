import numpy as np

import reference_frame as U

PREFIX2TASK = [
    ('Pick up the mahjong', 'select_mahjong'),
    ('Please pick the poker', 'select_poker'),
    ('Please take the book', 'select_book'),
    ('Please select the painting', 'select_painting'),
    ('Take out the cola', 'select_drink'),
    ('Take out the juice', 'select_drink'),
    ('Take out the jump', 'select_drink'),
    ('Take out the monster', 'select_drink'),
    ('Take out the', 'select_chemistry_tube'),
    ('Insert the', 'insert_flower'),
    ('Add ', 'add_condiment'),
    ('Put the apple', 'select_fruit'),
    ('Put the banana', 'select_fruit'),
    ('Put the orange', 'select_fruit'),
    ('Put the pear', 'select_fruit'),
    ('Put the', 'select_toy'),
]
NEUTRAL = dict(
    add_condiment='Add the condiment to the dish',
    insert_flower='Insert the flower into the vase_seen.',
    select_book='Please take the book',
    select_chemistry_tube='Take out the solution',
    select_drink='Take out the drink from the fridge_open',
    select_fruit='Put the fruit into the plate_seen',
    select_mahjong='Pick up the mahjong',
    select_painting='Please select the painting.',
    select_poker='Please pick the poker',
    select_toy='Put the toy into the giftbox_seen',
)
PLACE_PRIMITIVES = (
    'insert_flower',
    'select_book',
    'select_chemistry_tube',
    'select_fruit',
    'select_mahjong',
    'select_toy',
)
# Median world height (m) of the end effector at the first gripper closure in the official demonstrations.
GRASP_HEIGHT = {
    'add_condiment': 0.8169587,
    'insert_flower': 0.8048326,
    'select_book': 1.1565872,
    'select_chemistry_tube': 0.8987538,
    'select_drink': 0.854404,
    'select_fruit': 0.8000293,
    'select_mahjong': 0.8242494,
    'select_painting': 0.8783648,
    'select_poker': 0.8495479,
    'select_toy': 0.9186198,
}
CFG = U.make_config(crop_frac=2.0, mask_frac=0.0, act_frame='tgt_rel', uv_token='none')


def primitive_of(instr):
    return next(t for p, t in PREFIX2TASK if instr.startswith(p))


def project01(pw, K, E):

    pc = np.linalg.inv(E) @ np.r_[np.asarray(pw, np.float64), 1.0]
    uvw = K @ pc[:3]
    return np.array([uvw[0] / uvw[2] / 480.0, uvw[1] / uvw[2] / 480.0])


def backproject01(uv01, K, E, z0):

    u, v = float(uv01[0]) * 480.0, float(uv01[1]) * 480.0
    d = np.linalg.solve(K, np.array([u, v, 1.0]))
    R, t = E[:3, :3], E[:3, 3]
    dw = R @ d
    s = (z0 - t[2]) / dw[2]
    return t + s * dw


def origin_state(uv01, cam):

    pw = backproject01(uv01, cam['K'], cam['E'], cam['z0'])
    o = pw - cam['base']
    o[2] = 0.0
    return o


def frame_choice(closed, pick01, place01, cam):

    if closed and place01 is not None and np.all(np.isfinite(place01)):
        return place01, origin_state(place01, cam), 'place'
    if closed:
        return pick01, np.zeros(3), 'abs_closed'
    return pick01, origin_state(pick01, cam), 'pick'


def crop224(img224, uv01):

    return U.crop(np.ascontiguousarray(img224), uv01, CFG)
