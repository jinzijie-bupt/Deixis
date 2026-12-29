import numpy as np

GATE_RULE = (
    "wrist open iff |ee_uv - target_uv|*256 < R256[ee] + R256[target]; target = place iff last executed close_cmd > 0.5 "
    "and the primitive has a place point, else pick; target missing -> grey; grey = 127"
)


def target_of(closed, place_on):

    return 'place' if (closed and place_on) else 'pick'


def wrist_open(ee_uv, pick_uv, place_uv, closed, place_on, R256):

    role = target_of(bool(closed), bool(place_on))
    tgt = pick_uv if role == 'pick' else place_uv
    if tgt is None or ee_uv is None or not np.all(np.isfinite(tgt)) or not np.all(np.isfinite(ee_uv)):
        return False, role, None
    d = float(np.linalg.norm(np.asarray(ee_uv, np.float64) - np.asarray(tgt, np.float64)) * 256.0)
    return bool(d < float(R256['ee']) + float(R256[role])), role, d


def gate_image(wr, op, gray):

    return wr if op else np.full_like(wr, gray)
