import numpy as np
import pi05_mask as BC2


def wrist(wr, pk, pl, ee, closed):
    tgt, rt = (pl, BC2.R256['place']) if closed else (pk, BC2.R256['pick'])
    op = bool(
        tgt is not None
        and np.all(np.isfinite(tgt))
        and np.linalg.norm(np.asarray(ee) - np.asarray(tgt)) * 256.0 < BC2.R256['ee'] + rt
    )
    if not op:
        wr = np.full_like(wr, BC2.GRAY)
    return wr


def closed(act):
    return bool(act[6] > 0)
