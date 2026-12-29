import locations
import csv
import gzip
import io
import json
from functools import lru_cache

ROOT = locations.ROOT


K3 = ("0", "1", "2")
XB, XD, XK = "xvla_finetuned", "xvla_deixis", "xvla_deixis_instruction"
PB, PD, PK = "pi05_finetuned", "pi05_deixis", "pi05_deixis_instruction"
VLB = {
    "X-VLA": ("xvla_finetuned_vlabench", "xvla_deixis_vlabench"),
    "pi0.5": ("pi05_finetuned_vlabench", "pi05_fixed_crop"),
}


@lru_cache(None)
def table(name):
    raw = (ROOT / "data" / "episodes" / f"{name}.csv.gz").read_bytes()
    data = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode("utf-8"))))
    return tuple(data)


def rows(name, seeds=K3, **f):
    out = []
    for r in table(name):
        if seeds is not None and r.get("seed", "") not in seeds:
            continue
        if all((r[k] in v) if isinstance(v, (tuple, list, set)) else r[k] == v for k, v in f.items()):
            out.append(r)
    return out


OBJ = (("bowl", "black bowl"), ("cookie_box", "cookie box"), ("ramekin", "ramekin"))


def object_of(task):
    t = task.split("-", 1)[1]
    if "black_bowl" in t:
        return "bowl"
    if t.startswith("pick_up_the_cookie_box"):
        return "cookie_box"
    if t.startswith("pick_up_the_ramekin"):
        return "ramekin"
    raise ValueError(task)


def negation_tasks():
    data = json.loads((ROOT / 'data/aggregate_counts.json').read_bytes())['groups']['neg_counts']

    def count(arm, t, ptr):

        (block,) = [b for b in data if b['arm'] == arm and b['pointer'] == ptr]
        return sum(v[2] for v in block['counts'] if v[0] == t)

    labels = [f'T{i}' for i in range(1, 10)]
    return {
        pol: [(count(a, t, 'base_pointer'), count(a, t, 'negation_pointer')) for t in labels]
        for pol, a in [('X-VLA', XD), ('pi0.5', PD)]
    }, labels


def conflict():
    """(a): for each run and condition, share of episodes with the pointed bowl / the named bowl / neither on the plate."""
    out = {}
    for arm in (XD, XK, PD, PK):
        out[arm] = {}
        for cond in ("agree", "swap", "mirror"):
            rs = rows("points_vs_words_conflict", arm=arm, condition=cond)
            pb = {r["pointed_bowl"] for r in rs}
            tb = {r["text_bowl"] for r in rs}
            assert len(pb) == len(tb) == 1
            out[arm][cond] = dict(
                n=len(rs),
                points=sum(r["points"] == "1" for r in rs),
                words=sum(r["text"] == "1" for r in rs),
                neither=sum(r["none"] == "1" or r["other"] == "1" for r in rs),
                pointed=pb.pop(),
                named=tb.pop(),
            )
            assert (
                out[arm][cond]["points"] + out[arm][cond]["words"] + out[arm][cond]["neither"] == len(rs)
                or cond == "agree"
            )
    return out
