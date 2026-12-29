import collections
import csv
import gzip
import hashlib
import io
import random
import re
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figure_data as D

import aggregate_counts as history

SECTIONS = Path(__file__).resolve().parent / "paper/sections"
pi05_deixis_vlabench_TABLE = D.ROOT / "data/episodes" / "vlabench_cf_test_80_99_pi05_deixis_vlabench.csv.gz"
pi05_deixis_vlabench_SHA = "b02b1ad09908b03dbf39a1d1ce883ef51c5f971f17ca3e844ddb00462a2da5a1"
VLB_PI05_ARM = "pi05_deixis_vlabench"
VLB_ARMS = {
    "X-VLA": ("xvla_finetuned_vlabench", "xvla_deixis_vlabench"),
    "pi0.5": ("pi05_finetuned_vlabench", VLB_PI05_ARM),
}  # (baseline, Deixis)
CFF = ("CF-ID", "CF-REL", "CF-NEG")
XB, XD, PB, PD = D.XB, D.XD, D.PB, D.PD


def r1(x):
    """one decimal, half-up (away from zero on ties), from an exact ratio"""
    x = Fraction(x)
    s = -1 if x < 0 else 1
    q = int(abs(x) * 10 + Fraction(1, 2))
    return s * q / 10


def notcag(r):
    return "cag" not in r["variant"]


PTR_SETS = {
    "CF-Spatial": ("base_second_spatial", "base_third_spatial"),
    "CF-Object": ("base_second_object", "base_third_object"),
}


def _ptr_table(name):
    return D.rows(name)


def _state_key(r):
    m = re.search(r"T?t?(\d+)__(?:e|k)(\d+)$", r["episode_id"])
    return int(m.group(1)), int(m.group(2)), r["seed"]


def three_pointers(rows, st, pol):
    """first-pointer rows plus copies of them carrying the outcome of the second and third pointer (cluster ids unchanged)"""
    out = [dict(r, ptr="1") for r in rows]
    for j, name in enumerate(PTR_SETS[st]):
        e = {
            (int(r["task_id"].lstrip("T")), int(r["initial_state"]), r["seed"]): r["success"]
            for r in _ptr_table(name)
            if r["policy"] == pol
        }
        assert set(e) == {_state_key(r) for r in rows} and len(e) == len(rows), (st, pol, name)
        out += [dict(r, ptr=str(j + 2), success=e[_state_key(r)]) for r in rows]
    return out


def cf_by_task():
    """{policy: [dict(task_id, layout, object, base=(k, n), deixis=(k, n))] sorted by layout}, CF-Spatial test 70-79, three policy seeds, Deixis with three pointer seeds"""
    out = {}
    for pol, (b, d) in (("X-VLA", (XB, XD)), ("pi0.5", (PB, PD))):
        R = {
            role: [r for r in D.rows("test_cf_spatial_70_79", arm=arm) if notcag(r)]
            for role, arm in (("base", b), ("deixis", d))
        }
        R["deixis"] = three_pointers(R["deixis"], "CF-Spatial", pol)
        tasks = sorted({(r["task_id"], r["task"]) for r in R["deixis"]}, key=lambda t: int(t[1].split("-")[0]))
        assert len(tasks) == 15 and {(r["task_id"], r["task"]) for r in R["base"]} == set(tasks)
        out[pol] = []
        for tid, task in tasks:
            row = dict(task_id=tid, layout=int(task.split("-")[0]), object=D.object_of(task), task=task)
            for role in ("base", "deixis"):
                sub = [r for r in R[role] if r["task_id"] == tid]
                assert len(sub) == (90 if role == "deixis" else 30), (pol, role, tid, len(sub))
                row[role] = (sum(r["success"] == "1" for r in sub), len(sub))
            out[pol].append(row)
    return out


# ------------------------------------------------------------------------------------------------ Figure 3(b): bootstrap rows of tab:ci
def _pairs(A, B, field="success"):
    if A and "ptr" in A[0]:  # three pointers: pair each with the same baseline episode
        return [
            p
            for j in ("1", "2", "3")
            for p in _pairs([{k: v for k, v in r.items() if k != "ptr"} for r in A if r["ptr"] == j], B, field)
        ]
    a = {(r["seed"], r["episode_id"]): r for r in A}
    b = {(r["seed"], r["episode_id"]): r for r in B}
    ks = sorted(set(a) & set(b))
    assert len(ks) == len(a) == len(b), ("unpaired episodes", len(a), len(b), len(ks))
    return [(a[k], int(a[k][field]), int(b[k][field])) for k in ks]


def _boot(P_, cluster, seed=20261130, n=10000):
    g = collections.defaultdict(list)
    for r, x, y in P_:
        g[cluster(r)].append(x - y)
    ks = sorted(g)
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        s = [g[ks[rng.randrange(len(ks))]] for _ in ks]
        S, N = sum(map(sum, s)), sum(map(len, s))
        bs.append((100.0 * S / N, S, N))
    bs.sort(key=lambda t: t[0])
    lo, hi = bs[249], bs[9749]
    return Fraction(100 * lo[1], lo[2]), Fraction(100 * hi[1], hi[2]), len(ks)


def _row_libero(A, B, task):
    if "cluster_size" in A[0]:
        return history.contrast(A, B)
    P_ = _pairs(A, B)
    d = Fraction(100 * sum(x - y for _, x, y in P_), len(P_))
    seeds = []
    for k in D.K3:
        Q = [p for p in P_ if p[0]["seed"] == k]
        seeds.append(Fraction(100 * sum(x - y for _, x, y in Q), len(Q)))
    sl, sh, ns = _boot(P_, lambda r: r["episode_id"])
    tl, th, nt = _boot(P_, task)
    return dict(d=d, seeds=tuple(seeds), states=(sl, sh), tasks=(tl, th), n_pairs=len(P_), n_states=ns, n_tasks=nt)


@lru_cache(None)
def _b5_table():
    raw = pi05_deixis_vlabench_TABLE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == pi05_deixis_vlabench_SHA, "pi05_deixis_vlabench episode table changed"
    return tuple(csv.DictReader(io.StringIO(gzip.decompress(raw).decode("utf-8"))))


def _vlb_rows(arm, families=CFF):
    if arm == "pi05_deixis_vlabench":
        return [r for r in _b5_table() if r["family"] in families and r["seed"] in D.K3]
    return D.rows("vlabench_cf_test_80_99", arm=arm, family=families)


def _vlb_boot(P2, cl, n=10000):
    groups = {}
    for k in sorted(P2):
        groups.setdefault(cl(k), []).append(P2[k])
    G = list(groups.values())
    rng = random.Random(0)
    out = []
    for _ in range(n):
        x = y = m = 0
        for _ in G:
            for p_, q_ in G[rng.randrange(len(G))]:
                x += p_
                y += q_
                m += 1
        out.append((100.0 * (x - y) / m, x - y, m))
    out.sort(key=lambda t: t[0])
    lo, hi = out[int(0.025 * n)], out[int(0.975 * n) - 1]
    return Fraction(100 * lo[1], lo[2]), Fraction(100 * hi[1], hi[2]), len(G)


def _row_vlb(pol, field="correct_first_grasp", *, deixis=None):
    b, d = VLB_ARMS[pol]
    if deixis is not None:
        d = deixis
    key = lambda r: (r["family"], r["primitive"], int(r["k"]), int(r["seed"]))  # noqa: E731
    A = {key(r): int(r[field]) for r in _vlb_rows(d)}
    B = {key(r): int(r[field]) for r in _vlb_rows(b)}
    assert set(A) == set(B) and len(A) == 900, ("unpaired VLABench episodes", len(A), len(B))
    P2 = {k: (A[k], B[k]) for k in A}
    dd = Fraction(100 * sum(x - y for x, y in P2.values()), len(P2))
    seeds = tuple(
        Fraction(100 * sum(x - y for k, (x, y) in P2.items() if k[3] == s), sum(1 for k in P2 if k[3] == s))
        for s in (0, 1, 2)
    )
    sl, sh, ns = _vlb_boot(P2, lambda k: k[:3])
    tl, th, nt = _vlb_boot(P2, lambda k: k[:2])
    return dict(d=dd, seeds=seeds, states=(sl, sh), tasks=(tl, th), n_pairs=len(P2), n_states=ns, n_tasks=nt)


def _pro40(table, arm, cell):
    if table == "pro_counts":
        return history.rows(table, arm=arm, cell=cell)
    return [r for r in D.rows(table, arm=arm, cell=cell) if 40 <= int(r["initial_state"]) <= 49]


CI_SETS = (
    "CF-Spatial",
    "CF-Object",
    "Negation, third set",
    "PRO-spatial plate",
    "PRO-spatial goal",
    "VLABench, first grasp",
)


@lru_cache(None)
def _neg3(pol):

    import negation

    return (
        [dict(r, ptr=str(i)) for i, k in enumerate(negation.NEW, 1) for r in negation.rows('method', pol, k)],
        negation.rows('ft', pol, 'no_pointer'),
    )


def ci_rows():
    """{(set, policy): dict(d, seeds, states, tasks, n_pairs, n_states, n_tasks)}, every printed cell asserted against tab:ci"""
    tk = lambda r: r["task_id"]  # noqa: E731
    tn = lambda r: r["task"]  # noqa: E731
    C70, CFO2, NEG2, B2T = (
        "test_cf_spatial_70_79",
        "test_cf_object_resampled",
        "test_negation_second",
        "data_matched_xvla_baseline",
    )
    R = {}
    R[("CF-Spatial", "X-VLA")] = _row_libero(
        three_pointers(D.rows(C70, arm=XD), "CF-Spatial", "X-VLA"), [r for r in D.rows(C70, arm=XB) if notcag(r)], tk
    )
    R[("CF-Object", "X-VLA")] = _row_libero(
        three_pointers(
            D.rows("instruction_dropout_test", arm=XD, set="cf_object_test_resampled"), "CF-Object", "X-VLA"
        ),
        D.rows(B2T, set="cf_object_test_resampled"),
        tk,
    )
    R[("Negation, third set", "X-VLA")] = _row_libero(*_neg3("x"), tk)
    for nm, cell in (("PRO-spatial plate", "spa_swap"), ("PRO-spatial goal", "spa_task_bddl")):
        R[(nm, "X-VLA")] = _row_libero(_pro40("pro_counts", XD, cell), _pro40(B2T, XB, cell), tn)
        R[(nm, "pi0.5")] = _row_libero(
            _pro40("libero_pro_official_updated", PD, cell), _pro40("libero_pro_official", PB, cell), tn
        )
    R[("CF-Spatial", "pi0.5")] = _row_libero(
        three_pointers(D.rows(C70, arm=PD), "CF-Spatial", "pi0.5"), [r for r in D.rows(C70, arm=PB) if notcag(r)], tk
    )
    R[("CF-Object", "pi0.5")] = _row_libero(
        three_pointers(D.rows(CFO2, arm=PD), "CF-Object", "pi0.5"), D.rows(CFO2, arm=PB), tk
    )
    R[("Negation, third set", "pi0.5")] = _row_libero(*_neg3("pi"), tk)
    for pol in ("X-VLA", "pi0.5"):
        R[("VLABench, first grasp", pol)] = _row_vlb(pol)
    return R


# ------------------------------------------------------------------------------------------------ Figure 3(c): VLABench outcomes
VKIND = (("CF-ID", "rare object"), ("CF-REL", "relational"), ("CF-NEG", "negated"))


def _vlb_counts(arm, family):
    rs = _vlb_rows(arm, (family,))
    ins = [r for r in rs if r["correct_first_grasp"] == "1"]
    assert all(r["first_stable_grasp"] != "" for r in ins)
    c = dict(
        n=len(rs),
        instructed=len(ins),
        done=sum(r["success"] == "1" for r in ins),
        other=sum(r["first_stable_grasp"] != "" and r["correct_first_grasp"] != "1" for r in rs),
        none=sum(r["first_stable_grasp"] == "" for r in rs),
        success=sum(r["success"] == "1" for r in rs),
    )
    assert c["instructed"] + c["other"] + c["none"] == c["n"] == 300, (arm, family, c)
    return c


def vlb_outcomes4():
    """{policy: {kind: {role: dict(done, instructed, other, none, n, success)}}} and pooled completion after a correct first grasp
    {policy: {role: (k, n)}}; done = first stable grasp on the instructed object and task success."""
    out, comp = {}, {}
    for pol, (b, d) in VLB_ARMS.items():
        out[pol], comp[pol] = {}, {}
        for role, arm in (("base", b), ("deixis", d)):
            kk = nn = 0
            for fam, kind in VKIND:
                c = _vlb_counts(arm, fam)
                out[pol].setdefault(kind, {})[role] = c
                kk += c["done"]
                nn += c["instructed"]
            comp[pol][role] = (kk, nn)
    return out, comp


# ------------------------------------------------------------------------------------------------ Figure 6: robustness
NOISE_V = ("none", "px4", "px8")


def _rate(rs):
    assert rs
    return Fraction(100 * sum(r["success"] == "1" for r in rs), len(rs))


def robust():
    """noise: {policy: dict(sigma0=None column, px4, px8, rerun=(unperturbed episodes again), n)}; para: {row: [(succ, wrong, n) x 4]}"""
    RB = "robustness_dev_seed0"
    none = {
        "X-VLA": D.rows("dev_xvla_updated", seeds=("0",), arm=XD, cell="cf_spatial"),
        "pi0.5": D.rows("dev_pi05_updated", seeds=("0",), arm=PD, cell="cf_spatial", variant="wrist gated; crop"),
    }
    noise = {}
    for pol, arm in (("X-VLA", XD), ("pi0.5", PD)):
        v = dict(sigma0=_rate(none[pol]), n0=len(none[pol]))
        for var in ("px4", "px8", "none"):
            rs = D.rows(RB, set="pointer_noise", arm=arm, variant=var)
            assert len(rs) == 600, (pol, var, len(rs))
            v["rerun" if var == "none" else var] = _rate(rs)
        assert v["n0"] == 600, v["n0"]
        noise[pol] = v

    def orig(arm):
        t, f = {
            XD: ("dev_xvla_updated", {}),
            XB: ("dev_xvla_updated", {}),
            PD: ("dev_pi05_updated", dict(variant="wrist gated; crop")),
            PB: ("dev_pi05", {}),
        }[arm]
        return [
            r
            for r in D.rows(t, seeds=("0",), arm=arm, cell="cf_spatial", **f)
            if D.object_of(r["task"]) == "bowl" and int(r["initial_state"]) < 20
        ]

    para = {}
    for row, arm in (
        ("X-VLA, fine-tuned", XB),
        ("X-VLA, Deixis", XD),
        ("pi0.5, fine-tuned", PB),
        ("pi0.5, Deixis", PD),
    ):
        cells = []
        for v in ("orig", "L", "S", "F"):
            rs = orig(arm) if v == "orig" else D.rows(RB, set="paraphrase", arm=arm, variant=v)
            assert len(rs) == 100, (row, v, len(rs))
            cells.append((sum(r["success"] == "1" for r in rs), sum(r["biased"] == "1" for r in rs), len(rs)))
        para[row] = cells
    return noise, para
