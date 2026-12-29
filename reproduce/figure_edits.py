import csv
import gzip
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_data as D  # noqa: E402

APPENDIX = Path(__file__).resolve().parent / "paper/sections" / "appendix.tex"
VARIANTS = (("aff_R", "R"), ("neg_Rp", "not R'"), ("aff_Rp", "R'"), ("neg_R", "not R"))  # row order of tab:e1
H1_BOOT_SEED = 20261130


def _same_bowl(rs):
    """pairs (state, seed, relation) in which the same bowl ends on the plate under R and under not R (and R', not R')."""
    by = {(r["episode_id"].rsplit("__", 1)[0], r["seed"], r["variant"]): r for r in rs}
    k = n = 0
    for (e, s, v), r in by.items():
        for a, b in (("aff_R", "neg_R"), ("aff_Rp", "neg_Rp")):
            if v == a:
                q = by[(e, s, b)]
                n += 1
                # success = the instructed bowl, biased = the other bowl of the pair (two bowls on the table)
                k += (r["success"] == "1" and q["biased"] == "1") or (r["biased"] == "1" and q["success"] == "1")
    return k, n


def paired_negation():
    """{pol: {role: {variant: (k, n), 'same': (k, n)}}}, roles base / deixis / instr, three seeds, 270 episodes per cell."""
    xb = [r for r in D.rows("data_matched_xvla_baseline", arm="xvla_finetuned", set="paired_negation")]
    arms = {
        "X-VLA": (
            ("base", xb),
            ("deixis", D.rows("paired_negation_updated", arm=D.XD)),
            ("instr", D.rows("paired_negation_updated", arm=D.XK)),
        ),
        "pi0.5": (
            ("base", D.rows("paired_negation", arm=D.PB)),
            ("deixis", D.rows("paired_negation_updated", arm=D.PD)),
            ("instr", D.rows("paired_negation_updated", arm=D.PK)),
        ),
    }
    out = {}
    for pol, roles in arms.items():
        out[pol] = {}
        for role, rs in roles:
            assert len(rs) == 1080 and all(r["pointer"] in ("negation_pointer", "none") for r in rs), (
                pol,
                role,
                len(rs),
            )
            c = {}
            for v, _ in VARIANTS:
                sub = [r for r in rs if r["variant"] == v]
                c[v] = (sum(r["success"] == "1" for r in sub), len(sub))
                assert c[v][1] == 270, (pol, role, v)
            c["same"] = _same_bowl(rs)
            assert c["same"][1] == 540
            out[pol][role] = c
    return out


# ---------------------------------------------------------------- Figure 4 (b): three identical bowls (tab:h1)


LANGS = (("en", "English"), ("es", "Spanish"), ("zh", "Chinese"), ("de", "German"))


def translation():
    records = D.ROOT / 'data'
    with gzip.open(records / 'episodes/language_validation.csv.gz', 'rt', encoding='utf8') as f:
        runs = list(csv.DictReader(f))
    with gzip.open(records / 'pointer_accuracy/language_pick.csv.gz', 'rt', encoding='utf8') as f:
        picks = list(csv.DictReader(f))
    result = {}
    for pol in ('pointer', 'X-VLA', 'pi0.5'):
        result[pol] = {}
        for lang, _ in LANGS:
            cells = {}
            for role, p in [('before', 'before'), ('after', 'multi0')]:
                if pol == 'pointer':
                    v = [int(x['hit']) for x in picks if x['pointer'] == p and x['lang'] == lang and x['kind'] == 'cf']
                else:
                    v = [
                        int(x['success'])
                        for x in runs
                        if x['pointer'] == p and x['lang'] == lang and x['policy'] == pol
                    ]
                cells[role] = (sum(v), len(v))
            result[pol][lang] = cells
    return result
