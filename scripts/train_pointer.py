"""Fine-tune Qwen3-VL on role-labelled pointer shards."""

import argparse
from _entry import invoke

p = argparse.ArgumentParser(description=__doc__)
for flag in ("base", "extra", "manifest", "model", "out"):
    p.add_argument("--" + flag, required=True)
p.add_argument("--negation", help="Folder containing train_w01.npz through train_w04.npz")
p.add_argument("--shard-manifest", help="Negation shard digests indexed by train/<file>")
p.add_argument("--drops", help="Optional training frame exclusions")
p.add_argument("--wording", help="Negation training dictionary")
p.add_argument("--seed", default=0, type=int)
p.add_argument("--steps", default=3000, type=int)
a, extra = p.parse_known_args()
if any((a.negation, a.wording, a.shard_manifest, a.drops)) and not all((a.negation, a.shard_manifest, a.wording)):
    p.error("Use --negation, --shard-manifest and --wording together")
worker = "reword_negation" if a.negation else "train_pointer"
invoke(
    f"pointer/{worker}.py",
    ["train", "--model", a.model, "--out", a.out, "--steps", a.steps, "--seed", a.seed, *extra],
    dict(
        BASE=a.base,
        EXTRA=a.extra,
        MANIFEST=a.manifest,
        NEGATION=a.negation,
        SHARDS=a.shard_manifest,
        DROPS=a.drops,
        WORDING=a.wording,
    ),
)
