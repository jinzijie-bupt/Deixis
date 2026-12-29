"""Train the masked pi0.5 policy with the close-up and gated wrist."""

import argparse
from _entry import invoke

p = argparse.ArgumentParser(description=__doc__)
for flag in ("model", "out", "cache", "cameras", "replay-meta"):
    p.add_argument("--" + flag, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--camera-sha256", help="Expected SHA-256 of a separate camera cache")
a, extra = p.parse_known_args()
if a.camera_sha256:
    import os
    import re

    if not re.fullmatch("[0-9a-fA-F]{64}", a.camera_sha256):
        p.error("--camera-sha256 must contain 64 hex digits")
    os.environ["DEIXIS_CAMERA_DIGEST"] = a.camera_sha256.lower()
invoke(
    "pi05/train_pi05.py",
    [
        "--arm",
        "mask_crop",
        "--out",
        a.out,
        "--weights",
        a.model,
        "--micro_bs",
        4,
        "--precision",
        "bf16",
        "--wrist_gate",
        "overlap",
        "--seed",
        a.seed,
        "--steps",
        a.steps,
        *extra,
    ],
    dict(WORK_ROOT=a.out, CACHE=a.cache, CAMERAS=a.cameras, REPLAY_META=a.replay_meta),
)
