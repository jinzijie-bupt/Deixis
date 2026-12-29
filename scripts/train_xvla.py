"""Train the target-relative X-VLA policy on four replay sources."""

import argparse
from _entry import invoke

p = argparse.ArgumentParser(description=__doc__)
for flag in (
    "model",
    "out",
    "object",
    "libero90",
    "spatial",
    "relational",
    "cache",
    "depth",
    "camera",
    "audit",
    "protocol",
    "splits",
    "bddl",
):
    p.add_argument("--" + flag, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=3000)
a, extra = p.parse_known_args()
invoke(
    "xvla/train_xvla.py",
    [
        "--arm",
        "xvla_deixis",
        "--seed",
        a.seed,
        "--steps",
        a.steps,
        "--out",
        a.out,
        "--model_dir",
        a.model,
        "--u1",
        1,
        "--u2",
        1,
        "--u2_root",
        a.libero90,
        "--obj_weight",
        0.24,
        "--u2_weight",
        0.15,
        "--s_data",
        a.spatial + "@0.32",
        "--s_data",
        a.relational + "@0.12",
        "--ptr_cache",
        a.cache,
        "--depth_sidecar",
        a.depth,
        "--depth_z",
        1,
        "--place_frame",
        1,
        "--warp_p",
        0.5,
        "--warp_rmax",
        0.12,
        "--wrist_drop_warp",
        1,
        "--crop_frac",
        2,
        "--mask_frac",
        0,
        *extra,
    ],
    dict(
        WORK_ROOT=a.out,
        OBJECT=a.object,
        CAMERA_JSON=a.camera,
        CF_AUDIT=a.audit,
        PROBE_PROTOCOL=a.protocol,
        SPLITS=a.splits,
        BDDL=a.bddl,
    ),
)
