"""Acceptance rule for resampled CF-Object states."""

STAB_XY, DUP_M = 0.02, 0.005
accept_rule = dict(
    stability_xy_m=STAB_XY, wait_steps=10, dup_m=DUP_M, conditions='no CF condition / BDDL goal true after wait'
)
