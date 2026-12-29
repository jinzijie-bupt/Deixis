"""Shared X-VLA training settings and replay selection."""

import hashlib
import os
from pathlib import Path

import xvla_point_module_data as XB

CODE = Path(__file__).resolve().parent
DATA_SPEC = os.environ.get('DEIXIS_OBJECT', 'object') + '@1.0#suite=libero_object'
INITIALS = '10-39'

_BasePolicy = XB.Policy
assert _BasePolicy.__name__ == "Policy"


class TrainedPolicy(_BasePolicy):
    def reasons(self, s, task, slot_code):
        r = _BasePolicy.reasons(self, s, task, slot_code)
        if int(task) != int(s):
            r.append('policy_nontarget')
        return r


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


RECIPE = [
    '--mode',
    'full',
    '--batch_size',
    '16',
    '--grad_accum',
    '2',
    '--initials',
    INITIALS,
    '--steps',
    '3000',
    '--lr',
    '1e-4',
    '--lr_coef',
    '0.1',
    '--warmup_steps',
    '300',
    '--log_every',
    '20',
    '--num_workers',
    '4',
    '--mem_cap_mib',
    '68000',
    '--owned_cap_mib',
    '71000',
    '--resume_every',
    '250',
]
POINT = ['--ptr_type', 'equiv', '--mr', '0', '--lam_ptr', '1.0', '--lam_mr', '1.0', '--ptr_readout', 'peak']


def train_args(base_off, seed, out):
    extra = ['--point_module_mode', 'off', '--mr', '0'] if base_off else ['--point_module_mode', 'oracle'] + POINT
    return ['--data', DATA_SPEC] + RECIPE + ['--seed', str(seed), '--out', str(out)] + extra
