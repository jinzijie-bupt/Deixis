"""Instruction dropout in the X-VLA trainer."""

import torch


def drop_instruction(batch_size, generator, rate=0.5):
    """Mask of the samples that receive the fixed prompt."""
    return torch.rand(batch_size, generator=generator) < rate
