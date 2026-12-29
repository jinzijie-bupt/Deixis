"""Instruction dropout in the pi0.5 trainer."""


def drop_instruction(rng, rate=0.5):
    """Use the fixed prompt for this sample when true."""
    return rng.random() < rate
