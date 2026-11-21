"""Embodiment-derived categorical velocities, shared by expert and actor."""
import numpy as np


def codebook(robot, yaw_candidates=9):
    levels=np.linspace(-1.,1.,yaw_candidates)
    stationary=levels[np.abs(levels)>=robot['minimum_turn']/robot['maximum_turn']-1e-8]
    # Local execution chooses rotate/drive. Task completion and emergency stop
    # belong to the external lifecycle/safety layer, shared with the real Go2.
    return np.array([[0.,w] for w in stationary]+[[1.,w] for w in levels],np.float32)
