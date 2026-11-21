"""Decode a learned action distribution, with optional coupled sampling.

Using one quantile before and after feasibility conditioning makes a constraint
intervention observable: a mask that removes no action preserves the proposal.
"""
import numpy as np


def choose(probabilities, quantile=None):
    probability=np.asarray(probabilities,dtype=np.float64)
    if probability.ndim!=1 or not np.isfinite(probability).all() or (probability<0).any() or probability.sum()<=0:
        raise ValueError('finite nonnegative action probabilities with positive mass required')
    if quantile is None:return int(probability.argmax())
    if not np.isfinite(quantile) or not 0.<=quantile<1.:raise ValueError('sampling quantile must be in [0,1)')
    cumulative=np.cumsum(probability/probability.sum())
    return min(int(np.searchsorted(cumulative,quantile,side='right')),int(np.flatnonzero(probability)[-1]))
