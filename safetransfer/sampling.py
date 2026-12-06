"""Few-shot samples that keep the class ratio and are nested.

For a fixed seed, the k=100 sample is contained in the k=500 sample, which is contained in the k=2000
sample. Learning curves then show the effect of adding data, not of drawing a different sample.
"""
from __future__ import annotations

import numpy as np


def nested_stratified_sample(labels, k: int, seed: int) -> np.ndarray:
    """Indices of a k-item sample whose positive rate matches `labels` (sorted ascending)."""
    labels = np.asarray(labels)
    n = len(labels)
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    pos = pos[rng.permutation(len(pos))]
    neg = neg[rng.permutation(len(neg))]
    n_pos = int(round(k * len(pos) / n))
    n_pos = min(max(n_pos, 1 if len(pos) else 0), len(pos))
    n_neg = k - n_pos
    if n_neg > len(neg):
        n_neg = len(neg)
        n_pos = k - n_neg
    return np.sort(np.concatenate([pos[:n_pos], neg[:n_neg]]))
