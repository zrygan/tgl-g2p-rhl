"""Paired tests between two sets of predictions."""

import math

import numpy as np


def mcnemar_exact(gained, lost):
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    return min(1.0, 2 * tail / 2**n)


def bootstrap_per_diff(a, b, resamples=10_000, seed=0):
    """PER(a) - PER(b) in points, with a 95% interval over test words.

    a, b: [seeds, words, 2] arrays of (edit distance, reference length). The same
    words are resampled for both, and the PER is averaged over seeds. The interval
    covers the choice of test words, not the choice of training seed."""
    rng = np.random.default_rng(seed)

    def per(x, idx):
        s = x[:, idx].sum(1)
        return (100 * s[:, 0] / s[:, 1]).mean()

    words = a.shape[1]
    point = per(a, np.arange(words)) - per(b, np.arange(words))
    diffs = []
    for _ in range(resamples):
        idx = rng.integers(0, words, words)
        diffs.append(per(a, idx) - per(b, idx))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)
