"""Selectors for the analysis step."""

import random

import numpy as np

from src.lib.core import SEED
from src.lib.labels import TYPES

TOP = 0.20
FLAGS = TYPES + ("any_homograph", "loan", "name")


def row_flags(lab):
    """Non-exclusive flags per training row, as used in the selection table."""
    return dict(
        **{t: lab["homograph_type"] == t for t in TYPES},
        any_homograph=bool(lab["is_homograph"]),
        loan=bool(lab["is_loan"]),
        name=bool(lab["is_name"]),
    )


def top_mask(score, frac=TOP):
    """Rows in the top `frac` by score (highest first; ties broken by row order)."""
    k = int(round(frac * len(score)))
    m = np.zeros(len(score), dtype=bool)
    m[np.argsort(-score, kind="stable")[:k]] = True
    return m


def spelling_halves(pairs, seed=SEED):
    """0/1 per row; halves are formed over distinct spellings, not rows."""
    spellings = sorted({"".join(g) for g, _ in pairs})
    random.Random(seed).shuffle(spellings)
    in_b = set(spellings[len(spellings) // 2 :])
    return np.array(["".join(g) in in_b for g, _ in pairs], dtype=np.int64)


def learnable_unlearned(rl, frac=TOP):
    """Rows in the top `frac` by RL, and only those with RL > 0."""
    return top_mask(rl, frac) & (rl > 0)


def selectors(nll_final, nll_ref):
    rng = np.random.default_rng(SEED)
    return {
        "final NLL": nll_final,
        "reducible loss": nll_final - nll_ref,
        "random": rng.random(len(nll_final)),
    }
