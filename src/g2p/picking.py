import numpy as np

METHODS = ("random", "loss", "rl", "rl_threshold")


def pools(n, size, rng):
    """Endless pools of row indices, drawn without replacement within each pass.
    The incomplete pool at the end of a pass is dropped."""
    size = min(size, n)
    while True:
        order = rng.permutation(n)
        for k in range(0, n - size + 1, size):
            yield order[k : k + size]


def pick(method, loss, il, k, threshold, min_rows):
    """Positions in the pool to train on.

    random:       the first k (pools are already shuffled; loss and il are unused)
    loss:         the k highest training losses
    rl:           the k highest RL = loss - IL
    rl_threshold: as rl, but only rows with RL > threshold; none at all if
                  fewer than min_rows pass, so the step is skipped"""
    if method == "random":
        return np.arange(k)
    score = loss if method == "loss" else loss - il
    top = np.argsort(-score, kind="stable")[:k]
    if method == "rl_threshold":
        top = top[score[top] > threshold]
        if len(top) < min_rows:
            top = top[:0]
    return top
