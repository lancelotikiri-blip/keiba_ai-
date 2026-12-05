"""ワイド確率（Harville）の検算。"""
import itertools

import numpy as np

from keiba_ai.wide import harville_pair_top3


def brute(p):
    n = len(p)
    M = np.zeros((n, n))
    for a, b, c in itertools.permutations(range(n), 3):
        pr = p[a] * p[b] / (1 - p[a]) * p[c] / (1 - p[a] - p[b])
        for i, j in itertools.combinations((a, b, c), 2):
            M[i, j] += pr
            M[j, i] += pr
    return M


def test_harville_matches_bruteforce():
    p = np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
    assert np.allclose(harville_pair_top3(p), brute(p))


def test_pair_probs_sum_to_three():
    # 3着以内のペアは毎レース3組なので、全ペアの確率の合計は3
    p = np.random.default_rng(0).dirichlet(np.ones(12))
    M = harville_pair_top3(p)
    assert abs(np.triu(M, 1).sum() - 3) < 1e-6
