"""Test the test: do the shuffles sample the null they claim, on cases with a known answer?

Swap kernel: on 4 neurons with in/out degree 1 and no self loops there are exactly 9 wirings
(the derangements of 4), all equally likely under the null. Draw native uniformly from them,
run native -> hub -> draws, and rank a statistic. If the procedure is exact, a 5% test rejects
about 5% of the time. Run once on the raw kernel (many draws) and once through shuffle_wiring
(production seeds, hub selection and caching).

Permutations: on a tiny graph with distinct counts every allowed permutation is enumerable;
draws through shuffle_wiring must hit each one equally often (a sampler that never shuffles fails).
"""
from collections import Counter
from itertools import permutations
from math import factorial

import numpy as np
import pytest
from scipy.stats import chi2

pytest.importorskip("numba")       # the swap kernel needs numba; skip (not error) where it is not installed

from wiring import Connectome, shuffle_wiring  # noqa: E402
from wiring import rewire  # noqa: E402
from wiring.rewire import run_leg, swap_groups  # noqa: E402

DERANGEMENTS = [p for p in permutations(range(4)) if all(p[i] != i for i in range(4))]
PRE = np.arange(4)
GROUPS = swap_groups(np.zeros(4, np.int64), np.ones(4, np.int64))


def _reciprocal(post):
    return int(sum(post[post[i]] == i for i in range(4)))


def _rank_reject(t0, t, rng, alpha_rank):
    """Randomized-tie rank of t0 from the top among t0 and t; reject if within the top alpha_rank."""
    greater, ties = int((t > t0).sum()), int((t == t0).sum())
    return greater + 1 + int(rng.integers(0, ties + 1)) <= alpha_rank


def test_there_are_nine_states():
    assert len(DERANGEMENTS) == 9


def test_swap_transition_matrix_is_symmetric_and_connected():
    index = {p: i for i, p in enumerate(DERANGEMENTS)}
    reps = 4000
    T = np.zeros((9, 9))
    for i, p in enumerate(DERANGEMENTS):
        for s in range(reps):
            q, _ = run_leg(PRE, np.array(p), GROUPS, 4, 1, s)
            T[i, index[tuple(q)]] += 1
    P = T / reps
    assert np.allclose(P, P.T, atol=0.03)
    reach = (P > 0).astype(int)
    for _ in range(9):
        reach = ((reach @ reach) > 0).astype(int)
    assert reach.all()


def test_besag_clifford_kernel_rejects_at_nominal_rate():
    rng = np.random.default_rng(1)
    reps, B, steps = 2000, 99, 2
    rejects = 0
    for _ in range(reps):
        native = np.array(DERANGEMENTS[rng.integers(9)])
        hub, _ = run_leg(PRE, native, GROUPS, 4, steps, int(rng.integers(2**32)))
        t = np.array([_reciprocal(run_leg(PRE, hub, GROUPS, 4, steps, int(rng.integers(2**32)))[0])
                      for _ in range(B)])
        rejects += _rank_reject(_reciprocal(native), t, rng, alpha_rank=5)
    assert 0.035 <= rejects / reps <= 0.065, rejects / reps


def test_besag_clifford_through_shuffle_wiring():
    rng = np.random.default_rng(5)
    reps, B = 1000, 19
    rejects = 0
    try:
        for r in range(reps):
            native = DERANGEMENTS[rng.integers(9)]
            con = Connectome.from_arrays(PRE, native, [1] * 4, [1] * 4, [0] * 4)
            t0 = _reciprocal(np.array(native))
            t = []
            for d in range(B):
                c = shuffle_wiring(con, "degree", seed=r, draw=d, sweeps=0.5).W.tocoo()
                post = np.empty(4, int)
                post[c.row] = c.col
                t.append(_reciprocal(post))
            rejects += _rank_reject(t0, np.array(t), rng, alpha_rank=1)
    finally:
        rewire._HUBS.clear()
    assert 0.03 <= rejects / reps <= 0.07, rejects / reps


TINY = Connectome.from_arrays([0, 0, 0, 1, 2], [1, 2, 3, 2, 3], [1, 2, 3, 4, 5], [1, -1, 1, 1], [0, 1, 1, 2])


@pytest.mark.parametrize("kind, n_outcomes", [
    ("within_neuron", factorial(3)),   # neuron 0's three counts; the others have one edge each
    ("sign", factorial(4)),            # the four counts from excitatory sources 0 and 2
    ("full", factorial(5)),            # all five signed weights
])
def test_permutation_kinds_hit_every_outcome_uniformly(kind, n_outcomes):
    per_outcome = 60
    seen = Counter()
    for d in range(per_outcome * n_outcomes):
        seen[tuple(shuffle_wiring(TINY, kind, seed=11, draw=d).W.data.tolist())] += 1
    assert len(seen) == n_outcomes
    counts = np.array(list(seen.values()))
    stat = ((counts - per_outcome) ** 2 / per_outcome).sum()
    assert stat < chi2.ppf(0.999, n_outcomes - 1), stat
