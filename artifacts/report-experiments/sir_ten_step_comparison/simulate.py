"""Simulate cellular SIR outbreaks and reduce each to its sufficient statistics.

Setup: the report's 24x24 grid, 2x2 seed and T=10, visited at every step t=1,...,10. The maps x_1,...,x_10
then determine every z_t, so the likelihood prod_t h_theta(z_t | z_{t-1}) is available in closed form.
Run: python simulate.py    Writes: simulations.npz
"""
from pathlib import Path
import sys
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import I, R, S, neighbour_counts, observation, simulate

T = 10
N_TRAIN, N_VALID, N_TEST = 65536, 8192, 200
BANK_SEED = 20261213
OBSERVATIONS = HERE.parent / "observation_schedules/visits5_10/observations.npz"  # the outbreak of report Figure 13(a)
STATISTICS = ("infected, k=1", "infected, k=2", "infected, k=3", "infected, k=4",
              "failed transmission attempts", "recoveries", "infectious steps without recovery")


@njit
def statistics(z):
    """s(x). Given s, the likelihood of z_1,...,z_T does not depend on anything else about the outbreak."""
    s = np.zeros(7)
    for t in range(1, len(z)):
        k = neighbour_counts(z[t-1] == I)
        for i in range(z.shape[1]):
            for j in range(z.shape[2]):
                if z[t-1, i, j] == S:
                    if z[t, i, j] == I:
                        s[k[i, j] - 1] += 1
                    else:
                        s[4] += k[i, j]
                elif z[t-1, i, j] == I:
                    s[5 if z[t, i, j] == R else 6] += 1
    return s


if __name__ == "__main__":
    rng = np.random.default_rng(BANK_SEED)
    n = N_TRAIN + N_VALID + N_TEST
    theta = rng.uniform(size=(n, 2))
    seeds = rng.integers(0, 2**32, n)
    s = np.array([statistics(simulate(theta[i], T, seeds[i])) for i in range(n)])
    with np.load(OBSERVATIONS) as saved:
        truth = saved["truth"]
        z = simulate(truth, T, int(saved["seed"]))
        assert (observation(z[saved["visits"]]) == saved["sir_observed"]).all()
    np.savez_compressed(HERE / "simulations.npz", theta=theta, s=s, n_train=N_TRAIN, n_valid=N_VALID,
                        observed=statistics(z), truth=truth, names=STATISTICS, bank_seed=BANK_SEED)
    print(dict(zip(STATISTICS, statistics(z))))
