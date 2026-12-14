"""Cellular SPIR simulator. Transmission can occur before symptoms appear."""
import numpy as np
from numba import njit
from sir import model as sir
from sir.model import S, I, R

P1 = 3  # P_j is encoded as P1 + j - 1.


def simulate(theta, T, tau, seed, side=24, cluster=2, symptomatic_seeds=True):
    """Extend SIR by tau pre-symptomatic steps. Return z_0,...,z_T."""
    if tau == 0:
        return sir.simulate(theta, T, seed, side, cluster)
    theta1, theta2 = theta
    rng = np.random.default_rng(seed)
    z = np.full((T + 1, side, side), S, dtype=np.int16)
    a = (side - cluster) // 2
    z[0, a:a+cluster, a:a+cluster] = I if symptomatic_seeds else P1
    for t in range(1, T + 1):
        previous = z[t-1]
        k = sir.neighbour_counts((previous == I) | (previous >= P1))
        infected = (previous == S) & (rng.random((side, side)) < 1 - (1 - theta1)**k)
        recovered = (previous == I) & (rng.random((side, side)) < theta2)
        z[t] = previous
        z[t, infected] = P1
        z[t, recovered] = R
        z[t, previous >= P1] += 1
        z[t, previous == P1 + tau - 1] = I
    return z


@njit
def K_theta(new, old, k, theta, tau):
    """SPIR adds S -> P_1 and deterministic P_1 -> ... -> P_tau -> I."""
    if tau == 0 or old == I or old == R:
        return sir.K_theta(new, old, k, theta)
    if old == S:
        escape = (1 - theta[0])**k
        if new == S:
            return escape
        return (1 - escape) if new == P1 else 0.
    next_stage = I if old == P1 + tau - 1 else old + 1
    return 1. if new == next_stage else 0.
