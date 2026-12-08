"""Cellular SIR simulator and one-cell transition probabilities."""
import numpy as np
from numba import njit

S, I, R = range(3)


@njit
def observation(z):
    """The report's observation map m(z)."""
    return z == I


@njit
def neighbour_counts(transmitting):
    """k_c counts the transmitting cells across the four shared edges."""
    padded = np.zeros((transmitting.shape[0] + 2, transmitting.shape[1] + 2), dtype=np.int8)
    padded[1:-1, 1:-1] = transmitting
    return (padded[:-2, 1:-1] + padded[2:, 1:-1]
            + padded[1:-1, :-2] + padded[1:-1, 2:])


def simulate(theta, T, seed, side=24, cluster=2):
    """Algorithm 1. Return the SIR grids z_0,...,z_T."""
    theta1, theta2 = theta
    rng = np.random.default_rng(seed)
    z = np.full((T + 1, side, side), S, dtype=np.int16)
    a = (side - cluster) // 2
    z[0, a:a+cluster, a:a+cluster] = I
    for t in range(1, T + 1):
        previous = z[t-1]
        k = neighbour_counts(previous == I)
        infected = (previous == S) & (rng.random((side, side)) < 1 - (1 - theta1)**k)
        recovered = (previous == I) & (rng.random((side, side)) < theta2)
        z[t] = previous
        z[t, infected] = I
        z[t, recovered] = R
    return z


@njit
def K_theta(new, old, k, theta):
    """One entry of the report's cell transition diagram, K_theta(new,old;k)."""
    theta1, theta2 = theta
    if old == S:
        escape = (1 - theta1)**k
        if new == S:
            return escape
        return (1 - escape) if new == I else 0.
    if old == I:
        if new == I:
            return 1 - theta2
        return theta2 if new == R else 0.
    return 1. if old == R and new == R else 0.
