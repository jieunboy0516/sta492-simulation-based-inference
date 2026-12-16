"""Complete-data joint likelihood used in the Figure 13 reference calculation."""
import numpy as np
from numba import njit
from sir.model import I, neighbour_counts, observation
from spir.model import P1, K_theta


@njit
def log_h_theta(theta, x, z, visits, tau):
    """log h_theta(x,z) given z[0]: observation indicators times product of K_theta."""
    for i, t in enumerate(visits):
        if np.any(x[i] != observation(z[t])):
            return -np.inf

    total = 0.
    for t in range(1, len(z)):
        previous = z[t-1]
        k = neighbour_counts((previous == I) | (previous >= P1))
        for row, col in np.ndindex(previous.shape):
            prob = K_theta(z[t, row, col], previous[row, col], k[row, col], theta, tau)
            if prob == 0:
                return -np.inf
            if prob < 1:
                total += np.log(prob)
    return total


@njit
def log_K_at(theta, z, t, row, col, tau):
    """log K_theta(z_t(c), z_{t-1}(c); k_c(z_{t-1})) for the cell c=(row,col) at step t."""
    previous = z[t-1]
    k = 0
    for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
        if 0 <= r < previous.shape[0] and 0 <= c < previous.shape[1]:
            k += (previous[r, c] == I) or (previous[r, c] >= P1)
    return np.log(K_theta(z[t, row, col], previous[row, col], k, theta, tau))


@njit
def log_h_theta_cell(theta, z, row, col, tau):
    """The terms of log h_theta(x,z) that involve the history of cell c=(row,col).

    These are K_theta for c itself and for its four neighbours, whose k counts c,
    at every step. All other factors of h_theta(x,z) do not depend on z(c), and the
    observation indicator is 1 because only visit-compatible histories are offered.
    """
    total = 0.
    for r, c in ((row, col), (row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
        if 0 <= r < z.shape[1] and 0 <= c < z.shape[2]:
            for t in range(1, len(z)):
                total += log_K_at(theta, z, t, r, c, tau)
    return total
