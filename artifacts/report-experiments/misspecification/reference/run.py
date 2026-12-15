"""Figure 13 reference posterior: uniform prior times h_theta(x,z), sampled by Gibbs.

Each Gibbs iteration has three steps.

1. z | theta, x. Every cell whose history the visits do not determine draws its
   whole history, in random order. The candidates are its visit-compatible
   histories (hidden_paths.py). Their probabilities are proportional to
   h_theta(x,z) with the other cells held fixed. Only the factors that involve
   that cell change (likelihood.log_h_theta_cell).
2. n | z, theta. Each infection S -> P_1 (or S -> I when tau = 0) with k
   transmitting neighbours has the factor 1 - (1 - theta1)^k in h_theta. That
   factor is the probability that at least one of k Binomial(k, theta1)
   transmission attempts succeeds. Draw the number of successes n from
   Binomial(k, theta1) conditioned on n >= 1. This auxiliary count does not
   change the posterior of (theta, z) and makes step 3 conjugate.
3. theta | z, n. Under the Uniform(0,1)^2 prior,
   theta1 ~ Beta(1 + successful attempts, 1 + failed attempts), counting failed
   attempts on S -> S steps (k each) and at infections (k - n each), and
   theta2 ~ Beta(1 + I -> R steps, 1 + I -> I steps).

Input: ../results/observations.npz from ../observations.py.
Output: sir-draws.npz and spir-draws.npz beside this script. Then run grid.py.
"""
from pathlib import Path
import sys
import numpy as np
import arviz as az
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from sir.model import S, I, R, neighbour_counts
from spir.model import P1
from misspecification.reference.likelihood import log_h_theta, log_h_theta_cell
from misspecification.reference.hidden_paths import possible_paths

OBSERVATIONS = HERE.parent / "results/observations.npz"
MODELS = ("sir", "spir")
SEED = 7104                    # chain j uses SEED + j
THETA_STARTS = ((0.2, 0.2), (0.35, 0.7), (0.65, 0.35), (0.75, 0.75))
WARMUP, DRAWS = 4000, 8000     # Gibbs iterations per chain


@njit
def update_hidden_states(theta, z, rows, cols, paths, lengths, tau):
    """Step 1: draw each uncertain cell's history given theta, x and all other cells."""
    log_weights = np.empty(paths.shape[1])
    for i in np.random.permutation(len(rows)):
        row, col = rows[i], cols[i]
        for j in range(lengths[i]):
            z[:, row, col] = paths[i, j]
            log_weights[j] = log_h_theta_cell(theta, z, row, col, tau)
        weights = np.exp(log_weights[:lengths[i]] - np.max(log_weights[:lengths[i]]))
        j = np.searchsorted(np.cumsum(weights), np.random.random() * weights.sum())
        z[:, row, col] = paths[i, min(j, lengths[i] - 1)]


@njit
def positive_binomial(k, p):
    """Step 2 for one infection: Binomial(k, p) conditioned on at least one success."""
    n = 0
    while n == 0:
        n = np.random.binomial(k, p)
    return n


@njit
def update_theta(theta, z):
    """Steps 2 and 3: transmission counts given z and theta, then theta given z and counts."""
    successes = failures = recoveries = survivals = 0
    for t in range(1, len(z)):
        previous = z[t-1]
        k = neighbour_counts((previous == I) | (previous >= P1))
        for row, col in np.ndindex(previous.shape):
            old, new = previous[row, col], z[t, row, col]
            if old == S and new == S:
                failures += k[row, col]
            elif old == S:
                n = positive_binomial(k[row, col], theta[0])
                successes += n
                failures += k[row, col] - n
            elif old == I and new == R:
                recoveries += 1
            elif old == I:
                survivals += 1
    return np.array([np.random.beta(1 + successes, 1 + failures),
                     np.random.beta(1 + recoveries, 1 + survivals)])


@njit
def gibbs_chain(seed, theta, z, rows, cols, paths, lengths, tau, iterations):
    """Alternate step 1 with steps 2-3. Return theta after every iteration."""
    np.random.seed(seed)
    draws = np.empty((iterations, 2))
    for iteration in range(iterations):
        update_hidden_states(theta, z, rows, cols, paths, lengths, tau)
        theta = update_theta(theta, z)
        draws[iteration] = theta
    return draws


def check_cell_conditional(x, visits, z, rows, cols, paths, lengths, tau):
    """Step 1's weights must equal differences of the full log h_theta(x,z)."""
    theta = np.array([0.4, 0.3])
    i = int(np.argmax(lengths))
    full, local = [], []
    for j in range(lengths[i]):
        trial = z.copy()
        trial[:, rows[i], cols[i]] = paths[i, j]
        full.append(log_h_theta(theta, x, trial, visits, tau))
        local.append(log_h_theta_cell(theta, trial, rows[i], cols[i], tau))
    full, local = np.array(full), np.array(local)
    finite = np.isfinite(full)
    assert np.array_equal(finite, np.isfinite(local))
    assert np.allclose(full[finite] - full[finite].max(), local[finite] - local[finite].max())


if __name__ == "__main__":
    with np.load(OBSERVATIONS) as data:
        for model in MODELS:
            x, visits = data[model + "_observed"], data["visits"]
            # The simulated history is one feasible starting point for every chain.
            z0, tau = data[model + "_initial_path"], int(data[model + "_tau"])
            rows, cols, paths, lengths, _ = possible_paths(x, visits, z0, tau)
            check_cell_conditional(x, visits, z0, rows, cols, paths, lengths, tau)
            chains = np.stack([
                gibbs_chain(SEED + j, np.array(start), z0.copy(), rows, cols, paths,
                            lengths, tau, WARMUP + DRAWS)[WARMUP:]
                for j, start in enumerate(THETA_STARTS)])
            output = HERE / (model + "-draws.npz")
            np.savez_compressed(output, theta=chains, seed=SEED, warmup=WARMUP,
                                theta_starts=THETA_STARTS, visits=visits, observed=x,
                                tau=tau, truth=data["truth"])
            posterior = az.from_dict(posterior={"theta": chains})
            print(output, az.summary(posterior), sep="\n")
