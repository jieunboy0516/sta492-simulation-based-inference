"""Reference posterior for each coverage dataset: the exact posterior under the assumed SIR model.

As in the report's expected coverage (Cannon et al. 2022, eq. 9), the inner probability is
under the assumed model, so each outbreak X ~ SPIR(theta*, tau) gets the SIR posterior pi(theta | X).

Run: python expected_coverage/reference.py
Uses: misspecification/reference/run.py (the Figure 5 Gibbs sampler: gibbs_chain, its chain
      starts, warmup and draws, and check_cell_conditional), hidden_paths.py (possible_paths);
      expected_coverage/results/observations.npz from expected_coverage/observations.py.
Writes: expected_coverage/results/reference.npz with theta draws of shape
        (taus, datasets, chains, draws, 2), per-dataset split R-hat, and which outbreaks
        have positive SIR likelihood.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import arviz as az

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import S, I, R
from misspecification.reference.hidden_paths import possible_paths
from misspecification.reference.run import (gibbs_chain, check_cell_conditional, THETA_STARTS,
                                            WARMUP, DRAWS)

OBSERVATIONS = HERE / "results/observations.npz"
SEED = 7104
WORKERS = 8                    # chains run in parallel processes
OUTPUT = HERE / "results/reference.npz"


def sir_initial_path(x, visits, side, cluster):
    """An SIR history z_0..z_T compatible with x, or None if every SIR history has h_theta(x,z) = 0.

    Each cell is infected at the first step it has an infectious neighbour and x allows it,
    and stays infectious for as long as x allows. Infecting earlier and recovering later only
    adds infectious neighbours, so if this history fails to explain x, none can.
    """
    T = int(visits[-1])
    never = T + 1
    a = (side - cluster) // 2
    start = np.full((side, side), never)
    end = np.full((side, side), never)

    def latest_end(r, c, e):
        for stop in range(never, e, -1):
            if all((e <= t < stop) == x[v, r, c] for v, t in enumerate(visits)):
                return stop
        return None

    for r in range(a, a + cluster):
        for c in range(a, a + cluster):
            stop = latest_end(r, c, 0)
            if stop is None:
                return None
            start[r, c], end[r, c] = 0, stop
    for t in range(1, T + 1):
        infectious = (start <= t - 1) & (t - 1 < end)
        exposed = np.zeros_like(infectious)
        exposed[1:] |= infectious[:-1]
        exposed[:-1] |= infectious[1:]
        exposed[:, 1:] |= infectious[:, :-1]
        exposed[:, :-1] |= infectious[:, 1:]
        for r, c in np.argwhere(exposed & (start == never)):
            stop = latest_end(r, c, t)
            if stop is not None:
                start[r, c], end[r, c] = t, stop
    time = np.arange(T + 1)[:, None, None]
    z = np.where(time < start, S, np.where(time < end, I, R)).astype(np.int16)
    if not np.array_equal(z[visits] == I, x):
        return None
    return z


def run_chains(args):
    """All chains for one outbreak, from the Figure 5 starts."""
    x, visits, z0, seed, j = args
    rows, cols, paths, lengths, _ = possible_paths(x, visits, z0, 0)
    return gibbs_chain(seed + j, np.array(THETA_STARTS[j]), z0.copy(), rows, cols, paths, lengths, 0,
                       WARMUP + DRAWS)[WARMUP:]


if __name__ == "__main__":
    with np.load(OBSERVATIONS) as data:
        taus, x, visits = list(data["taus"]), data["observed"], data["visits"]
        side, cluster = int(data["side"]), int(data["cluster"])
    draws = np.full((len(taus), x.shape[1], len(THETA_STARTS), DRAWS, 2), np.nan)
    rhat = np.full((len(taus), x.shape[1], 2), np.nan)
    feasible = np.zeros((len(taus), x.shape[1]), dtype=bool)
    jobs, where = [], []
    for i, tau in enumerate(taus):
        for d in range(x.shape[1]):
            z0 = sir_initial_path(x[i, d], visits, side, cluster)
            if z0 is None:
                print(f"tau={tau} dataset={d}: zero likelihood under SIR", flush=True)
                continue
            feasible[i, d] = True
            rows, cols, paths, lengths, _ = possible_paths(x[i, d], visits, z0, 0)
            check_cell_conditional(x[i, d], visits, z0, rows, cols, paths, lengths, 0)
            seed = SEED + len(THETA_STARTS) * (i * x.shape[1] + d)
            jobs += [(x[i, d], visits, z0, seed, j) for j in range(len(THETA_STARTS))]
            where += [(i, d, j) for j in range(len(THETA_STARTS))]
    with ProcessPoolExecutor(WORKERS) as pool:
        for (i, d, j), chain in zip(where, pool.map(run_chains, jobs)):
            draws[i, d, j] = chain
    for i, tau in enumerate(taus):
        for d in np.flatnonzero(feasible[i]):
            rhat[i, d] = [az.rhat(draws[i, d, :, :, j]) for j in range(2)]
        print(f"tau={tau}: {feasible[i].sum()}/{x.shape[1]} outbreaks have positive SIR likelihood, "
              f"max split R-hat {np.nanmax(rhat[i], axis=0).round(4)}", flush=True)
    np.savez_compressed(OUTPUT, theta=draws, rhat=rhat, feasible=feasible, taus=taus, seed=SEED,
                        theta_starts=THETA_STARTS, warmup=WARMUP, draws=DRAWS,
                        observations=str(OBSERVATIONS.relative_to(HERE)))
    print(OUTPUT)
