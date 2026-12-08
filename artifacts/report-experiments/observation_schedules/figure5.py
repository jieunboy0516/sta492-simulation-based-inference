"""Would Figure 5 still show the misspecification under another visit schedule?

For each schedule and outbreak pair (the Figure 5 seed first, then extra seeds), three exact
posteriors are sampled with the Figure 5 Gibbs sampler:
  sir_on_sir    SIR model, SIR outbreak          (Figure 5, left reference)
  spir_on_spir  SPIR(tau) model, SPIR outbreak   (Figure 5, right reference: the correct model)
  sir_on_spir   SIR model, SPIR outbreak         (what an estimator trained on SIR targets;
                                                  NPE/FMPE in Figure 5 approximate this)
Misspecification is visible in Figure 5 when sir_on_spir sits away from spir_on_spir. The
summary reports that shift as a Mahalanobis distance in the spir_on_spir posterior covariance,
and whether theta* falls in each posterior's 90% ellipse (Gaussian approximation).

Run: python observation_schedules/figure5.py
Uses: sir/model.py, spir/model.py (simulate), misspecification/observations.py (theta*, seed,
      tau = SPIR_DELAY), misspecification/reference/run.py (gibbs_chain, THETA_STARTS,
      check_cell_conditional), hidden_paths.py (possible_paths), observation_schedules/sir_support.py.
Writes: observation_schedules/results/figure5-draws.npz and figure5-summary.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import arviz as az
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import observation
from sir import model as sir
from spir import model as spir
from misspecification.observations import THETA, SEED as FIGURE5_SEED, SPIR_DELAY as TAU, SIDE, CLUSTER
from misspecification.reference.hidden_paths import possible_paths
from misspecification.reference.run import gibbs_chain, check_cell_conditional, THETA_STARTS
from observation_schedules.sir_support import sir_support, FEASIBLE

T = 10
SCHEDULES = [[10], [5, 10], [6, 10], [7, 10], [8, 10], [9, 10]]
EXTRA_OUTBREAKS = 4            # seeds after the Figure 5 one, drawn from EXTRA_SEED
EXTRA_SEED = 20261208
GIBBS_SEED = 7104
WARMUP, DRAWS = 2000, 4000     # fewer than Figure 5's 4000 + 8000, enough for these summaries
WORKERS = 4
POSTERIORS = ("sir_on_sir", "spir_on_spir", "sir_on_spir")
OUTPUT = HERE / "results/figure5"


def run_chain(args):
    x, visits, z0, tau, seed, j = args
    rows, cols, paths, lengths, _ = possible_paths(x, visits, z0, tau)
    return gibbs_chain(seed + j, np.array(THETA_STARTS[j]), z0.copy(), rows, cols, paths, lengths,
                       tau, WARMUP + DRAWS)[WARMUP:]


def ellipse_contains(draws, point, mass=0.9):
    mean, cov = draws.mean(0), np.cov(draws.T)
    d = point - mean
    return d @ np.linalg.solve(cov, d) <= chi2.ppf(mass, 2)


if __name__ == "__main__":
    seeds = [FIGURE5_SEED] + list(np.random.SeedSequence(EXTRA_SEED).generate_state(EXTRA_OUTBREAKS))
    shape = (len(SCHEDULES), len(seeds), len(POSTERIORS))
    draws = np.full(shape + (len(THETA_STARTS), DRAWS, 2), np.nan)
    jobs, where = [], []
    for s, visits in enumerate(SCHEDULES):
        v = np.array(visits)
        for o, seed in enumerate(seeds):
            z_sir = sir.simulate(THETA, T, seed, SIDE, CLUSTER)
            z_spir = spir.simulate(THETA, T, TAU, seed, SIDE, CLUSTER, symptomatic_seeds=False)
            x_sir, x_spir = observation(z_sir[v]), observation(z_spir[v])
            status, z_start = sir_support(x_spir, visits, SIDE, CLUSTER)
            cases = [(x_sir, z_sir, 0), (x_spir, z_spir, TAU)]
            cases.append((x_spir, z_start, 0) if status == FEASIBLE else None)
            for p, case in enumerate(cases):
                if case is None:
                    continue
                x, z0, tau = case
                rows, cols, paths, lengths, _ = possible_paths(x, v, z0, tau)
                check_cell_conditional(x, v, z0, rows, cols, paths, lengths, tau)
                base = GIBBS_SEED + len(THETA_STARTS) * int(np.ravel_multi_index((s, o, p), shape))
                jobs += [(x, v, z0, tau, base, j) for j in range(len(THETA_STARTS))]
                where += [(s, o, p, j) for j in range(len(THETA_STARTS))]
    with ProcessPoolExecutor(WORKERS) as pool:
        for (s, o, p, j), chain in zip(where, pool.map(run_chain, jobs)):
            draws[s, o, p, j] = chain

    rows = ["visits,outbreak,seed,posterior,feasible,mean_theta1,mean_theta2,sd_theta1,sd_theta2,"
            "max_rhat,truth_in_90,shift_from_spir_on_spir"]
    truth = np.array(THETA)
    for s, visits in enumerate(SCHEDULES):
        for o, seed in enumerate(seeds):
            correct = draws[s, o, 1].reshape(-1, 2)
            for p, name in enumerate(POSTERIORS):
                chains = draws[s, o, p]
                if np.isnan(chains).any():
                    rows.append(f"{' '.join(map(str, visits))},{o},{seed},{name},False,,,,,,,")
                    continue
                flat = chains.reshape(-1, 2)
                mean, sd = flat.mean(0), flat.std(0)
                rhat = max(az.rhat(chains[:, :, k]) for k in range(2))
                d = mean - correct.mean(0)
                shift = np.sqrt(d @ np.linalg.solve(np.cov(correct.T), d))
                rows.append(f"{' '.join(map(str, visits))},{o},{seed},{name},True,{mean[0]:.4f},{mean[1]:.4f},"
                            f"{sd[0]:.4f},{sd[1]:.4f},{rhat:.4f},{ellipse_contains(flat, truth)},{shift:.2f}")
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.with_name("figure5-summary.csv").write_text("\n".join(rows) + "\n")
    np.savez_compressed(OUTPUT.with_name("figure5-draws.npz"), theta=draws, posteriors=POSTERIORS,
                        schedules=np.array([" ".join(map(str, v)) for v in SCHEDULES]), seeds=seeds,
                        tau=TAU, truth=THETA, warmup=WARMUP, gibbs_seed=GIBBS_SEED,
                        theta_starts=THETA_STARTS)
    print("\n".join(rows))
