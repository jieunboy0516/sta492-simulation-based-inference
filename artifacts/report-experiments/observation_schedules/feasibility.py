"""Share of SPIR(theta*, tau) outbreaks that have positive SIR likelihood, for each visit schedule.

Each outbreak is simulated once to T = 10 and then observed under every schedule, so the
schedules are compared on the same outbreaks. An outbreak has positive SIR likelihood when
some SIR history explains its visit maps (sir_support.py; the 9, 10 check in
expected_coverage/reference.py is exact only for consecutive visits). Every history found is
checked to have finite log h_theta under SIR (misspecification/reference/likelihood.py).

Run: python observation_schedules/feasibility.py
Uses: spir/model.py (simulate), observation_schedules/sir_support.py, likelihood.py (log_h_theta),
      settings from misspecification/observations.py.
Writes: observation_schedules/results/feasibility.csv (counts and denominators) and
        feasibility.npz (the status of every schedule, tau and outbreak:
        1 feasible, 0 infeasible, -1 undetermined).
"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import observation
from spir import model as spir
from misspecification.observations import THETA, SIDE, CLUSTER
from misspecification.reference.likelihood import log_h_theta
from observation_schedules.sir_support import sir_support, FEASIBLE, INFEASIBLE

SEED = 20261207
T = 10
TAUS = [0, 1, 2, 3, 4]
N_OUTBREAKS = 200  # per tau
SCHEDULES = [[10], [5, 10], [6, 10], [7, 10], [8, 10], [9, 10]]
OUTPUT = HERE / "results/feasibility"

if __name__ == "__main__":
    seeds = np.random.SeedSequence(SEED).generate_state(len(TAUS) * N_OUTBREAKS).reshape(len(TAUS), N_OUTBREAKS)
    status = np.zeros((len(SCHEDULES), len(TAUS), N_OUTBREAKS), dtype=int)
    symptomatic = np.zeros((len(SCHEDULES), len(TAUS), N_OUTBREAKS, 2), dtype=int)
    for i, tau in enumerate(TAUS):
        for d in range(N_OUTBREAKS):
            # As in Figure 5, the initial cluster is pre-symptomatic when tau > 0.
            z = spir.simulate(THETA, T, tau, seeds[i, d], SIDE, CLUSTER, symptomatic_seeds=False)
            for s, visits in enumerate(SCHEDULES):
                x = observation(z[visits])
                result, z_sir = sir_support(x, visits, SIDE, CLUSTER)
                status[s, i, d] = {FEASIBLE: 1, INFEASIBLE: 0}.get(result, -1)
                if result == FEASIBLE:
                    assert np.isfinite(log_h_theta(np.array([0.5, 0.3]), x, z_sir, np.array(visits), 0))
                symptomatic[s, i, d, -len(visits):] = x.sum(axis=(1, 2))
    rows = ["visits,tau,feasible,undetermined,outbreaks,share,mean_symptomatic_first_visit,mean_symptomatic_last_visit"]
    for s, visits in enumerate(SCHEDULES):
        for i, tau in enumerate(TAUS):
            k, u = (status[s, i] == 1).sum(), (status[s, i] == -1).sum()
            first = symptomatic[s, i, :, 0].mean() if len(visits) == 2 else np.nan
            rows.append(f"{' '.join(map(str, visits))},{tau},{k},{u},{N_OUTBREAKS},{k / N_OUTBREAKS:.3f},"
                        f"{first:.1f},{symptomatic[s, i, :, 1].mean():.1f}")
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.with_suffix(".csv").write_text("\n".join(rows) + "\n")
    np.savez_compressed(OUTPUT.with_suffix(".npz"), status=status, symptomatic=symptomatic,
                        schedules=np.array([" ".join(map(str, v)) for v in SCHEDULES]), taus=TAUS,
                        seeds=seeds, seed=SEED, truth=THETA, T=T, side=SIDE, cluster=CLUSTER)
    print("\n".join(rows))
