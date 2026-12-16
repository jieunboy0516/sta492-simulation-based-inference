"""Simulate the coverage datasets: outbreaks from SPIR(theta*) at each incubation delay tau.

Run: python expected_coverage/observations.py
Uses: spir/model.py (simulate) with the Figure 13 settings in misspecification/observations.py.
Writes: expected_coverage/results/observations.npz
"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import observation
from spir import model as spir
from misspecification.observations import THETA, VISITS, SIDE, CLUSTER

SEED = 20261207
TAUS = [0, 1, 2, 3, 4]
N_DATASETS = 15  # outbreaks per tau; theta* is the same for every outbreak
OUTPUT = HERE / "results/observations.npz"

if __name__ == "__main__":
    seeds = np.random.SeedSequence(SEED).generate_state(len(TAUS) * N_DATASETS).reshape(len(TAUS), N_DATASETS)
    x = np.empty((len(TAUS), N_DATASETS, len(VISITS), SIDE, SIDE), dtype=bool)
    z = np.empty((len(TAUS), N_DATASETS, max(VISITS) + 1, SIDE, SIDE), dtype=np.int16)
    for i, tau in enumerate(TAUS):
        for d in range(N_DATASETS):
            # As in Figure 13, the initial cluster is pre-symptomatic when tau > 0.
            z[i, d] = spir.simulate(THETA, max(VISITS), tau, seeds[i, d], SIDE, CLUSTER, symptomatic_seeds=False)
            x[i, d] = observation(z[i, d, VISITS])
        print(f"tau={tau}: mean symptomatic counts at visits {VISITS}:", x[i].sum(axis=(2, 3)).mean(axis=0))
    OUTPUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUTPUT, observed=x, initial_path=z, taus=TAUS, seeds=seeds, seed=SEED,
                        visits=VISITS, truth=THETA, side=SIDE, cluster=CLUSTER)
    print(OUTPUT)
