"""Simulate the SIR training pairs for both neural posterior estimators."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import observation, simulate

SEED = 40170
N_TRAIN, N_VALIDATION = 8192, 250
VISITS = [5, 10]  # report setting
SIDE, CLUSTER = 24, 2
PRIOR_BANK_SIZE = 34024  # Size of the original prior bank before the outbreak seeds were drawn.
OUTPUT = HERE / "training-bank.npz"

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    n = N_TRAIN + N_VALIDATION
    bank_size = max(PRIOR_BANK_SIZE, n)
    theta = rng.uniform(0, 1, (bank_size, 2))[:n]
    seeds = rng.integers(0, 2**32, bank_size)[:n]
    x = np.empty((n, len(VISITS), SIDE, SIDE), dtype=bool)
    for i in range(n):
        z = simulate(theta[i], max(VISITS), seeds[i], SIDE, CLUSTER)
        x[i] = observation(z[VISITS])
    np.savez_compressed(OUTPUT, theta=theta, seeds=seeds, visits=VISITS, map_shape=x.shape[1:],
                        maps=np.packbits(x.reshape(n, -1), axis=1), bank_seed=SEED,
                        n_train=N_TRAIN, n_validation=N_VALIDATION, prior_bank_size=bank_size,
                        cluster=CLUSTER)
    print(f"{n} parameter/map pairs at visits {VISITS}: {OUTPUT}")
