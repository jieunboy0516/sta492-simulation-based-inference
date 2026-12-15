"""Generate the two visit sequences used by every method in Figure 13."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import observation
from sir import model as sir
from spir import model as spir

SEED = 3077963830
THETA = (0.4989631228474053, 0.26451491183267895)
VISITS = [5, 10]  # report setting
SPIR_DELAY = 2
SIDE, CLUSTER = 24, 2
OUTPUT = HERE / "results/observations.npz"

if __name__ == "__main__":
    arrays = {}
    sir_z = sir.simulate(THETA, max(VISITS), SEED, SIDE, CLUSTER)
    spir_z = spir.simulate(THETA, max(VISITS), SPIR_DELAY, SEED, SIDE, CLUSTER, symptomatic_seeds=False)
    for model, tau, z in (("sir", 0, sir_z), ("spir", SPIR_DELAY, spir_z)):
        x = observation(z[VISITS])
        arrays.update({model + "_observed": x, model + "_initial_path": z, model + "_tau": tau})
        print(model, "symptomatic counts at visits", VISITS, x.sum(axis=(1, 2)))
    OUTPUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUTPUT, visits=VISITS, truth=THETA, seed=SEED, side=SIDE,
                        cluster=CLUSTER, **arrays)
