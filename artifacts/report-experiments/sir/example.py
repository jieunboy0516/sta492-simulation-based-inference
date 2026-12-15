"""Report Figure 1. Simulate one SIR trajectory and record its visit maps."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sir.model import I, observation, simulate
from sir.plot import write_tikz

SEED = 1852637402
THETA = (0.4989631228474053, 0.26451491183267895)
T = 32
SIDE, CLUSTER = 24, 2  # grid side and side of the initially symptomatic square
VISITS = [0, 8, 16, 24, 32]

if __name__ == "__main__":
    z = simulate(THETA, T, SEED, SIDE, CLUSTER)
    x = observation(z[VISITS])
    np.savez_compressed(HERE / "trajectory.npz", z=z, x=x, visits=VISITS, theta=THETA,
                        seed=SEED, tau=0, side=SIDE, cluster=CLUSTER)
    for t in VISITS:
        print(f"t={t}  infectious={np.sum(z[t] == I)}")
    write_tikz(HERE.parents[2] / "report/figures/cellular-sir-evolution.tikz", "sir", z, VISITS)
