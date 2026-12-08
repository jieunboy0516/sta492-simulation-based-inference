"""Expected coverage with visits at 5 and 10 instead of 9 and 10.

Each step runs the expected_coverage script unchanged, with only its inputs and outputs
(and the visit times) pointed at this folder:
  1. expected_coverage/observations.py  the same 15 SPIR outbreaks per tau (same seeds), observed at {5, 10}
  2. expected_coverage/reference.py     exact SIR posteriors by the Figure 5 Gibbs sampler; the
                                        starting history and SIR feasibility come from
                                        observation_schedules/sir_support.py, which handles the gap between visits
  3. expected_coverage/epc.py           NPE and FMPE refit on {5, 10}, weights from
                                        observation_schedules/visits5_10/weights-{npe,fmpe}
  4. expected_coverage/plot.py

Run: python expected_coverage/visits5_10/run.py   (add a step number to start from it)
Writes: expected_coverage/visits5_10/results/; the figure is expected-coverage.pdf/.png, with counts in .csv.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "expected_coverage"))
from observation_schedules.visits10.run import run_main
from observation_schedules.sir_support import sir_support, FEASIBLE

VISITS = [5, 10]
RESULTS = HERE / "results"
WEIGHTS = str(ROOT / "observation_schedules/visits5_10/weights-{method}")


def sir_initial_path(x, visits, side, cluster):
    """reference.py's starting history, from sir_support; None unless x is certified SIR-feasible."""
    status, z = sir_support(x, visits, side, cluster)
    if status != FEASIBLE:
        print("sir_support:", status, flush=True)
    return z


STEPS = {
    1: lambda: run_main("expected_coverage.observations", VISITS=VISITS, OUTPUT=RESULTS / "observations.npz"),
    2: lambda: run_main("expected_coverage.reference", OBSERVATIONS=RESULTS / "observations.npz",
                        OUTPUT=RESULTS / "reference.npz", sir_initial_path=sir_initial_path),
    3: lambda: run_main("expected_coverage.epc", OBSERVATIONS=RESULTS / "observations.npz",
                        REFERENCE=RESULTS / "reference.npz", WEIGHTS=WEIGHTS,
                        OUTPUT=RESULTS / "epc-{method}.npz"),
    4: lambda: run_main("expected_coverage.plot", RESULTS=RESULTS, OUTPUT=RESULTS / "expected-coverage.pdf"),
}

if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for step in range(first, max(STEPS) + 1):
        print(f"step {step}", flush=True)
        STEPS[step]()
