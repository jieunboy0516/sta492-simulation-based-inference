"""Figure 5 with a single visit at t = 10 instead of visits at 9 and 10.

Each step runs the original Figure 5 script unchanged, with only its input and output paths
(and the visit times) pointed at this folder, so nothing the report uses is overwritten:
  1. sir/training_pairs.py            SIR training pairs observed at {10} (same theta, seeds)
  2. misspecification/observations.py the Figure 5 SIR / SPIR(tau=2) pair observed at {10}
  3. misspecification/reference/run.py + grid.py   exact reference posteriors by Gibbs, KDE grid
  4. npe/train.py, fmpe/train.py      both estimators refit on the {10} pairs (same seeds)
  5. npe/evaluate.py, fmpe/evaluate.py
  6. misspecification/regions.py, plot.py

Run: python observation_schedules/visits10/run.py   (add a step number to start from it)
Writes everything into observation_schedules/visits10/; the figure is figure5-visits10.pdf/.png.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib, subprocess, sys, textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
VISITS = [10]


def run_main(module, **overrides):
    """Execute module's `if __name__ == "__main__":` block with some module globals replaced."""
    mod = importlib.import_module(module)
    for name, value in overrides.items():
        setattr(mod, name, value)
    source = Path(mod.__file__).read_text().split('if __name__ == "__main__":', 1)[1]
    exec(compile(textwrap.dedent(source), mod.__file__, "exec"), mod.__dict__)


def train(method, here=HERE):
    run_main(f"{method}.train", BANK=here / "training-bank.npz", OUTPUT=here / f"weights-{method}")


def steps(here, visits, name):
    """The six steps, writing into `here`; `name` labels the figure file."""
    figure = here / f"figure5-{name}.pdf"
    return {
        1: lambda: run_main("sir.training_pairs", VISITS=visits, OUTPUT=here / "training-bank.npz"),
        2: lambda: run_main("misspecification.observations", VISITS=visits, OUTPUT=here / "observations.npz"),
        3: lambda: (run_main("misspecification.reference.run", OBSERVATIONS=here / "observations.npz", HERE=here),
                    run_main("misspecification.reference.grid", DRAWS=here, OUTPUT=here / "reference-densities.npz")),
        4: lambda: list(ProcessPoolExecutor(2).map(train, ("npe", "fmpe"), (here, here))),
        5: lambda: [run_main(f"{m}.evaluate", OBSERVATIONS=here / "observations.npz", WEIGHTS=here / f"weights-{m}",
                             OUTPUT=here / f"{m}-densities.npz") for m in ("npe", "fmpe")],
        6: lambda: (run_main("misspecification.regions", REFERENCE=here / "reference-densities.npz",
                             NPE=here / "npe-densities.npz", FMPE=here / "fmpe-densities.npz",
                             RESULTS=here, OUTPUT=here / "regions.npz"),
                    run_main("misspecification.plot", REGIONS=here / "regions.npz", OUTPUT=figure),
                    subprocess.run(["sips", "-s", "format", "png", "-Z", "1800", str(figure),
                                    "--out", str(figure.with_suffix(".png"))], check=True, capture_output=True)),
    }


def main(steps):
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for step in range(first, max(steps) + 1):
        print(f"step {step}", flush=True)
        steps[step]()


if __name__ == "__main__":
    main(steps(HERE, VISITS, "visits10"))
