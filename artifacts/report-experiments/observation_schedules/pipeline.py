"""Shared six-step pipeline behind report Figure 13 (SIR vs SPIR posteriors).

observation_schedules/visits5_10/run.py calls steps(...) with visits {5, 10} and its own folder.
Each step runs an existing script's `if __name__ == "__main__":` block unchanged, with only its
visit times and input/output paths replaced, so every output lands in that one folder:
  1. sir/training_pairs.py            SIR training pairs observed at the given visits
  2. misspecification/observations.py the SIR / SPIR(tau=2) outbreak pair, same seed and theta
  3. misspecification/reference/run.py + grid.py   exact posteriors by Gibbs sampling, KDE grid
  4. npe/train.py, fmpe/train.py      both estimators fitted on the step-1 pairs
  5. npe/evaluate.py, fmpe/evaluate.py
  6. misspecification/regions.py, plot.py          HPD regions, summary.csv and the figure
run_main is also used by expected_coverage/visits5_10/run.py and spir-calibration/ensemble/train.py.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib, subprocess, sys, textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_main(module, **overrides):
    """Execute module's `if __name__ == "__main__":` block with some module globals replaced."""
    mod = importlib.import_module(module)
    for name, value in overrides.items():
        setattr(mod, name, value)
    source = Path(mod.__file__).read_text().split('if __name__ == "__main__":', 1)[1]
    exec(compile(textwrap.dedent(source), mod.__file__, "exec"), mod.__dict__)


def train(method, here):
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
                    png_preview(figure)),
    }


def png_preview(figure):
    """Optional PNG copy of the figure for quick viewing (macOS sips); skipped if unavailable."""
    try:
        subprocess.run(["sips", "-s", "format", "png", "-Z", "1800", str(figure),
                        "--out", str(figure.with_suffix(".png"))], check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print(f"skipped PNG preview of {figure.name}")


def main(steps):
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for step in range(first, max(steps) + 1):
        print(f"step {step}", flush=True)
        steps[step]()

