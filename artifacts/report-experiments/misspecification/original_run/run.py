"""Reproduce the numerical experiments, figures and manuscript in a fresh directory."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[2]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(settings_path, target, retrain):
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    # Stage next to the destination so a failed computation cannot replace a finished run.
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}. Omit --output for a fresh run.")
    with tempfile.TemporaryDirectory(prefix=".sta492-run-", dir=target.parent) as work:
        work = Path(work)
        result = work / "complete"
        result.mkdir()
        # ArviZ, Matplotlib and PyTensor can otherwise write to a shared home directory.
        os.environ.setdefault("XDG_CACHE_HOME", str(work / "cache"))
        os.environ.setdefault("MPLCONFIGDIR", str(work / "mpl"))
        os.environ.setdefault("MPLBACKEND", "Agg")
        import neural
        import posteriors
        import reference
        import trajectories
        from posterior_figure import draw

        write_json(result / "effective-settings.json", settings)
        figures = result / "figures"
        print("Simulating both pairs of outbreaks...", flush=True)
        evolution = trajectories.evolution(settings, figures)
        for model, rows in evolution["snapshot_counts"].items():
            for row in rows:
                print(f"{model.upper()} at t={row['time']}: S={row['S']}, P={row['P']}, "
                      f"I={row['I']}, R={row['R']}")
        maps = trajectories.observations(settings)
        print("Integrating over hidden histories with MCMC...", flush=True)
        grids = reference.evaluate(settings, maps, result / "reference")

        model_dir = HERE / "inputs" / "neural"
        if retrain:
            model_dir = result / "training"
            print("Regenerating the training bank and fitting NPE and FMPE...", flush=True)
            neural.train(settings, model_dir)
        print("Evaluating NPE and FMPE on the two observed map sequences...", flush=True)
        grids.update(neural.evaluate(settings, maps, model_dir))
        posterior = posteriors.summarize(settings, grids, maps, result)
        posteriors.print_comparison(posterior, settings["posterior"]["visits"])
        write_json(result / "summary.json", {"evolution": evolution, "posterior": posterior})
        draw(settings, grids, posterior["panels"], figures / "cellular-posterior-comparison.pdf")
        from manuscript import render
        report = render(settings, evolution, posterior, result, REPO)

        packages = ("numpy", "scipy", "numba", "llvmlite", "arviz", "matplotlib", "sbi",
                    "torch", "zuko", "nflows", "pyknos", "tensorboard")
        write_json(result / "provenance.json", {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: metadata.version(p) for p in packages},
            "neural_fit": "retrained" if retrain else "original report checkpoints",
            "neural_checkpoints": json.loads((model_dir / "checkpoints.json").read_text()),
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(HERE.glob("*.py"))},
            "compiled_manuscript": report is not None,
        })
        result.rename(target)
    print(f"Results: {target}", flush=True)
    if report is not None:
        print(f"Compiled report: {target / 'report.pdf'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=HERE / "settings.json",
                        help="Experiment settings (default: settings.json beside this script).")
    parser.add_argument("--output", type=Path,
                        help="New results directory. The default creates a unique folder in runs/.")
    parser.add_argument("--retrain", action="store_true",
                        help="Simulate the training bank and refit both estimators from their seeds.")
    args = parser.parse_args()
    if args.output is None:
        from datetime import datetime, timezone
        label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        target = ROOT / "runs" / label
    else:
        target = args.output.resolve()
    run(args.settings.resolve(), target, args.retrain)
