"""Typeset the STA492 case study with the figures and statistics from one run."""
import shutil
import subprocess
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
GENERATED = ("cellular-sir-evolution.tikz", "cellular-spir-evolution.tikz",
             "cellular-posterior-comparison.pdf", "experiment-values.tex")


def _hidden_outbreak_snapshot(evolution):
    """Find an illustrated visit showing transmissible cells and an all-zero symptom map."""
    return next((row for row in evolution["snapshot_counts"]["spir"]
                 if row["time"] > 0 and row["P"] > 0 and row["I"] == 0), None)


def values_tex(settings, evolution, posterior):
    """Format the actual computed quantities to the precision used in the manuscript."""
    fit = settings["posterior"]
    ref = settings["reference"]
    p, q = settings["theta"]
    visit_a, visit_b = fit["visits"]
    sir_a, sir_b = posterior["visible_counts"]["sir"]
    spir_a, spir_b = posterior["visible_counts"]["spir"]
    early = _hidden_outbreak_snapshot(evolution)
    small, large = posterior["panels"]["sir_reference"]["regions"]
    changes = posterior["area_comparisons"]
    initial = settings["initial_cluster_side"] ** 2
    initial_word = "four" if initial == 4 else str(initial)
    retained = len(ref["starts"]) * (ref["sweeps"] - ref["warmup"])
    macros = {
        "ExpTheta": f"({p:.3f},{q:.3f})", "ExpInitialCases": initial_word.capitalize(),
        "ExpInitialCasesLower": initial_word, "ExpEvolutionDelay": settings["evolution"]["spir_delay"],
        "ExpEvolutionVisit": early["time"], "ExpTransmitting": early["P"] + early["I"],
        "ExpComparisonDelay": fit["spir_delay"], "ExpFirstVisit": visit_a, "ExpSecondVisit": visit_b,
        "ExpSirFirstCount": sir_a, "ExpSirSecondCount": sir_b,
        "ExpSpirFirstCount": spir_a, "ExpSpirSecondCount": spir_b,
        "ExpSmallRegion": f"{100 * small['level']:g}\\%",
        "ExpLargeRegion": f"{100 * large['level']:g}\\%",
        "ExpNpeAreaDifference": f"{abs(changes['spir_npe']['percent_area_change']):.0f}\\%",
        "ExpFmpeAreaDifference": f"{abs(changes['spir_fmpe']['percent_area_change']):.0f}\\%",
        "ExpReferenceDraws": f"{retained:,}".replace(",", "{,}"),
    }
    header = ["% Generated from experiment settings and results by manuscript.py."]
    definitions = [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()]
    return "\n".join(header + definitions) + "\n"


def _prose_applies(settings, evolution, summary):
    """Check the directions of comparisons and region membership before typesetting them."""
    panels = summary["panels"]
    changes = summary["area_comparisons"]
    fit = settings["posterior"]
    return (len(fit["visits"]) == 2 and fit["spir_delay"] > 0
            and settings["evolution"]["initially_symptomatic"] and not fit["initially_symptomatic"]
            and _hidden_outbreak_snapshot(evolution) is not None
            and all(panels[f"sir_{method}"]["regions"][0]["contains_truth"]
                    for method in ("reference", "npe", "fmpe"))
            and all(not panels[f"spir_{method}"]["regions"][1]["contains_truth"]
                    for method in ("npe", "fmpe"))
            and changes["spir_npe"]["percent_area_change"] < 0
            and changes["spir_fmpe"]["percent_area_change"] > 0)


def render(settings, evolution_summary, posterior_summary, run_dir, repo_root):
    """Compile to run_dir/report.pdf when the manuscript's interpretation fits the results."""
    run_dir = Path(run_dir)
    canonical_report = Path(repo_root) / "report"
    if not _prose_applies(settings, evolution_summary, posterior_summary):
        print("Skipping the manuscript: its fixed descriptions of the two outbreaks "
              "or credible regions do not apply to this run.")
        return None

    figures = run_dir / "figures"
    (figures / "experiment-values.tex").write_text(
        values_tex(settings, evolution_summary, posterior_summary), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="sta492-typeset-") as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        for source in canonical_report.glob("*.tex"):
            shutil.copy2(source, stage / source.name)
        (stage / "figures").mkdir()
        for name in GENERATED:
            shutil.copy2(figures / name, stage / "figures" / name)
        shutil.copytree(HERE.parents[1] / "sir/diagrams", Path(temporary) / "artifacts/report-experiments/sir/diagrams")
        log_file = run_dir / "report-build.log"
        with log_file.open("w", encoding="utf-8") as log:
            result = subprocess.run(["latexmk", "-pdf", "-halt-on-error", "-file-line-error",
                                     "-interaction=nonstopmode", "report.tex"],
                                    cwd=stage, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            tail = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
            raise RuntimeError(f"LaTeX failed while compiling the report:\n{tail}")
        destination = run_dir / "report.pdf"
        shutil.copy2(stage / "report.pdf", destination)
    return destination
