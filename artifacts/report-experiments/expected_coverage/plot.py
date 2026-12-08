"""Actual against nominal expected coverage, one curve per tau, one panel per method.

Run: python expected_coverage/plot.py
Uses: expected_coverage/results/epc-npe.npz and epc-fmpe.npz from expected_coverage/epc.py;
      draws a panel for each that exists.
Writes: expected_coverage/results/expected-coverage.pdf and expected-coverage.csv
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # light to dark as tau grows
OUTPUT = RESULTS / "expected-coverage.pdf"

if __name__ == "__main__":
    METHODS = [(m, t) for m, t in (("npe", "NPE"), ("fmpe", "FMPE")) if (RESULTS / f"epc-{m}.npz").exists()]
    data = {m: np.load(RESULTS / f"epc-{m}.npz") for m, _ in METHODS}
    rows = ["method,tau,nominal,expected_coverage,datasets,reference_draws_per_dataset"]
    fig, axes = plt.subplots(1, len(METHODS), figsize=(3.6 * len(METHODS), 3.6), sharey=True,
                             constrained_layout=True, squeeze=False)
    axes = axes[0]
    for ax, (method, title) in zip(axes, METHODS):
        taus, gammas, n_ref = data[method]["taus"], data[method]["gammas"], int(data[method]["reference_draws"])
        inside, feasible = data[method]["inside"], data[method]["feasible"]
        ax.plot([0, 1], [0, 1], color="0.55", lw=1, ls="--", label="Nominal")
        for i, tau in enumerate(taus):
            epc = inside[i][feasible[i]].mean(axis=0) / n_ref
            ax.plot(gammas, epc, color=COLORS[i], lw=2,
                    label=rf"$\tau={tau}$ ({feasible[i].sum()} outbreaks)")
            rows += [f"{method},{tau},{g},{c:.4f},{feasible[i].sum()},{n_ref}" for g, c in zip(gammas, epc)]
        ax.set(title=title, xlabel=r"Nominal coverage $\gamma$", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.grid(color="0.92", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Expected coverage")
    axes[-1].legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(OUTPUT)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=200)
    OUTPUT.with_suffix(".csv").write_text("\n".join(rows) + "\n")
    print(OUTPUT)
