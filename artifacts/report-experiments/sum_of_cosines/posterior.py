"""Compare posterior draws, the analytical posterior, and the saved NPE baseline."""
import json
from pathlib import Path
import sys

import numpy as np

from cosine_data import f

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from misspecification.plot import FONT, mpl, plt

OUTPUT = HERE.parents[2] / "report/figures/sum-of-cosines-posterior.pdf"
BINS = 48
DRAWS = 100_000
REFERENCE_SEED = 130
VMAX = 0.05
SAMPLE_FOLDERS = {
    "FMPE": "width_comparison/256",
    "NPSE": "npse_continued",
}


def bin_grid(density):
    """Integrate the midpoint density grid over the display bins and normalize."""
    n = len(density) // BINS
    mass = density.reshape(BINS, n, BINS, n).sum(axis=(1, 3))
    return mass / mass.sum()


def plot_comparison():
    edges = np.linspace(-np.pi, np.pi, BINS + 1)
    area = (edges[1] - edges[0])**2
    with np.load(HERE / "densities.npz") as saved:
        # Verify the older NPE grid uses the same target and orientation as the new runs.
        axis = saved["axis"]
        t1, t2 = np.meshgrid(axis, axis)
        residual = abs(f(t1, t2))
        exact_density = np.exp(-0.5 * residual**2)
        exact = bin_grid(exact_density)
        pocket = residual > 2
        pocket_mass = {"Exact": float(exact_density[pocket].sum() / exact_density.sum()),
                       "NPE": float(saved["fitted"][pocket].sum() / saved["fitted"].sum())}

        np.testing.assert_allclose(exact, bin_grid(saved["exact"]))
        panels = {"Exact": exact, "NPE": bin_grid(saved["fitted"])}

    pocket_counts = {}
    outside_counts = {}
    for method, folder in SAMPLE_FOLDERS.items():
        draws = np.load(HERE / folder / "samples.npy")
        assert draws.shape == (DRAWS, 2)
        assert np.isfinite(draws).all()
        counts = np.histogram2d(*draws.T, bins=(edges, edges))[0].T
        outside_counts[method] = DRAWS - int(counts.sum())
        assert outside_counts[method] == 0, "sbi posterior sampler enforces the box prior."
        panels[method] = counts / DRAWS
        pocket_counts[method] = int((abs(f(*draws.T)) > 2).sum())
        pocket_mass[method] = pocket_counts[method] / DRAWS

    # Compare the empirical bin masses directly, before rendering or color clipping.
    rng = np.random.default_rng(REFERENCE_SEED)
    exact_draws = rng.multinomial(DRAWS, exact.ravel()).reshape(exact.shape) / DRAWS
    tv = {}
    for method in ("NPE", *SAMPLE_FOLDERS):
        inside_error = abs(panels[method] - exact).sum()
        outside_mass = outside_counts.get(method, 0) / DRAWS
        tv[method] = float((inside_error + outside_mass) / 2)

    metrics = dict(x=0, bins_per_axis=BINS, sample_folders=SAMPLE_FOLDERS,
                   posterior_draws_per_sbi_method=DRAWS,
                   outside_support_count=outside_counts, binned_total_variation=tv, exact_sampling_seed=REFERENCE_SEED,
                   exact_sample_tv=float(abs(exact_draws - exact).sum() / 2),
                   pocket_definition="abs(f(theta)) > 2", pocket_mass=pocket_mass,
                   pocket_sample_count=pocket_counts, prior_pocket_mass=float(pocket.mean()),
                   uniform_tv=float(abs(1 / BINS**2 - exact).sum() / 2))
    (HERE / "comparison.json").write_text(json.dumps(metrics, indent=2) + "\n")

    with mpl.rc_context(FONT):
        fig, axes = plt.subplots(1, len(panels), figsize=(6.0, 1.50))
        fig.subplots_adjust(left=.07, right=.9, bottom=.22, top=.85, wspace=.18)
        for ax, (title, masses) in zip(axes, panels.items()):
            image = ax.imshow(masses / area, extent=(-np.pi, np.pi) * 2, origin="lower",
                              cmap="Reds", vmin=0, vmax=VMAX, interpolation="nearest")
            ax.set_title(title, fontsize=8.5, pad=4)
            ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
            ax.set_yticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
            ax.set_xlabel(r"$\theta_1$", labelpad=0)
            ax.tick_params(length=2, pad=2, labelleft=ax is axes[0])
        axes[0].set_ylabel(r"$\theta_2$", labelpad=0)
        bar = fig.colorbar(image, cax=fig.add_axes([.915, .22, .016, .63]), extend="max")
        bar.ax.set_title("Density", fontsize=8, pad=5)
        bar.ax.tick_params(length=2, pad=2)
        fig.savefig(OUTPUT, backend="pgf", dpi=300)
        fig.savefig(HERE / "posterior-comparison.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    plot_comparison()
