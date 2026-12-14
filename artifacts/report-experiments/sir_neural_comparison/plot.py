"""Plot the three learned SIR posteriors against the exact first-step posterior."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import betainc
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from misspecification.plot import FONT, mpl, plt

OUTPUT = HERE.parents[2] / "report/figures/sir-neural-comparison.pdf"


def main():
    obs = json.loads((HERE / "observation.json").read_text())
    a, b = obs["new_infections"], obs["recoveries"]
    with np.load(HERE / "eval.npz") as saved:
        axis = saved["axis"]
        edges = np.linspace(0, 1, len(axis) + 1)
        area = (edges[1] - edges[0])**2
        np.testing.assert_allclose(axis, (edges[1:] + edges[:-1])/2, atol=1.e-6)
        mass1 = np.diff(betainc(1 + a, 9 - a, edges))
        mass2 = np.diff(betainc(1 + b, 5 - b, edges))
        panels = {"Exact": np.outer(mass2, mass1) / area}
        for key in ("npe", "nle", "nre"):
            grid = saved[key]
            assert grid.shape == (len(axis), len(axis)) and np.all(grid >= 0)
            np.testing.assert_allclose(grid.sum() * area, 1, atol=1.e-4)
            panels[key.upper()] = grid

    with mpl.rc_context(FONT):
        fig, axes = plt.subplots(1, 4, figsize=(5.9, 1.8))
        fig.subplots_adjust(left=.09, right=.89, bottom=.25, top=.84, wspace=.14)
        vmax = np.ceil(panels["Exact"].max())
        for ax, (name, density) in zip(axes, panels.items()):
            image = ax.imshow(density, extent=(0, 1, 0, 1), origin="lower", cmap="viridis",
                              vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_title(name, fontsize=9, pad=3)
            ax.set_xticks([0, .5, 1], ["0", ".5", "1"])
            ax.set_yticks([0, .5, 1], ["0", ".5", "1"])
            ax.tick_params(length=2, pad=2, labelleft=ax is axes[0])
            ax.set_xlabel(r"$\theta_1$", labelpad=1)
        axes[0].set_ylabel(r"$\theta_2$", labelpad=1)
        over = any(d.max() > vmax for d in panels.values())
        cb = fig.colorbar(image, cax=fig.add_axes([.91, .25, .015, .59]),
                          extend="max" if over else "neither")
        cb.ax.set_title("Density", fontsize=8, pad=5)
        cb.locator = MaxNLocator(nbins=4)
        cb.update_ticks()
        fig.savefig(OUTPUT, backend="pgf", dpi=300)
        plt.close(fig)
    errors = {k: float(area * np.abs(v-panels["Exact"]).sum()/2) for k,v in panels.items() if k != "Exact"}
    print("Grid total variation:", errors)


if __name__ == "__main__":
    main()
