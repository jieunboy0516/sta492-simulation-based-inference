"""Exact posterior beside NPE, NLE and NRE, in the style of the report's other posterior figures.

Uses: density panel and marker key from misspecification/plot.py.
Input: densities.npz    Run: python plot.py    Writes: sir-ten-step-comparison.pdf
"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from misspecification.plot import FONT, LOG_DENSITY_FLOOR, _density_panel, _marker_key, mpl, plt

MASSES = (.5, .9)
Y_LIMITS = (.1, .5)    # same span as the other figures, moved up to keep this posterior in view


def threshold(density, mass):
    """Density level whose superlevel set has the given posterior mass."""
    p = np.sort(density.ravel())[::-1]
    return p[np.searchsorted(np.cumsum(p) / p.sum(), mass)]


if __name__ == "__main__":
    data = np.load(HERE / "densities.npz")
    axis = data["axis"]
    panels = (("exact", "Exact posterior"), ("npe", "NPE"), ("nle", "NLE"), ("nre", "NRE"))
    peak = max(data[method].max() for method, _ in panels)
    norm = mpl.colors.Normalize(LOG_DENSITY_FLOOR, np.ceil(np.log(peak)), clip=True)
    with mpl.rc_context(FONT):
        fig = plt.figure(figsize=(5.68, 3.75))
        for i, (method, title) in enumerate(panels):
            row, column = divmod(i, 2)
            ax = fig.add_axes([.095 + .400 * column, .585 - .400 * row, .375, .335])
            density = data[method]
            mean = (np.average(axis, weights=density.sum(0)), np.average(axis, weights=density.sum(1)))
            image = _density_panel(ax, density, [threshold(density, m) for m in MASSES], mean, data["truth"], norm)
            ax.set_ylim(Y_LIMITS)
            ax.set_title(title, fontfamily="sans-serif", fontsize=9.5, pad=2.5)
            ax.tick_params(length=2.2, width=.5, pad=2, left=column == 0, labelleft=column == 0,
                           bottom=row == 1, labelbottom=row == 1)
            if column == 0:
                ax.set_ylabel(r"Recovery $\theta_2$")
            if row == 1:
                ax.set_xlabel(r"Transmission $\theta_1$", labelpad=2)
        bar = fig.colorbar(image, cax=fig.add_axes([.885, .185, .015, .735]), ticks=[-4, -2, 0, 2, 4, 6])
        bar.ax.set_yticklabels([r"$\leq -4$", r"$-2$", "0", "2", "4", "6"])
        bar.ax.tick_params(length=2, width=.5, pad=2)
        bar.outline.set_linewidth(.45)
        bar.set_label("Log density", labelpad=2)
        _marker_key(fig, MASSES)
        fig.savefig(HERE / "sir-ten-step-comparison.pdf", backend="pgf", dpi=300)
