"""NPE posterior for the SIR task beside the exact SIR posterior (report, Normalizing Flows).

Uses: observation_schedules/visits5_10/regions.npz, the saved densities behind Figure 5(a) of visits5_10,
      and the density panel from misspecification/plot.py. Nothing is refit.
Run: python npe/posterior_figure.py
Writes: report/figures/npe-sir-posterior.pdf
"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from misspecification.plot import FONT, LOG_DENSITY_FLOOR, _density_panel, _marker_key, mpl, plt

REGIONS = HERE.parent / "observation_schedules/visits5_10/regions.npz"
OUTPUT = HERE.parents[2] / "report/figures/npe-sir-posterior.pdf"

if __name__ == "__main__":
    data = np.load(REGIONS)
    peak = max(data["sir_reference"].max(), data["sir_npe"].max())
    norm = mpl.colors.Normalize(LOG_DENSITY_FLOOR, np.ceil(np.log(peak)), clip=True)
    with mpl.rc_context(FONT):
        fig = plt.figure(figsize=(5.68, 2.15))
        for column, (method, title) in enumerate((("reference", "Exact posterior"), ("npe", "NPE"))):
            ax = fig.add_axes([.095 + .400 * column, .315, .375, .575])
            key = f"sir_{method}"
            image = _density_panel(ax, data[key], data[key + "_threshold"], data[key + "_mean"], data["truth"], norm)
            ax.set_title(title, fontfamily="sans-serif", fontsize=9.5, pad=2.5)
            ax.set_xlabel(r"Transmission $\theta_1$", labelpad=2)
            ax.tick_params(length=2.2, width=.5, pad=2, left=column == 0, labelleft=column == 0)
            if column == 0:
                ax.set_ylabel(r"Recovery $\theta_2$")
        bar = fig.colorbar(image, cax=fig.add_axes([.885, .315, .015, .575]), ticks=[-4, -2, 0, 2, 4, 6])
        bar.ax.set_yticklabels([r"$\leq -4$", r"$-2$", "0", "2", "4", "6"])
        bar.ax.tick_params(length=2, width=.5, pad=2)
        bar.outline.set_linewidth(.45)
        bar.set_label("Log density", labelpad=2)
        _marker_key(fig, data["levels"])
        fig.savefig(OUTPUT, backend="pgf", dpi=300)
    print(OUTPUT)
