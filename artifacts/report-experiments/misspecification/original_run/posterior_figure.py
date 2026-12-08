"""Draw Figure 5 from the six densities and their full-square posterior summaries."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects, ticker
from matplotlib.lines import Line2D
import numpy as np


INK = "#26334a"
TRUTH = "#a43710"
FONT = {
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[scale=.88]{tgheros}",
    "font.family": "serif", "font.size": 8.5, "axes.unicode_minus": False,
}


def _density_panel(ax, grid, summary, theta, norm, figure):
    axis = (np.arange(len(grid)) + .5) / len(grid)
    with np.errstate(divide="ignore"):
        display_density = np.maximum(np.log(grid), norm.vmin)
    image = ax.imshow(display_density, extent=(0, 1, 0, 1), origin="lower", aspect="auto",
                      cmap="viridis", norm=norm, interpolation="nearest")
    # Summary thresholds and means include the full unit square. Only the view is cropped.
    inner, outer = summary["regions"]
    for region, style in ((outer, "--"), (inner, "-")):
        ax.contour(axis, axis, grid, levels=[region["density_threshold"]],
                   colors="white", linewidths=.85, linestyles=[style])
    ax.plot(*summary["mean"], "o", ms=4.0, mfc="white", mec=INK, mew=.85)
    ax.plot(*theta, "+", ms=7.3, color=TRUTH, mew=1.35,
            path_effects=[patheffects.withStroke(linewidth=2.4, foreground="white")])
    ax.set(xlim=figure["transmission_limits"], ylim=figure["recovery_limits"])
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    for spine in ax.spines.values():
        spine.set_linewidth(.45)
        spine.set_edgecolor("#77818b")
    return image


def _density_key(fig, image, norm):
    bar = fig.colorbar(image, cax=fig.add_axes([.888, .333, .015, .385]))
    interior = ticker.MaxNLocator(nbins=5).tick_values(norm.vmin, norm.vmax)
    ticks = [norm.vmin, *interior[(interior > norm.vmin) & (interior < norm.vmax)], norm.vmax]
    labels = [rf"$\leq {norm.vmin:g}$", *[f"{tick:g}" for tick in ticks[1:]]]
    bar.set_ticks(ticks, labels=labels)
    bar.ax.tick_params(length=2, width=.5, pad=2)
    bar.outline.set_linewidth(.45)
    bar.set_label("Log density", labelpad=2)
    bar.ax.yaxis.set_label_coords(4.45, .54)


def _marker_key(fig, masses):
    keys = [
        Line2D([], [], ls="", marker="+", ms=7, mew=1.3, color=TRUTH, label=r"Generating $\theta_*$"),
        Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=INK, label="Posterior mean"),
    ]
    for level, style in zip(masses, ("-", "--")):
        keys.append(Line2D([], [], color=INK, lw=.9, ls=style, label=rf"{100*level:g}\% region"))
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, .002), ncol=4,
               frameon=False, fontsize=8, handlelength=1.25, handletextpad=.4,
               columnspacing=1.3, borderaxespad=0)


def draw(settings, grids, panels, output_file):
    """Save the paired posterior comparison. Densities have recovery on rows."""
    figure = settings["figure"]
    levels = sorted(figure["credible_masses"])
    if len(levels) != 2:
        raise ValueError("Figure 5 uses two credible masses, one per contour style.")
    floor = float(figure["log_density_floor"])
    peak = max(float(grid.max()) for grid in grids.values())
    norm = mpl.colors.Normalize(floor, max(floor + 1, np.ceil(np.log(peak))), clip=True)
    delay = settings["posterior"]["spir_delay"]
    setting = "Misspecified" if delay else "Well-specified"
    columns = (("sir", 0, "(a) Well-specified"), ("spir", delay, f"(b) {setting}"))
    with mpl.rc_context(FONT):
        fig = plt.figure(figsize=(5.68, 4.55))
        try:
            for column, (model, tau, heading) in enumerate(columns):
                left = .103 + .393 * column
                fig.text(left + .18, .975, heading, ha="center", va="top",
                         fontfamily="sans-serif", fontweight="bold", fontsize=11)
                methods = (("reference", rf"$\tau={tau}$ reference"), ("npe", "NPE"), ("fmpe", "FMPE"))
                for row, (method, title) in enumerate(methods):
                    key = f"{model}_{method}"
                    ax = fig.add_axes([left, .668 - row * .260, .360, .211])
                    image = _density_panel(ax, grids[key], panels[key], settings["theta"], norm, figure)
                    ax.set_title(title, fontfamily="sans-serif", fontsize=9.5, pad=2.5)
                    ax.tick_params(length=2.2, width=.5, pad=2, left=column == 0,
                                   labelleft=column == 0, bottom=row == 2, labelbottom=row == 2)
            _density_key(fig, image, norm)
            fig.text(.029, .527, r"Recovery $\theta_2$", rotation=90, ha="center", va="center")
            fig.text(.478, .065, r"Transmission $\theta_1$", ha="center", va="center")
            _marker_key(fig, levels)
            fig.savefig(output_file, backend="pgf", dpi=300)
        finally:
            plt.close(fig)
