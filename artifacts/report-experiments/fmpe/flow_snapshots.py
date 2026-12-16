"""Report Figure 7: four snapshots of the group presentation's saved conditional SIR flow.

Reads the frames stored in presentation/group-presentation/sir-talk/flow-data.html (positions of
16,384 reference draws, the fitted velocity field and density heatmaps at each time) and redraws
four of them. The flow itself was fitted for the presentation; this script does no training.
Run: python fmpe/flow_snapshots.py   Writes: report/figures/flow-snapshots.pdf
"""

import base64
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from matplotlib import patheffects
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from misspecification.plot import FONT, mpl, plt

PROJECT = HERE.parents[2]
DATA = PROJECT / "presentation/group-presentation/sir-talk/flow-data.html"
OUTPUT = PROJECT / "report/figures/flow-snapshots.pdf"


def draw_view(ax, frame, extent, view, side, cmap):
    # The slide PNG is indexed by fraction of the frame's peak density.
    encoded = frame["heatmap"][view].split(",", 1)[1]
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        density = np.asarray(image, dtype=float) / 255
    ax.imshow(density, extent=extent, origin="upper", cmap=cmap,
              norm=Normalize(0, 1), interpolation="bilinear")

    xmin, xmax, ymin, ymax = extent
    centers = (np.arange(side) + .5) / side
    x, y = np.meshgrid(xmin + centers * (xmax - xmin), ymin + centers * (ymax - ymin))
    velocity = np.asarray(frame["velocities"][view]).reshape(side, side, 2)
    sites = np.s_[1::2, 1::2]
    # Arrow displacement is 0.09 times the instantaneous velocity in data units.
    arrows = ax.quiver(x[sites], y[sites], velocity[sites][:, :, 0], velocity[sites][:, :, 1],
                       angles="xy", scale_units="xy", scale=1/.09, units="inches",
                       width=.0085, headwidth=3.3, headlength=4.3, minshaft=1,
                       minlength=0, color="#f8f9f6", zorder=3)
    arrows.set_path_effects([patheffects.withStroke(linewidth=.65, foreground="#35414b")])

    # Draw identical particle identities in every panel.
    points = np.asarray(frame["points"])[::2]
    ax.scatter(*points.T, s=5, facecolor="#ff9954", edgecolor="#482510", linewidth=.45, zorder=4)
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
    ax.tick_params(length=2.0, width=.45, pad=1.6, labelsize=7.2)
    for spine in ax.spines.values():
        spine.set(linewidth=.45, edgecolor="#677278")


def main():
    payload = DATA.read_text().split(">", 1)[1].rsplit("</script>", 1)[0]
    animation = json.loads(payload)
    frames, views = animation["frames"], animation["views"]
    cmap = ListedColormap(animation["colors"])
    titles = (r"Reference $(t=0)$", r"$t=1/3$", r"$t=2/3$", r"Posterior $(t=1)$")
    with mpl.rc_context(FONT):
        fig, axes = plt.subplots(2, 4, figsize=(5.68, 3.37))
        fig.subplots_adjust(left=.092, right=.985, bottom=.162, top=.91, wspace=.12, hspace=.18)
        for column, title in enumerate(titles):
            frame = frames[column * (len(frames) - 1) // 3]
            for row, extent in enumerate(views):
                ax = axes[row, column]
                draw_view(ax, frame, extent, row, animation["gridSide"], cmap)
                ticks = (-2, 0, 2) if row == 0 else (0, .5, 1)
                labels = [f"${tick:g}$" for tick in ticks]
                ax.set_xticks(ticks, labels=labels)
                ax.set_yticks(ticks, labels=labels)
                ax.tick_params(labelleft=column == 0)
                if column == 0:
                    ax.set_ylabel(r"$\theta_2$", size=8.5, labelpad=1.8)
            axes[0, column].set_title(title, fontsize=9.0, pad=4)
            # Outline the lower view's limits on the full trajectory plot.
            x0, x1, y0, y1 = views[1]
            box = Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=.55,
                            edgecolor="#fff", linestyle=(0, (2.8, 2)), facecolor="none", zorder=5)
            box.set_path_effects([patheffects.withStroke(linewidth=1.15, foreground="#293641")])
            axes[0, column].add_patch(box)
        fig.text(.54, .079, r"$\theta_1$", size=8.5, ha="center")
        fig.text(.49, .029, "Fraction of peak density", size=8, ha="right", va="center")
        bar = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
                           cax=fig.add_axes([.515, .0225, .29, .015]), orientation="horizontal")
        bar.set_ticks([0, .5, 1], labels=["0", "0.5", "1"])
        bar.ax.xaxis.set_ticks_position("top")
        bar.ax.tick_params(length=1.4, width=.4, pad=1, labelsize=6.7)
        bar.outline.set_linewidth(.4)
        fig.savefig(OUTPUT, backend="pgf", dpi=350)
        plt.close(fig)


if __name__ == "__main__":
    main()
