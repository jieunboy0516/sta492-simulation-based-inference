"""Figures for the AI-use reflection talk. Run from anywhere:
    ~/fun/sbi/.venv/bin/python make_figures.py
Inputs (copied into data/ so the talk is self-contained):
  data/feasibility.csv  <- ../../artifacts/report-experiments/observation_schedules/results/feasibility.csv
  ~/fun/sbi/artifacts/abc/plots/abc-epsilon-convergence.png (left panel is cropped)
Runtime numbers are the per-outbreak timings the assistant reported in chat on 2026-12-07.
"""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
INK, TEAL, GREY, RED = "#172c36", "#166c70", "#b8c2c4", "#a8442a"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Hoefler Text", "DejaVu Serif"],
                     "font.size": 15, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK})

def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)

# 1. Reference-posterior runtime per outbreak (seconds), as reported in chat.
fig, ax = plt.subplots(figsize=(6.4, 3.0))
labels = ["PyMC re-run\n(picked by the AI)", "old numba Gibbs\n(after I complained)"]
secs = [70, 2.5]
ax.barh(labels, secs, color=[RED, TEAL], height=0.55)
ax.errorbar(70, 0, xerr=10, color=INK, capsize=5, lw=1.2)
ax.text(82, 0, "60–80 s", va="center")
ax.text(5, 1, "2.5 s", va="center")
ax.invert_yaxis()
ax.set_xlabel("seconds per outbreak")
ax.set_xlim(0, 100)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "runtime.pdf")
plt.close(fig)

# 2. Share of SPIR outbreaks that SIR can explain, by visit schedule (tau = 1..4, 200 each).
rows = list(csv.DictReader(open(HERE / "data" / "feasibility.csv")))
order = ["9 10", "8 10", "7 10", "6 10", "5 10", "10"]
share = []
for s in order:
    r = [x for x in rows if x["visits"] == s and int(x["tau"]) >= 1]
    share.append(sum(int(x["feasible"]) for x in r) / sum(int(x["outbreaks"]) for x in r))
fig, ax = plt.subplots(figsize=(6.4, 3.2))
names = ["{" + s.replace(" ", ", ") + "}" for s in order]
cols = [RED] + [GREY] * 3 + [TEAL, TEAL]
ax.bar(names, [100 * v for v in share], color=cols, width=0.65)
for i, v in enumerate(share):
    ax.text(i, 100 * v + 2, f"{100 * v:.0f}%", ha="center", fontsize=13)
ax.set_ylim(0, 112)
ax.set_yticks([])
ax.set_xlabel("visit times")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "feasibility.pdf")
plt.close(fig)

# 3. Left panel of the ABC tolerance check.
im = Image.open(HERE.parents[2] / "artifacts" / "abc" / "plots" / "abc-epsilon-convergence.png")
w, h = im.size
im.crop((0, int(0.07 * h), w // 2, int(0.93 * h))).save(OUT / "abc-parabola.png")
print([f"{100*v:.1f}" for v in share])
