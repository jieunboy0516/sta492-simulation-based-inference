"""Plot the saved expected coverage curves and paired calibration differences."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from train import DATA, HERE

SEED, BOOT = 6204, 10000
rng = np.random.default_rng(SEED)
data = np.load(HERE / "coverage.npz")
original = np.load(DATA / "epc-npe.npz")
valid = data["feasible"]
assert np.array_equal(valid, original["feasible"])
levels, taus = data["gammas"], data["taus"]
reference = int(data["reference_draws"])
assert reference == int(original["reference_draws"]) > 0
cases = np.broadcast_to(taus[:, None], valid.shape)[valid]
seeds = data["seeds"]
single, ensemble, neutral = "#B14A22", "#006981", "#8596A5"
plt.rcParams.update({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
                     "axes.edgecolor": "#b1bec4", "pdf.fonttype": 42})
fig, axs = plt.subplots(2, 3, figsize=(10.4, 6.8), layout="constrained")
effect = axs.flat[-1]
summary, curves = [], []


def error(epc):
    return np.abs(epc - levels).mean(axis=-1)


def gain(epc):
    err = error(epc)
    return np.stack([err[..., 0] - err[..., -1],
                     err[..., :-1].mean(axis=-1) - err[..., -1]], axis=-1)


for i, tau in enumerate(taus):
    ax = axs.flat[i]
    counts = data["inside"][cases == tau]
    n = len(counts)
    probs = counts / reference
    epc = probs.mean(axis=0)
    saved = original["inside"][i, valid[i]].mean(axis=0) / original["reference_draws"]
    print("Maximum EPC deviation from report", tau, np.max(abs(saved - epc[0])))
    # Pair all estimators on each outbreak and resample entire outbreaks.
    freq = rng.multinomial(n, np.full(n, 1/n), BOOT) / n
    replicates = np.einsum("bn,nkl->bkl", freq, probs)
    delta = gain(epc)
    lower, upper = np.quantile(gain(replicates), [.025, .975], axis=0)
    idx = np.flatnonzero(levels == .9)[0]
    summary.append([tau, n, epc[0, idx], epc[:-1, idx].mean(), epc[-1, idx],
                    error(epc)[0], error(epc)[:-1].mean(), error(epc)[-1],
                    *np.column_stack([delta, lower, upper]).ravel()])
    for k, label in enumerate([*seeds, "mixture"]):
        for j, level in enumerate(levels):
            curves.append([tau, n, label, level, counts[:, k, j].sum(), n * reference, epc[k, j]])
    ax.plot([0, 1], [0, 1], "--", lw=1, color="#505960", label="Ideal")
    ax.plot(levels, epc[1:-1].T, color=neutral, alpha=.72, lw=1)
    ax.plot([], [], color=neutral, label="Other single fits")
    ax.plot(levels, epc[0], color=single, lw=2, label="Report NPE")
    ax.plot(levels, epc[-1], color=ensemble, lw=2.3, label="Five-fit mixture")
    ax.set(title=fr"$\tau={tau}$   ·   {n} outbreaks", xlim=(0,1), ylim=(0,1),
           xticks=np.arange(0,1.1,.2), yticks=np.arange(0,1.1,.2), aspect="equal")
    if i in (0,3):
        ax.set_ylabel("Expected coverage")
    if i >= 2:
        ax.set_xlabel("Nominal coverage")
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    for k, (color, label) in enumerate([(single, "vs. report fit"), (ensemble, "vs. mean single error")]):
        y = tau + (k-.5)*.26
        effect.hlines(y, lower[k]*100, upper[k]*100, color=color, lw=1.7)
        effect.scatter(delta[k]*100, y, color=color, s=22, label=label if i == 0 else None)

effect.axvline(0, color="#505960", ls="--", lw=1)
effect.set(title="Reduction in calibration error", yticks=taus, ylim=(6,-.5),
           ylabel=r"Delay $\tau$", xlabel="Percentage points  ·  95% bootstrap CI")
effect.legend(loc="lower right", frameon=False, fontsize=9)
for ax in axs.flat:
    ax.set_axisbelow(True)
    ax.grid(True, color="#e7edef", lw=.65)
    ax.tick_params(length=0, pad=5)
fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="outside upper center",
           ncol=4, frameon=False)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"ensemble.{ext}", dpi=210)
for stem, header, rows in [
    ("curves", "tau,outbreaks,model,nominal,inside,total,epc", curves),
    ("summary", "tau,outbreaks,epc90_report,epc90_mean_single,epc90_mixture,mae_report,mae_mean_single,mae_mixture,gain_report,low_report,high_report,gain_mean,low_mean,high_mean", summary)
]:
    with (HERE / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split(","))
        writer.writerows(rows)
