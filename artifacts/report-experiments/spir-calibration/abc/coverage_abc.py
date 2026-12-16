"""Rejection ABC and expected SIR posterior mass for the report's SPIR outbreaks."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1]
BANK = REPORT / "observation_schedules/visits5_10/training-bank.npz"
DATA = REPORT / "expected_coverage/visits5_10/results"
SETTINGS = [("Hamming", 128), ("Summaries", 128), ("Summaries", 512)]
LEVELS = np.arange(1, 20) / 20
GRID, THIN, RESAMPLES, SEED = 256, 16, 10000, 492
COLORS = ["#178780", "#769d3b", "#e2a02c", "#d35a2c", "#783e88"]


def summaries(x):
    """Count, mean radius, adjacent infected pairs at each visit and cross-visit overlap."""
    side = x.shape[-1]
    r = np.arange(side) - (side - 1) / 2
    count = x.sum(axis=(-1, -2))
    radius = (x * np.hypot(r[:, None], r)).sum(axis=(-1, -2)) / count.clip(min=1)
    edges = ((x[:, :, 1:] & x[:, :, :-1]).sum(axis=(-1, -2))
             + (x[:, :, :, 1:] & x[:, :, :, :-1]).sum(axis=(-1, -2)))
    return np.column_stack((count, radius, edges, (x[:, 0] & x[:, 1]).sum(axis=(-1, -2))))


def hpd_regions(theta, ref):
    """Reflected binned KDE, integrating each cell as a constant density."""
    hist = np.histogram2d(*theta.T, bins=GRID, range=[[0, 1], [0, 1]])[0]
    bandwidth = theta.std(axis=0, ddof=1) * len(theta)**(-1/6)
    mass = gaussian_filter(hist / len(theta), bandwidth * GRID, mode="reflect")
    ordered = np.sort(mass.ravel())[::-1]
    thresholds = ordered[np.searchsorted(ordered.cumsum(), LEVELS)]
    # First nominal level index containing each cell. len(LEVELS) denotes outside.
    first = np.searchsorted(-thresholds, -mass, side="left").astype(np.uint8)
    cells = (ref * GRID).astype(int).clip(0, GRID - 1)
    ranks = first[tuple(cells.T)]
    counts = (ranks[:, None] <= np.arange(len(LEVELS))).sum(axis=0)
    actual = np.bincount(first.ravel(), weights=mass.ravel(), minlength=len(LEVELS)+1).cumsum()[:-1]
    assert np.allclose(actual, LEVELS, atol=.002)
    return first, counts, actual, bandwidth


def run():
    bank = np.load(BANK)
    obs = np.load(DATA / "observations.npz")
    ref = np.load(DATA / "reference.npz")
    assert np.array_equal(bank["visits"], obs["visits"]) and np.array_equal(ref["taus"], obs["taus"])
    n = int(bank["n_train"])
    theta = bank["theta"][:n]
    x = np.unpackbits(bank["maps"][:n], axis=1).reshape(n, *bank["map_shape"]).astype(bool)
    s = summaries(x)
    sd = s.std(axis=0)
    feasible = ref["feasible"]
    reference = ref["theta"][:, :, :, ::THIN].reshape(*feasible.shape, -1, 2)
    out_shape = (len(SETTINGS), *feasible.shape)
    inside = np.full((*out_shape, len(LEVELS)), -1)
    actual = np.full(inside.shape, np.nan)
    first = np.full((*out_shape, GRID, GRID), 255, dtype=np.uint8)
    bandwidth = np.full((*out_shape, 2), np.nan)
    accepted = np.full((*out_shape, max(k for _, k in SETTINGS)), -1)
    tolerance = np.full(out_shape, np.nan)
    for i, j in zip(*np.where(feasible)):
        y = obs["observed"][i, j]
        distances = {"Hamming": (x != y).sum(axis=(1, 2, 3)),
                     "Summaries": np.linalg.norm((s - summaries(y[None])) / sd, axis=1)}
        for m, (name, k) in enumerate(SETTINGS):
            d = distances[name]
            keep = np.argsort(d, kind="stable")[:k]
            accepted[m, i, j, :k] = keep
            tolerance[m, i, j] = d[keep[-1]]
            first[m,i,j], inside[m,i,j], actual[m,i,j], bandwidth[m,i,j] = hpd_regions(theta[keep], reference[i,j])
    np.savez_compressed(HERE / "abc.npz", taus=obs["taus"], feasible=feasible, levels=LEVELS,
                        distance=[a for a,b in SETTINGS], k=[b for a,b in SETTINGS], n_train=n,
                        first_level=first, edges=np.linspace(0,1,GRID+1), bandwidth=bandwidth,
                        inside=inside, abc_mass=actual, reference_draws=reference.shape[-2],
                        thin=THIN, accepted=accepted, tolerance=tolerance, sd=sd, seed=SEED, resamples=RESAMPLES)


def plot():
    data = np.load(HERE / "abc.npz")
    rng = np.random.default_rng(int(data["seed"]))
    count = int(data["reference_draws"])
    levels = data["levels"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.95), sharey=True)
    rows = []
    for ax, name, k in zip(axes, data["distance"], data["k"]):
        ax.set(title=f"{name} · {k} accepted", aspect="equal", xlim=(0,1), ylim=(0,1))
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(color="0.92", lw=.6)
        ax.plot([0,1], [0,1], "--", color=".42", lw=1.1, label="Nominal")
    for i, tau in enumerate(data["taus"]):
        ok = data["feasible"][i]
        n = ok.sum()
        indices = rng.integers(n, size=(int(data["resamples"]), n))
        for m, ax in enumerate(axes):
            inside = data["inside"][m,i,ok]
            epc = inside.mean(axis=0) / count
            lo, hi = np.quantile(inside[indices].mean(axis=1) / count, [.025,.975], axis=0)
            ax.fill_between(levels, lo, hi, color=COLORS[i], alpha=.11, lw=0)
            ax.plot(levels, epc, lw=1.85, color=COLORS[i], label=rf"$\tau={tau}$ ({n})")
            for j, level in enumerate(levels):
                rows.append([data["distance"][m], data["k"][m], tau, level, n, inside[:,j].sum(),
                             count*n, epc[j], lo[j], hi[j]])
    axes[0].set_ylabel("Expected coverage")
    fig.subplots_adjust(left=.065, right=.98, top=.9, bottom=.23, wspace=.13)
    fig.supxlabel(r"Nominal coverage $\gamma$", fontsize=10, y=.115)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.savefig(HERE / "coverage.pdf")
    fig.savefig(HERE / "coverage.png", dpi=200)
    with (HERE / "coverage.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("distance,k,tau,nominal,outbreaks,inside,total,epc,low95,high95".split(","))
        w.writerows(rows)


if __name__ == "__main__":
    run()
    plot()
