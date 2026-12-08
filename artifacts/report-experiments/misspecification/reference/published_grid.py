"""Reconstruct Figure 5's original reference grids from its saved conditional Beta shapes."""
import json
from pathlib import Path
import numpy as np
from scipy.special import betainc

HERE = Path(__file__).resolve().parent
DRAWS = HERE.parent / "published/reference"
OBSERVATIONS = HERE.parent / "published/posterior-grids.npz"
GRID_SIZE = 176
OUTPUT = HERE / "published-reference-grids.npz"


def beta_bin_masses(shapes, edges):
    unique, index = np.unique(shapes, axis=0, return_inverse=True)
    return np.diff(betainc(unique[:, :1], unique[:, 1:], edges), axis=1)[index]


if __name__ == "__main__":
    edges = np.linspace(0, 1, GRID_SIZE + 1)
    centers = (np.arange(GRID_SIZE) + 0.5) / GRID_SIZE
    with np.load(OBSERVATIONS) as data:
        arrays = {k: data[k] for k in ("sir_observed", "spir_observed", "visits", "truth")}
    fit = json.loads(OBSERVATIONS.with_name("effective-settings.json").read_text())["posterior"]
    arrays["spir_tau"] = fit["spir_delay"]
    for model in ("sir", "spir"):
        filename = DRAWS / (model + "-reference-draws.npz")
        with np.load(filename) as saved:
            # Last four columns are the conditional Beta shapes for theta1 and theta2.
            draws = saved["draws"].reshape(-1, 7)
            p = beta_bin_masses(draws[:, 3:5], edges)
            q = beta_bin_masses(draws[:, 5:7], edges)
        arrays[model + "_reference"] = (q.T @ p) * (GRID_SIZE**2 / len(draws))
    np.savez_compressed(OUTPUT, transmission=centers, recovery=centers, edges=edges, **arrays)
    print(OUTPUT)
