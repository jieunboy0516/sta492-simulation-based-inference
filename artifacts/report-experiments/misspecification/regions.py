"""Section 7.1. Include the highest-density cells until they contain the requested mass."""
from pathlib import Path
import csv
from os.path import relpath
import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference/published-reference-grids.npz"  # Or reference/densities.npz for a fresh fit.
NPE = HERE.parent / "npe/densities.npz"
FMPE = HERE.parent / "fmpe/densities.npz"
MASSES = (0.50, 0.90)
RESULTS = HERE / "results"
OUTPUT = RESULTS / "regions.npz"


def highest_density_region(density, level):
    ranked = np.sort(density.ravel())[::-1]
    total = np.cumsum(ranked)
    threshold = ranked[np.searchsorted(total, level * total[-1])]
    return threshold, density >= threshold


if __name__ == "__main__":
    densities = {}
    with np.load(REFERENCE) as ref:
        arrays = {k: ref[k] for k in ("truth", "visits", "transmission", "recovery", "spir_tau")}
        for method, path in (("reference", REFERENCE), ("npe", NPE), ("fmpe", FMPE)):
            with np.load(path) as grid:
                # Every method must see the same visits and use the same axes.
                for key in ("truth", "visits", "transmission", "recovery", "sir_observed", "spir_observed"):
                    np.testing.assert_allclose(grid[key], ref[key], err_msg=key)
                for model in ("sir", "spir"):
                    key = f"{model}_{method}"
                    densities[key] = grid[key]
    arrays.update(levels=MASSES, reference_file=relpath(REFERENCE, RESULTS),
                  npe_file=relpath(NPE, RESULTS), fmpe_file=relpath(FMPE, RESULTS))
    theta1, theta2 = arrays["transmission"], arrays["recovery"]
    arrays["edges"] = np.linspace(0, 1, len(theta1) + 1)
    col, row = np.minimum((arrays["truth"] * [len(theta1), len(theta2)]).astype(int),
                          [len(theta1)-1, len(theta2)-1])
    regions = {key: [highest_density_region(grid, level) for level in MASSES]
               for key, grid in densities.items()}
    with (RESULTS / "summary.csv").open("w", newline="") as file, (RESULTS / "cells.csv").open("w", newline="") as cells:
        summary, members = csv.writer(file), csv.writer(cells)
        summary.writerow(["model", "method", "mass", "cells", "total_cells", "achieved_mass",
                          "contains_truth", "area_change_percent", "mean_theta1", "mean_theta2"])
        members.writerow(["model", "method", "mass", "row", "column", "theta1", "theta2"])
        panel_order = (f"{m}_{f}" for m in ("sir", "spir") for f in ("reference", "npe", "fmpe"))
        for key in panel_order:
            density = densities[key]
            model, method = key.split("_")
            mass = density / density.sum()
            mean = (mass.sum(axis=0) @ theta1, mass.sum(axis=1) @ theta2)
            thresholds, masks = [], []
            for i, (threshold, mask) in enumerate(regions[key]):
                level = MASSES[i]
                n = int(mask.sum())
                _, reference_mask = regions[model + "_reference"][i]
                baseline = int(reference_mask.sum())
                change = 100 * (n - baseline) / baseline
                summary.writerow([model, method, level, n, mask.size, mass[mask].sum(),
                                  mask[row, col], change, *mean])
                members.writerows((model, method, level, r, c, theta1[c], theta2[r])
                                  for r, c in np.argwhere(mask))
                print(f"{model} {method} {level:.0%}: {n}/{mask.size} cells, "
                      f"contains truth={mask[row,col]}, area change={change:+.2f}%")
                thresholds.append(threshold)
                masks.append(mask)
            arrays.update({key: density, key + "_threshold": thresholds,
                           key + "_hpd": masks, key + "_mean": mean})
    np.savez_compressed(OUTPUT, **arrays)
