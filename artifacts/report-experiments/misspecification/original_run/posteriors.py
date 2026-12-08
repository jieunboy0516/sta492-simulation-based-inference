"""Numerical results for Figure 5. Grid rows index recovery, columns transmission."""
import csv
from pathlib import Path

import numpy as np


MODELS = ("sir", "spir")
METHODS = ("reference", "npe", "fmpe")


def summarize(settings, grids, observations, output_dir):
    """Integrate grid masses and save coordinates, densities and exact HPD masks."""
    truth = np.asarray(settings["theta"], dtype=float)
    side = settings["posterior"]["grid_size"]
    edges = np.linspace(0., 1., side + 1)
    centers = (np.arange(side) + 0.5) / side
    tx, ty = np.minimum((truth * side).astype(int), side - 1)
    levels = np.asarray(settings["figure"]["credible_masses"])
    if levels.shape != (2,) or not 0 < levels[0] < levels[1] < 1:
        raise ValueError("Set two increasing credible masses strictly between 0 and 1.")
    arrays = dict(transmission=centers, recovery=centers, edges=edges,
                  levels=levels, truth=truth, visits=np.asarray(settings["posterior"]["visits"]))
    panels = {}
    counts = {}
    for model in MODELS:
        maps = observations[model]
        arrays[f"{model}_observed"] = maps
        counts[model] = maps.sum(axis=(1, 2)).tolist()
        for method in METHODS:
            key = f"{model}_{method}"
            density = np.asarray(grids[key], dtype=float)
            if (density.shape != (side, side) or not np.isfinite(density).all() or
                    density.min() < 0 or not np.isclose(density.mean(), 1.0, rtol=1e-5)):
                raise ValueError(f"{key} must be a normalized density on the parameter square.")
            mass = density / density.sum()
            mean = [float(mass.sum(axis=0) @ centers), float(mass.sum(axis=1) @ centers)]
            descending = np.sort(density.ravel())[::-1]
            cumulative = np.cumsum(descending)
            thresholds = descending[np.searchsorted(cumulative, levels * cumulative[-1])]
            masks = density[None, :, :] >= thresholds[:, None, None]
            regions = []
            for level, threshold, mask in zip(levels, thresholds, masks):
                cells = int(mask.sum())
                regions.append(dict(level=float(level), density_threshold=float(threshold),
                                    cells=cells, total_cells=density.size, area=cells / density.size,
                                    achieved_mass=float(mass[mask].sum()),
                                    contains_truth=bool(mask[ty, tx])))
            panels[key] = dict(mean=mean, regions=regions)
            arrays[key] = density
            arrays[f"{key}_hpd"] = masks

    comparisons = {}
    for model in MODELS:
        reference = panels[f"{model}_reference"]["regions"][-1]
        for method in ("npe", "fmpe"):
            key = f"{model}_{method}"
            estimated = panels[key]["regions"][-1]
            comparisons[key] = dict(
                level=reference["level"], cells=estimated["cells"], reference_cells=reference["cells"],
                percent_area_change=100 * (estimated["cells"] - reference["cells"]) / reference["cells"])

    np.savez_compressed(Path(output_dir) / "posterior-grids.npz", **arrays)
    with (Path(output_dir) / "credible-regions.csv").open("w", newline="", encoding="utf-8") as file:
        table = csv.writer(file)
        table.writerow(("generating_model", "method", "credible_mass", "recovery_row",
                        "transmission_column", "theta1_center", "theta2_center"))
        for model in MODELS:
            for method in METHODS:
                for level, mask in zip(levels, arrays[f"{model}_{method}_hpd"]):
                    for row, col in np.argwhere(mask):
                        table.writerow((model, method, level, row, col, centers[col], centers[row]))
    return dict(visible_counts=counts, truth_cell=dict(row=int(ty), column=int(tx)),
                panels=panels, area_comparisons=comparisons)


def print_comparison(summary, visits):
    for model in MODELS:
        print(f"{model.upper()} visible cells at steps {visits}: {summary['visible_counts'][model]}")
        for method in METHODS:
            key = f"{model}_{method}"
            panel = summary["panels"][key]
            print(f"  {method}: posterior mean = {panel['mean']}")
            for r in panel["regions"]:
                print(f"    {r['level']:.0%} HPD: {r['cells']}/{r['total_cells']} grid cells, "
                      f"area={r['area']:.9g}, contains generating pair={r['contains_truth']}")
            if method != "reference":
                change = summary["area_comparisons"][key]["percent_area_change"]
                print(f"    area change from generating-model reference: {change:+.6f}%")
