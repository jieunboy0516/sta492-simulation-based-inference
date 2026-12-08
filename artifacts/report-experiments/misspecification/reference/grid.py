"""Estimate a grid density from fresh Gibbs draws (run.py). The report's original grid uses published_grid.py."""
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
DRAWS = HERE  # Contains sir-draws.npz and spir-draws.npz from run.py.
GRID_SIZE = 176
BANDWIDTH = "scott"
OUTPUT = HERE / "densities.npz"

if __name__ == "__main__":
    axis = (np.arange(GRID_SIZE) + 0.5) / GRID_SIZE
    theta1, theta2 = np.meshgrid(axis, axis)
    points = np.stack((theta1.ravel(), theta2.ravel()))
    arrays = {}
    for model in ("sir", "spir"):
        with np.load(DRAWS / (model + "-draws.npz")) as data:
            samples = data["theta"].reshape(-1, 2)
            density = gaussian_kde(samples.T, bw_method=BANDWIDTH)(points).reshape(theta1.shape)
            arrays[model + "_reference"] = density / density.mean()
            arrays[model + "_observed"] = data["observed"]
            arrays[model + "_tau"] = data["tau"]
            arrays["visits"], arrays["truth"] = data["visits"], data["truth"]
    np.savez_compressed(OUTPUT, transmission=axis, recovery=axis, bandwidth=BANDWIDTH, **arrays)
    print(OUTPUT)
