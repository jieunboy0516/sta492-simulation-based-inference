"""Fit a conditional spline flow by maximum likelihood on simulated (theta, x)."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from zuko.flows import NSF

from cosine_data import f

HERE = Path(__file__).resolve().parent
SEED = 492
PAIRS = 65536
BATCH = 512
EPOCHS = 150
VALIDATION_PAIRS = 8192
PATIENCE = 24
RATE = 0.001
LAYERS = 4
WIDTH = 64
BINS = 8
GRID = 240
OBSERVATION = 0.


def prior_coordinates(theta):
    # Map the bounded uniform prior to a standard normal in each coordinate.
    return torch.erfinv(theta / np.pi) * np.sqrt(2.)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    theta = rng.uniform(-np.pi, np.pi, (PAIRS, 2))
    observations = f(*theta.T) + rng.normal(size=PAIRS)
    z = prior_coordinates(torch.tensor(theta)).float()
    x = torch.tensor(observations, dtype=torch.float32)[:, None]
    flow = NSF(2, context=1, transforms=LAYERS, bins=BINS, hidden_features=(WIDTH, WIDTH))
    optimizer = torch.optim.Adam(flow.parameters(), lr=RATE)
    validation_theta = rng.uniform(-np.pi, np.pi, (VALIDATION_PAIRS, 2))
    validation_z = prior_coordinates(torch.tensor(validation_theta)).float()
    validation_x = torch.tensor(f(*validation_theta.T) + rng.normal(size=VALIDATION_PAIRS),
                                dtype=torch.float32)[:, None]
    history = []
    best_loss = np.inf
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        for idx in torch.randperm(PAIRS).split(BATCH):
            loss = -flow(x[idx]).log_prob(z[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation_loss = -torch.cat([
                flow(xb).log_prob(zb) for xb, zb in zip(validation_x.split(BATCH), validation_z.split(BATCH))
            ]).mean().item()
        history.append(validation_loss)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_weights = deepcopy(flow.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
        if epoch % 10 == 0:
            print(epoch, validation_loss, flush=True)
    flow.load_state_dict(best_weights)

    axis = -np.pi + (np.arange(GRID) + .5) * (2 * np.pi / GRID)
    t1, t2 = np.meshgrid(axis, axis)
    grid = prior_coordinates(torch.tensor(np.column_stack((t1.ravel(), t2.ravel())))).float()
    with torch.no_grad():
        model = flow(torch.tensor([OBSERVATION]))
        log_q = torch.cat([model.log_prob(chunk) for chunk in grid.split(2048)])
        # dz/dtheta = 1 / (2*pi*standard_normal_density(z)) in each coordinate.
        log_jacobian = grid.square().sum(1) / 2 - np.log(2 * np.pi)
        fitted = (log_q + log_jacobian).exp().numpy().reshape(GRID, GRID)
    exact = np.exp(-.5 * (OBSERVATION - f(t1, t2))**2)
    area = (2 * np.pi / GRID)**2
    exact /= exact.sum() * area
    np.savez_compressed(HERE / "densities.npz", axis=axis, exact=exact, fitted=fitted)
    settings = dict(seed=SEED, pairs=PAIRS, batch=BATCH, epochs_run=epoch, max_epochs=EPOCHS, best_epoch=best_epoch,
                    patience=PATIENCE, validation_pairs=VALIDATION_PAIRS, validation_nll_z=history, learning_rate=RATE,
                    transforms=LAYERS, hidden_features=[WIDTH, WIDTH], bins=BINS, grid=GRID,
                    x=OBSERVATION, fitted_grid_mass=float(fitted.sum()*area),
                    grid_total_variation=float(abs(fitted-exact).sum()*area/2))
    (HERE / "fit.json").write_text(json.dumps(settings, indent=2) + "\n")
    from posterior import plot_comparison
    plot_comparison()
