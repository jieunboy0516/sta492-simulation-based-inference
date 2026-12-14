"""Fit q_phi(theta|s) by NPE, q_phi(s|theta) by NLE and r_phi(theta,s) by NRE on the same simulations.

All three use the same pairs, hidden layers, optimizer, batches and number of epochs.
Input: simulations.npz    Run: python train.py    Writes: densities.npz, fit.json, weights.pt
"""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
WIDTH, COMPONENTS = 128, 5
BATCH, EPOCHS, LR = 512, 60, 1e-3
SEED = 1
GRID = 200          # midpoint grid on the unit square
CELL_DRAWS = 32     # uniform draws per count vector when turning the NLE density into a probability
torch.set_num_threads(2)


def exact_log_posterior(t1, t2, s):
    """Uniform prior times prod_t h_theta(z_t | z_{t-1}), up to a constant."""
    k = torch.arange(1, 5)
    infected = (s[..., :4] * torch.log(-torch.expm1(k * torch.log1p(-t1)[..., None]))).sum(-1)
    return infected + s[..., 4] * torch.log1p(-t1) + s[..., 5] * torch.log(t2) + s[..., 6] * torch.log1p(-t2)


class MDN(nn.Module):
    """Mixture of COMPONENTS Gaussians with full covariances. Each precision has Cholesky factor L."""
    def __init__(self, context, dim):
        super().__init__()
        self.dim, self.tril = dim, torch.tril_indices(dim, dim, -1)
        self.net = mlp(context, COMPONENTS * (1 + 2 * dim + self.tril.shape[1]))

    def log_prob(self, y, context):
        out = self.net(context).reshape(len(context), COMPONENTS, -1)
        log_mix, mean, log_diag, lower = out.split([1, self.dim, self.dim, self.tril.shape[1]], -1)
        L = torch.diag_embed(log_diag.exp())
        L[..., self.tril[0], self.tril[1]] = lower
        u = (L @ (y[:, None] - mean)[..., None]).squeeze(-1)
        log_normal = -.5 * u.square().sum(-1) + log_diag.sum(-1) - .5 * self.dim * math.log(2 * math.pi)
        return torch.logsumexp(F.log_softmax(log_mix.squeeze(-1), 1) + log_normal, 1)


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                         nn.Linear(WIDTH, outputs))


def fit(method, model, train, valid):
    """train and valid hold (theta, s, s_cell), standardized. s_cell adds uniform noise to the counts."""
    def loss(theta, s, s_cell):
        if method == "npe":
            return -model.log_prob(theta, s).mean()
        if method == "nle":
            return -model.log_prob(s_cell, theta).mean()
        joint = model(torch.cat((theta, s), 1))
        product = model(torch.cat((theta, s.roll(1, 0)), 1))
        return (F.softplus(-joint).mean() + F.softplus(product).mean()) / 2

    steps = math.ceil(len(train[0]) / BATCH)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * steps)
    history, best = [], math.inf
    for epoch in range(EPOCHS):
        for i in torch.randperm(len(train[0])).split(BATCH):
            value = loss(*(a[i] for a in train))
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            schedule.step()
        with torch.no_grad():
            history.append(loss(*valid).item())
        if history[-1] < best:
            best, state = history[-1], {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return history


def main():
    torch.manual_seed(SEED)
    data = np.load(HERE / "simulations.npz")
    n, m = int(data["n_train"]), int(data["n_valid"])
    theta = torch.tensor(data["theta"], dtype=torch.float64)
    counts = torch.tensor(data["s"], dtype=torch.float64)
    z = torch.logit(theta)                              # NPE density lives on R^2
    s = torch.log1p(counts)
    s_cell = torch.log1p(counts + torch.rand_like(counts))
    zm, zs = z[:n].mean(0), z[:n].std(0)
    sm, ss = s_cell[:n].mean(0), s_cell[:n].std(0)
    arrays = [((a - b) / c).float() for a, b, c in ((z, zm, zs), (s, sm, ss), (s_cell, sm, ss))]
    train, valid = [a[:n] for a in arrays], [a[n:n+m] for a in arrays]

    axis = (torch.arange(GRID, dtype=torch.float64) + .5) / GRID
    t2, t1 = (a.ravel() for a in torch.meshgrid(axis, axis, indexing="ij"))
    grid = torch.stack((t1, t2), 1)
    grid_z = ((torch.logit(grid) - zm) / zs).float()
    log_jacobian = -(torch.log(grid) + torch.log1p(-grid)).sum(1)

    @torch.no_grad()
    def log_posterior(method, model, count):
        context = ((torch.log1p(count) - sm) / ss).float().expand(len(grid), -1)
        if method == "npe":
            return model.log_prob(grid_z, context) + log_jacobian
        if method == "nre":
            return model(torch.cat((grid_z, context), 1)).squeeze(1).double()
        cell = torch.log1p(count + torch.rand(CELL_DRAWS, 7, dtype=torch.float64))
        values = [model.log_prob(((y - sm) / ss).float().expand(len(grid), -1), grid_z) - y.sum() for y in cell]
        return torch.logsumexp(torch.stack(values), 0)

    def density(log_values):                            # rows are theta_2, columns are theta_1
        return (torch.softmax(log_values.double(), 0) * GRID**2).reshape(GRID, GRID).numpy()

    models = {"npe": MDN(7, 2), "nle": MDN(2, 7), "nre": mlp(9, 1)}
    observed = torch.tensor(data["observed"], dtype=torch.float64)
    result = dict(axis=axis.numpy(), truth=data["truth"], exact=density(exact_log_posterior(t1, t2, observed)))
    tests = counts[n+m:]
    exact_tests = [density(exact_log_posterior(t1, t2, c)) for c in tests]
    info = dict(train=n, valid=m, test=len(tests), width=WIDTH, hidden_layers=2, components=COMPONENTS, batch=BATCH,
                epochs=EPOCHS, lr=LR, seed=SEED, grid=GRID, cell_draws=CELL_DRAWS, observed=observed.tolist())
    for method, model in models.items():
        start = time.time()
        history = fit(method, model, train, valid)
        seconds = time.time() - start
        result[method] = density(log_posterior(method, model, observed))
        tv = lambda p, q: float(np.abs(p - q).sum() / 2 / GRID**2)
        test_tv = np.array([tv(density(log_posterior(method, model, c)), e) for c, e in zip(tests, exact_tests)])
        result[method + "_test_tv"] = test_tv
        info[method] = dict(parameters=sum(p.numel() for p in model.parameters()), seconds=seconds,
                            selected_epoch=int(np.argmin(history)) + 1, validation_loss=history,
                            total_variation=tv(result[method], result["exact"]),
                            test_total_variation_median=float(np.median(test_tv)),
                            test_total_variation_mean=float(test_tv.mean()))
        print(method, {k: v for k, v in info[method].items() if k != "validation_loss"}, flush=True)
    np.savez_compressed(HERE / "densities.npz", **result)
    (HERE / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
    torch.save({k: v.state_dict() for k, v in models.items()}, HERE / "weights.pt")


if __name__ == "__main__":
    main()
