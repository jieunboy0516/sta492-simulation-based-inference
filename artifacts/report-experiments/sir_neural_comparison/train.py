"""Fit NPE, NLE, and NRE to the first cellular SIR update. Run: python train.py

Input: observation.json (numbers of new infections and recoveries in the report trajectory).
Output: eval.npz (posterior densities on a midpoint grid), fit.json, and weights.pt.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
TRIALS = (8, 4)  # exposed susceptible neighbours, initially infectious cells
N_TRAIN, N_VALID = 131072, 16384
DATA_SEED, NETWORK_SEED, BATCH_SEED = 71341, 1817, 9931
WIDTH, COMPONENTS = 96, 5
BATCH, EPOCHS, PATIENCE = 1024, 100, 20
INITIAL_LR, FINAL_LR = 0.001, 0.0001
GRID = 160
DEVICE = "cuda"


def simulate():
    # First update with a central 2x2 infectious square. Each of the eight
    # exposed neighbours shares exactly one edge with the square.
    rng = np.random.default_rng(DATA_SEED)
    theta = rng.uniform(size=(N_TRAIN + N_VALID, 2))
    counts = rng.binomial(TRIALS, theta)
    # Generate the logit in double precision before converting to float32.
    logits = np.log(theta) - np.log1p(-theta)
    return tuple(torch.as_tensor(a, dtype=torch.float32, device=DEVICE)
                 for a in (logits, counts))


def network(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                         nn.SiLU(), nn.Linear(WIDTH, output_dim))


def mixture_parameters(model, context):
    params = model(context).reshape(-1, COMPONENTS, 5)
    return F.log_softmax(params[..., 0], dim=1), params[..., 1:3], params[..., 3:5]


def npe_log_density(model, z, scaled_counts):
    # Density in z=logit(theta). The Jacobian is constant in the weights
    # and enters when evaluating the posterior density in theta.
    log_mix, mean, raw_scale = mixture_parameters(model, scaled_counts)
    scale = F.softplus(raw_scale) + 0.025
    standard = (z[:, None, :] - mean) / scale
    log_pdf = -.5 * standard.square() - scale.log() - .5 * np.log(2 * np.pi)
    return torch.logsumexp(log_mix + log_pdf.sum(-1), dim=1)


def nle_log_mass(model, counts, z, trials):
    # Each Gaussian coordinate is rounded to an integer and clamped to the
    # feasible count range. Edge bins therefore extend to +/-infinity.
    log_mix, raw_mean, raw_scale = mixture_parameters(model, z / 2)
    mean = (1 + raw_mean) * trials / 2
    scale = F.softplus(raw_scale) + 0.10
    k = counts[:, None, :]
    lo, hi = (k - .5 - mean) / scale, (k + .5 - mean) / scale
    # Evaluate interior bins with the small tail, avoiding subtraction of two
    # CDFs close to one. log(-expm1(a-b)) is stable also when a and b are close.
    reflect = lo + hi > 0
    a = torch.special.log_ndtr(torch.where(reflect, -hi, lo))
    b = torch.special.log_ndtr(torch.where(reflect, -lo, hi))
    interior = b + torch.log(-torch.expm1(a - b))
    log_mass = torch.where(k == 0, torch.special.log_ndtr(hi),
                           torch.where(k == trials, torch.special.log_ndtr(-lo), interior))
    return torch.logsumexp(log_mix + log_mass.sum(-1), dim=1)


def ratio_logit(model, z, scaled_counts):
    return model(torch.cat((z / 2, scaled_counts), dim=1)).squeeze(1)


def objectives(method, model, z, counts, trials):
    scaled = counts * 2 / trials - 1
    if method == "npe":
        return -npe_log_density(model, z, scaled).mean()
    if method == "nle":
        return -nle_log_mass(model, counts, z, trials).mean()
    joint = ratio_logit(model, z, scaled)
    product = ratio_logit(model, z, scaled.roll(1, dims=0))
    return (F.softplus(-joint).mean() + F.softplus(product).mean()) / 2


def fit(method, z, counts, trials):
    torch.manual_seed(NETWORK_SEED)
    model = (network(4, 1) if method == "nre" else network(2, COMPONENTS * 5)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=FINAL_LR)
    random = torch.Generator(device=DEVICE).manual_seed(BATCH_SEED)
    history = []
    best_loss = np.inf
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for indices in torch.randperm(N_TRAIN, device=DEVICE, generator=random).split(BATCH):
            loss = objectives(method, model, z[indices], counts[indices], trials)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            losses = [objectives(method, model, zv, cv, trials)
                      for zv, cv in zip(z[N_TRAIN:].split(BATCH), counts[N_TRAIN:].split(BATCH))]
            validation = torch.stack(losses).mean().item()
        if not np.isfinite(validation):
            raise ValueError(f"{method} validation loss became nonfinite at epoch {epoch}")
        history.append(validation)
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch
            best_state = {name: val.detach().cpu().clone() for name, val in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f"{method} epoch {epoch}: validation {validation:.5f}", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best_state, dict(selected_epoch=best_epoch, epochs_run=epoch, validation_loss=history)


@torch.no_grad()
def grid_density(method, model, axis, observed, trials):
    t1, t2 = torch.meshgrid(axis, axis, indexing="xy")
    theta = torch.stack((t1.ravel(), t2.ravel()), dim=1)
    values = []
    for t in theta.split(BATCH):
        z = torch.logit(t)
        counts = observed.expand(len(t), -1)
        scaled = counts * 2 / trials - 1
        if method == "npe":
            value = npe_log_density(model, z, scaled) - (torch.log(t) + torch.log1p(-t)).sum(dim=1)
        elif method == "nle":
            value = nle_log_mass(model, counts, z, trials)
        else:
            value = ratio_logit(model, z, scaled)
        values.append(value)
    # Uniform prior in the unit square. Normalize all plotted posteriors by
    # midpoint quadrature in the original theta coordinates.
    return (torch.softmax(torch.cat(values), dim=0) * GRID**2).reshape(GRID, GRID).cpu().numpy()


def main():
    torch.set_num_threads(1)
    obs = json.loads((HERE / "observation.json").read_text())
    observed = torch.tensor([obs["new_infections"], obs["recoveries"]], device=DEVICE)
    trials = torch.tensor(TRIALS, device=DEVICE)
    z, counts = simulate()
    axis = (torch.arange(GRID, device=DEVICE) + .5) / GRID
    grids = dict(axis=axis.cpu().numpy())
    weights = {}
    info = dict(observation=obs, trials=TRIALS, train_size=N_TRAIN, validation_size=N_VALID,
                data_seed=DATA_SEED, network_seed=NETWORK_SEED, batch_seed=BATCH_SEED,
                hidden_layers=[WIDTH, WIDTH], components=COMPONENTS, batch=BATCH,
                max_epochs=EPOCHS, patience=PATIENCE, optimizer="Adam", initial_lr=INITIAL_LR,
                final_lr=FINAL_LR, schedule="cosine", grid=GRID, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, numpy=np.__version__, methods={})
    for method in ("npe", "nle", "nre"):
        model, weights[method], info["methods"][method] = fit(method, z, counts, trials)
        grids[method] = grid_density(method, model, axis, observed, trials)
        print(f"{method} selected epoch {info['methods'][method]['selected_epoch']}", flush=True)
    np.savez_compressed(HERE / "eval.npz", **grids)
    (HERE / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
    torch.save(weights, HERE / "weights.pt")


if __name__ == "__main__":
    main()
