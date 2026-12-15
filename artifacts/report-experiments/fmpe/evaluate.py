"""Evaluate the fitted FMPE on both Figure 13 outbreaks."""
import json
from os.path import relpath
from pathlib import Path
import sys

import numpy as np
import torch
from sbi.inference.posteriors import VectorFieldPosterior
from sbi.utils import BoxUniform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fmpe.model import fmpe

OBSERVATIONS = HERE.parent / "misspecification/results/observations.npz"
WEIGHTS = HERE / "weights"
GRID_SIZE, BATCH = 176, 256
ODE_ATOL, ODE_RTOL = 1e-5, 1e-4
OUTPUT = HERE / "densities.npz"

if __name__ == "__main__":
    torch.set_num_threads(1)
    axis = (torch.arange(GRID_SIZE) + 0.5) / GRID_SIZE
    points = torch.cartesian_prod(axis, axis)
    with np.load(OBSERVATIONS) as data:
        arrays = {k: data[k] for k in ("visits", "truth", "sir_observed", "spir_observed", "sir_tau", "spir_tau")}
    training = json.loads((WEIGHTS / "training.json").read_text())
    if list(arrays["visits"]) != training["visits"]:
        raise ValueError("Fit and observations must use the same visit times.")

    shape = arrays["sir_observed"].shape
    # sbi infers the input dimensions from two examples before loading the fitted weights.
    build_network = fmpe(shape)
    net = build_network(torch.tensor([[0.2, 0.3], [0.7, 0.8]]), torch.zeros(2, np.prod(shape)))
    net.load_state_dict(torch.load(WEIGHTS / "fmpe.pt", weights_only=True, map_location="cpu"))
    net.eval()
    prior = BoxUniform(torch.zeros(2), torch.ones(2))
    posterior = VectorFieldPosterior(net, prior, neural_ode_kwargs={
        "exact": True, "atol": ODE_ATOL, "rtol": ODE_RTOL})
    for model in ("sir", "spir"):
        x = torch.tensor(arrays[model + "_observed"].reshape(1, -1), dtype=torch.float32)
        log_q = torch.cat([posterior.log_prob(batch, x=x) for batch in points.split(BATCH)])
        log_q = log_q.reshape(GRID_SIZE, GRID_SIZE).T.double()
        arrays[model + "_fmpe"] = ((log_q - log_q.logsumexp((0, 1))).exp() * GRID_SIZE**2).numpy()
    np.savez_compressed(OUTPUT, transmission=axis.double().numpy(), recovery=axis.double().numpy(),
                        weights=relpath(WEIGHTS, HERE), batch=BATCH, atol=ODE_ATOL, rtol=ODE_RTOL, **arrays)
    print(OUTPUT)
