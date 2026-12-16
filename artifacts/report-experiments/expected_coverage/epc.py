"""Expected coverage of the Figure 13 NPE and FMPE posteriors against the SPIR reference, for each tau.

EPC(q; gamma) = E_{X ~ SPIR(theta*)} [ Pi(theta in C_gamma^q(X) | X) ]  (report, Definition "Expected coverage").

For one dataset x, C_gamma^q(x) = {theta : q(theta | x) >= c_gamma}, where c_gamma is the
empirical (1 - gamma)-quantile of q(theta^k | x) over draws theta^k ~ q(. | x) (report, Section 2).
Pi(theta in C_gamma^q(x) | x) is the share of reference draws inside that region.

Run: python expected_coverage/epc.py
Uses: the NPE and FMPE weights in WEIGHTS (the report's are in observation_schedules/visits5_10/,
      networks in npe/model.py, fmpe/model.py),
      expected_coverage/results/observations.npz and reference.npz.
Writes: expected_coverage/results/epc-npe.npz and epc-fmpe.npz (counts inside each region and their denominators;
        -1 marks an outbreak with no SIR history, which is left out of the average)
"""
from pathlib import Path
import sys
import numpy as np
import torch
from sbi.inference.posteriors import DirectPosterior, VectorFieldPosterior
from sbi.utils import BoxUniform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npe.model import npe
from fmpe.model import fmpe

OBSERVATIONS = HERE / "results/observations.npz"
REFERENCE = HERE / "results/reference.npz"
WEIGHTS = str(HERE.parent / "{method}/weights")    # folder holding {method}.pt
SEED = 41
Q_DRAWS = 2000                                     # draws from q used to set each threshold c_gamma
GAMMAS = np.round(np.arange(0.05, 1.0, 0.05), 2)   # nominal levels
ODE_ATOL, ODE_RTOL = 1e-5, 1e-4                    # as in fmpe/evaluate.py
REFERENCE_THIN = 16                                # keep every 16th reference draw: 4 chains x 500 = 2000 per dataset
BATCH = 500
OUTPUT = HERE / "results/epc-{method}.npz"


def load(method, shape):
    """Rebuild a Figure 13 network from its weights, as npe/evaluate.py and fmpe/evaluate.py do."""
    build = npe() if method == "npe" else fmpe(shape)
    net = build(torch.tensor([[0.2, 0.3], [0.7, 0.8]]), torch.zeros(2, int(np.prod(shape))))
    net.load_state_dict(torch.load(Path(WEIGHTS.format(method=method)) / f"{method}.pt", weights_only=True, map_location="cpu"))
    net.eval()
    prior = BoxUniform(torch.zeros(2), torch.ones(2))
    if method == "npe":
        return DirectPosterior(net, prior), {"norm_posterior": False}
    return VectorFieldPosterior(net, prior, neural_ode_kwargs={"exact": True, "atol": ODE_ATOL, "rtol": ODE_RTOL}), {}


def log_q(posterior, kwargs, theta, x):
    with torch.no_grad():
        return torch.cat([posterior.log_prob(b, x=x, **kwargs) for b in theta.split(BATCH)]).double().numpy()


def inside_counts(posterior, kwargs, x, reference):
    """Number of reference draws inside C_gamma^q(x) for each gamma."""
    x = torch.tensor(x.reshape(1, -1), dtype=torch.float32)
    samples = posterior.sample((Q_DRAWS,), x=x, show_progress_bars=False)
    thresholds = np.quantile(log_q(posterior, kwargs, samples, x), 1 - GAMMAS)
    at_reference = log_q(posterior, kwargs, torch.tensor(reference, dtype=torch.float32), x)
    return (at_reference[:, None] >= thresholds[None, :]).sum(axis=0)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    with np.load(OBSERVATIONS) as data:
        taus, x = list(data["taus"]), data["observed"]
    with np.load(REFERENCE) as ref:
        reference = ref["theta"][:, :, :, ::REFERENCE_THIN].reshape(len(taus), x.shape[1], -1, 2)
        feasible = ref["feasible"]   # outbreaks with no SIR history have no reference posterior and are left out
    for method in ("npe", "fmpe"):
        posterior, kwargs = load(method, x.shape[2:])
        counts = []
        for i, tau in enumerate(taus):
            counts.append([inside_counts(posterior, kwargs, x[i, d], reference[i, d]) if feasible[i, d]
                           else np.full(len(GAMMAS), -1) for d in range(x.shape[1])])
            coverage = np.mean(np.array(counts[-1])[feasible[i]], axis=0) / reference.shape[2]
            print(method, f"tau={tau}", dict(zip(GAMMAS[3::4], coverage[3::4].round(3))), flush=True)
        output = Path(str(OUTPUT).format(method=method))
        np.savez_compressed(output, inside=np.array(counts), reference_draws=reference.shape[2], feasible=feasible,
                            taus=taus, gammas=GAMMAS, q_draws=Q_DRAWS, seed=SEED, reference_thin=REFERENCE_THIN,
                            atol=ODE_ATOL, rtol=ODE_RTOL)
        print(output, flush=True)
