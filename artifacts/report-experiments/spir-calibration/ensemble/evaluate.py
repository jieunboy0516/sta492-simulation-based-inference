"""Compare single NPEs and their normalized density mixture on report EPC cases."""
import numpy as np
from scipy.special import logsumexp
import torch
from train import DATA, HERE, SEEDS, weights
from expected_coverage import epc

SEED, N, PROPOSALS = 41, 2000, 3000
LEVELS = epc.GAMMAS
K = len(SEEDS)


def load(seed, shape):
    epc.WEIGHTS = str(weights(seed))
    return epc.load("npe", shape)[0]


@torch.no_grad()
def score(models, obs, ref):
    x = torch.tensor(obs.reshape(1, -1), dtype=torch.float32)
    samples, accepted = [], []
    for model in models:
        proposal = model.posterior_estimator.sample((PROPOSALS,), condition=x)[:, 0]
        valid = proposal[((proposal >= 0) & (proposal <= 1)).all(dim=1)]
        accepted.append(len(valid))
        if len(valid) < N:
            extra = model.sample((N - len(valid),), x=x, show_progress_bars=False)
            valid = torch.cat([valid, extra])
        samples.append(valid[:N])

    # Exactly the same threshold sample size for each method.
    mix = torch.cat([s[:N // K] for s in samples])
    assert len(mix) == N
    ref = torch.as_tensor(ref, dtype=torch.float32)
    scores = []
    for model, s, count in zip(models, samples, accepted):
        z = torch.cat([s, mix, ref])
        logp = epc.log_q(model, {"norm_posterior": False}, z, x)
        scores.append(logp - np.log(count / PROPOSALS))
    own, shared, at_ref = np.split(np.stack(scores), [N, 2*N], axis=1)
    assert at_ref.shape == (K, N)
    logq = np.vstack([own, logsumexp(shared, axis=0) - np.log(K)])
    logr = np.vstack([at_ref, logsumexp(at_ref, axis=0) - np.log(K)])
    cuts = np.quantile(logq, 1 - LEVELS, axis=1).T
    counts = (logr[:, :, None] >= cuts[:, None, :]).sum(axis=1)
    return counts, cuts, logr, accepted


def evaluate_tau(i):
    torch.set_num_threads(1)
    with np.load(DATA / "observations.npz") as dataset, np.load(DATA / "reference.npz") as posterior:
        x = dataset["observed"][i]
        feasible = posterior["feasible"][i]
        draws = posterior["theta"][i, :, :, ::epc.REFERENCE_THIN].reshape(len(x), -1, 2)
    models = [load(seed, x.shape[1:]) for seed in SEEDS]
    result = []
    for j in np.flatnonzero(feasible):
        torch.manual_seed(SEED + i*len(x) + int(j))
        result.append(score(models, x[j], draws[j]))
    print(f"Finished delay {i}", flush=True)
    return list(zip(*result))


if __name__ == "__main__":
    with np.load(DATA / "observations.npz") as obs, np.load(DATA / "reference.npz") as ref:
        taus, feasible = obs["taus"], ref["feasible"]
    rows = list(map(evaluate_tau, range(len(taus))))
    inside, thresholds, log_ref, accepted = [np.concatenate(col) for col in zip(*rows)]
    assert np.isfinite(log_ref).all() and (np.diff(inside, axis=-1) >= 0).all()
    np.savez_compressed(HERE / "coverage.npz", inside=inside, thresholds=thresholds,
                        log_ref=log_ref, accepted=accepted, proposals=PROPOSALS,
                        feasible=feasible, taus=taus, gammas=LEVELS, seeds=SEEDS, seed=SEED,
                        q_draws=N, reference_draws=log_ref.shape[-1], reference_thin=epc.REFERENCE_THIN)
