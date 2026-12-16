"""Does the closed-form posterior put the right mass on the true parameter?

Outbreaks come from a second simulator, written from Algorithm 1 without sir/model.py: every infectious cell
makes one Bernoulli(theta_1) attempt across each edge. If the posterior is right, then for theta drawn from
the prior, the q-HPD region contains the true theta in a fraction q of outbreaks, for every q.
Run: python calibration_check.py
"""
import numpy as np
import torch
from simulate import OBSERVATIONS, T, statistics
from train import exact_log_posterior

N, SEED, GRID = 4000, 77, 300
LEVELS = (.1, .25, .5, .75, .9, .95)
rng = np.random.default_rng(SEED)


def outbreak(theta1, theta2):
    state = np.full((24, 24), "S")
    state[11:13, 11:13] = "I"
    path = [state]
    for _ in range(T):
        new = state.copy()
        for r, c in zip(*np.where(state == "I")):
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                a, b = r + dr, c + dc
                if 0 <= a < 24 and 0 <= b < 24 and state[a, b] == "S" and rng.random() < theta1:
                    new[a, b] = "I"
            if rng.random() < theta2:
                new[r, c] = "R"
        state = new
        path.append(state)
    return np.select([np.array(path) == "S", np.array(path) == "I"], [0, 1], 2).astype(np.int16)


axis = (torch.arange(GRID, dtype=torch.float64) + .5) / GRID
t2, t1 = (a.ravel() for a in torch.meshgrid(axis, axis, indexing="ij"))


def mass_above_truth(z, theta):
    """Posterior mass of the smallest HPD region containing theta, and P(theta_j < truth_j | z)."""
    s = torch.tensor(statistics(z))
    logp = exact_log_posterior(t1, t2, s)
    at_truth = exact_log_posterior(*(torch.tensor(v, dtype=torch.float64) for v in theta), s)
    p = torch.softmax(logp, 0)
    return [float(p[logp > at_truth].sum()), float(p[t1 < theta[0]].sum()), float(p[t2 < theta[1]].sum())]


saved = np.load(OBSERVATIONS)
truth = saved["truth"]
for name, draw in (("theta from the prior", lambda: rng.uniform(size=2)), ("theta = theta_*", lambda: truth)):
    out = []
    for _ in range(N):
        theta = draw()
        out.append(mass_above_truth(outbreak(*theta), theta))
    out = np.array(out)
    print(name, f"({N} outbreaks)")
    print("  HPD coverage", {q: round(float((out[:, 0] <= q).mean()), 3) for q in LEVELS})
    print("  deciles of P(theta_1<truth)", np.histogram(out[:, 1], 10, (0, 1))[0])
    print("  deciles of P(theta_2<truth)", np.histogram(out[:, 2], 10, (0, 1))[0])
from sir.model import simulate
fig = mass_above_truth(simulate(truth, T, int(saved["seed"])), truth)
print("figure outbreak: smallest HPD region containing theta_*, P(theta_1<), P(theta_2<):", np.round(fig, 3))
print("share of theta_* outbreaks at least this far out:", (out[:, 0] >= fig[0]).mean())
