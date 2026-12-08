# DEPRECATED: old latent-history Gibbs sampler with a reversible bridge, superseded by artifacts/report-experiments/misspecification/reference/run.py (explicit Gibbs). Still called by original_run/run.py for the historical replay.
"""Sample the generating-model posterior for each pair of observed symptom maps.

One cell's hidden history is an interval [infection, recovery). Its neighbours
can be infected throughout this interval, but visits detect the cell and it
can recover only after its pre-symptomatic period. Time horizon + 1 denotes
either a cell never infected or an infection persisting past the last visit.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.special import betainc


DRAW_COLUMNS = ("theta1", "theta2", "new_infections", "transmission_alpha",
                "transmission_beta", "recovery_alpha", "recovery_beta")


def compatible_intervals(observations, visits, cluster, delay, initially_symptomatic):
    """Enumerate each cell's intervals consistent with its visits and distance from the seeds."""
    horizon = int(visits[-1])
    never = horizon + 1
    side = observations.shape[1]
    seed_start = (side - cluster) // 2
    seed_end = seed_start + cluster - 1
    locations = []
    options = []
    symptom_delays = []
    for row, col in np.ndindex(side, side):
        distance = (max(seed_start - row, row - seed_end, 0)
                    + max(seed_start - col, col - seed_end, 0))
        seen = observations[:, row, col]
        if distance > horizon:
            if seen.any():
                raise ValueError(f"Cell {(row, col)} cannot be reached by step {horizon}")
            continue
        wait = 0 if distance == 0 and initially_symptomatic else delay
        starts = [0] if distance == 0 else range(distance, never + 1)
        cell_options = []
        for start in starts:
            first_end = min(never, start + wait + 1)
            for end in range(first_end, never + 1):
                if np.array_equal((start + wait <= visits) & (visits < end), seen):
                    cell_options.append((start, end))
        if not cell_options:
            raise ValueError(f"No admissible infection interval at {(row, col)}")
        locations.append((row, col))
        options.append(cell_options)
        symptom_delays.append(wait)

    cell_index = {cell: i for i, cell in enumerate(locations)}
    lengths = np.array([len(vals) for vals in options], dtype=np.int64)
    intervals = np.zeros((len(locations), max(lengths), 2), dtype=np.int64)
    neighbours = np.full((len(locations), 4), -1, dtype=np.int64)
    for i, (row, col) in enumerate(locations):
        intervals[i, :lengths[i]] = options[i]
        adjacent = ((row-1, col), (row+1, col), (row, col-1), (row, col+1))
        neighbours[i] = [cell_index.get(other, -1) for other in adjacent]
    return neighbours, intervals, lengths, np.array(symptom_delays, dtype=np.int64)


@njit(cache=True)
def _sweep(neighbours, intervals, lengths, state, infectious_count, p, q, epsilon, waits):
    """Draw each cell's interval given all the others, in random order."""
    horizon = infectious_count.shape[1]
    never = horizon + 1
    log_escape = np.log1p(-p)
    log_infection = np.empty(5)
    for k in range(5):
        hazard = -np.expm1(k * log_escape)
        log_infection[k] = np.log(hazard) if k else (np.log(epsilon) if epsilon else -np.inf)
    cumulative_count = np.zeros(horizon + 1)
    log_weights = np.empty(intervals.shape[1])
    for i in np.random.permutation(len(state)):
        if lengths[i] == 1:
            continue
        old_start, old_end = state[i]
        for j in neighbours[i]:
            if j >= 0:
                infectious_count[j, old_start:old_end] -= 1
        for t in range(horizon):
            cumulative_count[t + 1] = cumulative_count[t] + infectious_count[i, t]
        for h in range(lengths[i]):
            start, end = intervals[i, h]
            # Acquisition at start uses neighbours at start-1. For a cell
            # never infected, all steps up to and including horizon had to fail.
            exposure_step = start - 1
            score = 0.
            if start != 0:
                score = log_escape * cumulative_count[exposure_step]
                if start != never:
                    score += log_infection[infectious_count[i, exposure_step]]
            if start != never:
                score += max(0, end - start - waits[i] - 1) * np.log1p(-q)
                if end <= horizon:
                    score += np.log(q)
            # Changing this interval also changes infection hazards on its four edges.
            for j in neighbours[i]:
                if j < 0 or state[j, 0] == 0:
                    continue
                other_exposure = state[j, 0] - 1
                score += log_escape * max(0, min(end, other_exposure) - start)
                if state[j, 0] != never:
                    k = infectious_count[j, other_exposure] + int(start <= other_exposure < end)
                    score += log_infection[k]
            log_weights[h] = score
        peak = np.max(log_weights[:lengths[i]])
        if not np.isfinite(peak):
            raise ValueError("No admissible full conditional")
        weights = np.exp(log_weights[:lengths[i]] - peak)
        selected = min(np.searchsorted(np.cumsum(weights), np.random.random() * weights.sum()),
                       lengths[i] - 1)
        start, end = intervals[i, selected]
        state[i, 0], state[i, 1] = start, end
        for j in neighbours[i]:
            if j >= 0:
                infectious_count[j, start:end] += 1


@njit(cache=True)
def _feasible(state, infectious_count):
    horizon = infectious_count.shape[1]
    for i in range(len(state)):
        start = state[i, 0]
        if 0 < start <= horizon and infectious_count[i, start - 1] == 0:
            return False
    return True


@njit(cache=True, nogil=True)
def _run_chain(seed, neighbours, intervals, lengths, waits, p, q, steps, horizon):
    """Latent-history Gibbs sampler with a reversible bridge between feasible histories."""
    np.random.seed(seed)
    state = intervals[:, 0].copy()
    infectious_count = np.zeros((len(state), horizon), dtype=np.int64)
    for i in range(len(state)):
        state[i] = intervals[i, np.random.randint(lengths[i])]
        start, end = state[i]
        for j in neighbours[i]:
            if j >= 0:
                infectious_count[j, start:end] += 1
    for _ in range(3000):
        if _feasible(state, infectious_count):
            break
        _sweep(neighbours, intervals, lengths, state, infectious_count, p, q, 1e-5, waits)
    if not _feasible(state, infectious_count):
        raise ValueError("Failed to initialize a feasible history")

    draws = np.empty((steps, 7))
    for step in range(steps):
        if step % 3 == 0:
            # With epsilon > 0, unsupported infections can appear temporarily.
            # Random-order Gibbs and its fixed powers are reversible. On supported
            # histories the softened and exact weights agree, so only feasibility
            # is needed for the Metropolis acceptance decision.
            proposal = state.copy()
            proposed_counts = infectious_count.copy()
            epsilon = np.exp(np.random.uniform(np.log(.001), np.log(.08)))
            for _ in range(5):
                _sweep(neighbours, intervals, lengths, proposal, proposed_counts, p, q, epsilon, waits)
            if _feasible(proposal, proposed_counts):
                state, infectious_count = proposal, proposed_counts
        _sweep(neighbours, intervals, lengths, state, infectious_count, p, q, 0., waits)

        contacts = successes = recoveries = survivals = acquisitions = 0
        for i in range(len(state)):
            start, end = state[i]
            if start != 0:
                exposure_step = start - 1
                contacts += infectious_count[i, :exposure_step].sum()
                if start <= horizon:
                    acquisitions += 1
                    k = infectious_count[i, exposure_step]
                    if k == 0:
                        raise ValueError("Acquisition has no source")
                    contacts += k
                    # Draw Binomial(k, p) conditional on at least one transmission.
                    probability = k * p * (1 - p)**(k-1)
                    u = np.random.random() * (-np.expm1(k * np.log1p(-p)))
                    n = 1
                    while u > probability and n < k:
                        u -= probability
                        probability *= ((k - n) / (n + 1)) * p / (1 - p)
                        n += 1
                    successes += n
            if start <= horizon:
                survivals += max(0, end - start - waits[i] - 1)
                recoveries += int(end <= horizon)
        # Independent uniform priors and conditional Binomial counts give Beta updates.
        p = np.random.beta(1 + successes, 1 + contacts - successes)
        q = np.random.beta(1 + recoveries, 1 + survivals)
        draws[step, :3] = p, q, float(acquisitions)
        draws[step, 3:] = 1 + successes, 1 + contacts - successes, 1 + recoveries, 1 + survivals
    return draws


def density_grid(draws, grid_size):
    """Average conditional Beta × Beta bin masses, then divide by bin area."""
    edges = np.linspace(0, 1, grid_size + 1)
    samples = draws.reshape(-1, 7)

    def bin_mass(shapes):
        pairs, inverse = np.unique(shapes, axis=0, return_inverse=True)
        cdf = betainc(pairs[:, 0, None], pairs[:, 1, None], edges)
        return np.diff(cdf, axis=1)[inverse]

    transmission = bin_mass(samples[:, 3:5])
    recovery = bin_mass(samples[:, 5:7])
    return (recovery.T @ transmission) * (grid_size**2 / len(samples))


def evaluate(settings, observations, output_dir):
    """Recompute reference densities; save the actual seeds, retained chains and diagnostics."""
    import arviz as az

    ref = settings["reference"]
    posterior = settings["posterior"]
    visits = np.asarray(posterior["visits"])
    if (visits.ndim != 1 or len(visits) == 0 or visits.dtype.kind not in "iu"
            or visits[0] < 1 or np.any(visits[1:] <= visits[:-1])):
        raise ValueError("Reference MCMC needs positive, strictly increasing integer visit steps")
    if not isinstance(posterior["spir_delay"], int) or posterior["spir_delay"] < 0:
        raise ValueError("The SPIR pre-symptomatic delay must be a nonnegative integer")
    side, cluster = settings["grid_side"], settings["initial_cluster_side"]
    if not 1 <= cluster <= side:
        raise ValueError("Invalid initial square cluster side")
    starts = np.asarray(ref["starts"], dtype=float)
    if (starts.ndim != 2 or starts.shape[1] != 2 or len(starts) < 2
            or not np.all((starts > 0) & (starts < 1))):
        raise ValueError("Use two or more initial chain parameter pairs inside (0,1)^2")
    warmup, sweeps = ref["warmup"], ref["sweeps"]
    if warmup < 0 or sweeps - warmup < 4 or ref["workers"] < 1:
        raise ValueError("Need a positive worker count and at least four retained sweeps per chain")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grids = {}
    for model, delay in (("sir", 0), ("spir", posterior["spir_delay"])):
        obs = np.asarray(observations[model])
        if obs.shape != (len(visits), side, side) or not np.isin(obs, [0, 1]).all():
            raise ValueError(f"Invalid {model} binary observation maps")
        support = compatible_intervals(obs, visits, cluster, delay, posterior["initially_symptomatic"])

        def run_one(i):
            for attempt in range(ref["attempts"][model]):
                seed = ref["base_seed"][model] + i + len(starts) * attempt
                try:
                    chain = _run_chain(seed, *support, *starts[i], sweeps, int(visits[-1]))
                    return seed, chain[warmup:].copy()
                except ValueError as err:
                    if str(err) != "Failed to initialize a feasible history":
                        raise
            raise RuntimeError(f"{model} chain {i} failed to initialize")

        print(f"{model.upper()} reference: {len(starts)} chains × {sweeps} sweeps", flush=True)
        with ThreadPoolExecutor(max_workers=min(len(starts), ref["workers"])) as pool:
            runs = list(pool.map(run_one, range(len(starts))))
        seeds, chains = zip(*runs)
        draws = np.stack(chains)
        diagnostics = {}
        for j, name in enumerate(DRAW_COLUMNS[:3]):
            variable = draws[:, :, j]
            values = dict(rhat=az.rhat(variable), bulk_ess=az.ess(variable),
                          tail_ess=az.ess(variable, method="tail"))
            # Some observations fix the number of acquisitions. Here R-hat for
            # that count is undefined; record it as JSON null.
            diagnostics[name] = {key: float(value) if np.isfinite(value) else None
                                 for key, value in values.items()}
        np.savez_compressed(output_dir / f"{model}-reference-draws.npz", draws=draws,
                            columns=DRAW_COLUMNS, seeds=seeds, warmup=warmup, sweeps=sweeps)
        (output_dir / f"{model}-reference-diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        grids[f"{model}_reference"] = density_grid(draws, posterior["grid_size"])
        print(f"{model.upper()} retained {len(starts) * (sweeps - warmup)} draws; "
              f"split R-hat = {diagnostics['theta1']['rhat']:.5f} (transmission), "
              f"{diagnostics['theta2']['rhat']:.5f} (recovery)", flush=True)
    return grids
