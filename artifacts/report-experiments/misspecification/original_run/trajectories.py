"""Simulate the cellular outbreaks and draw the hidden grids in Figures 1 and 4."""
import csv
from pathlib import Path

import numpy as np


S, I, R, P = range(4)
STATE_CODES = {"S": S, "I": I, "R": R, "P": P}
STATE_NAMES = ("susceptible", "symptomatic", "recovered", "pre-symptomatic")


def simulate(theta, *, seed, side, cluster_side, horizon, delay, initially_symptomatic):
    """Return the full grid at integer times 0 through horizon.

    P and I can transmit across a shared edge. An infection acquired at time
    t first appears on the observed map at t + delay. Only cells in I at the
    previous time can recover. The initial square is centred on the grid.
    """
    p, q = theta
    if not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("Transmission and recovery inputs must be probabilities.")
    dimensions = (side, cluster_side, horizon, delay)
    if not all(isinstance(value, (int, np.integer)) for value in dimensions):
        raise ValueError("Grid sizes, the horizon and the delay must be integers.")
    if not 1 <= cluster_side <= side or horizon < 0 or delay < 0:
        raise ValueError("The initial cluster must fit in the grid. Times must be nonnegative.")
    if not isinstance(initially_symptomatic, (bool, np.bool_)):
        raise ValueError("initially_symptomatic must be true or false.")

    rng = seed if isinstance(seed, np.random.Generator) else np.random.Generator(np.random.PCG64(seed))
    history = np.zeros((horizon + 1, side, side), dtype=np.uint8)
    start = (side - cluster_side) // 2
    centre = slice(start, start + cluster_side)
    history[0, centre, centre] = I if initially_symptomatic or delay == 0 else P
    symptoms_at = np.full((side, side), -1, dtype=np.int64)
    symptoms_at[centre, centre] = 0 if initially_symptomatic else delay
    infection_probability = 1 - (1 - float(p)) ** np.arange(5)

    for t in range(1, horizon + 1):
        previous = history[t - 1]
        transmitting = (previous == P) | (previous == I)
        neighbours = np.zeros((side, side), dtype=np.uint8)
        neighbours[1:, :] += transmitting[:-1, :]
        neighbours[:-1, :] += transmitting[1:, :]
        neighbours[:, 1:] += transmitting[:, :-1]
        neighbours[:, :-1] += transmitting[:, 1:]

        # Each step consumes two whole grids of draws, even after extinction.
        # This pairs the random numbers cell by cell between the two outbreaks.
        infection_draw = rng.random((side, side))
        recovery_draw = rng.random((side, side))
        infected = (previous == S) & (infection_draw < infection_probability[neighbours])
        recovered = (previous == I) & (recovery_draw < q)
        symptoms_at[infected] = t + delay
        current = history[t]
        current[:] = previous
        current[infected] = I if delay == 0 else P
        current[(previous == P) & (symptoms_at == t)] = I
        current[recovered] = R
    return history


def _paired_runs(settings, experiment, horizon):
    for model, delay in (("sir", 0), ("spir", experiment["spir_delay"])):
        yield model, simulate(
            settings["theta"], seed=experiment["seed"], side=settings["grid_side"],
            cluster_side=settings["initial_cluster_side"], horizon=horizon, delay=delay,
            initially_symptomatic=experiment["initially_symptomatic"],
        )


def observations(settings):
    """Generate the two sets of visible maps used for posterior inference."""
    experiment = settings["posterior"]
    visits = np.asarray(experiment["visits"])
    if visits.ndim != 1 or visits.size == 0 or visits.dtype.kind not in "iu" or min(visits) < 0:
        raise ValueError("Posterior visits must be nonnegative integer times.")
    return {
        model: history[visits] == I
        for model, history in _paired_runs(settings, experiment, int(max(visits)))
    }


def _tikz_fill(grid, state, colour):
    """Combine horizontally adjacent cells of a colour into one rectangle."""
    rectangles = []
    for y, row in enumerate(grid):
        present = np.pad((row == state).astype(int), (1, 1))
        starts = np.flatnonzero(np.diff(present) == 1)
        ends = np.flatnonzero(np.diff(present) == -1)
        for left, right in zip(starts, ends):
            rectangles.append(f"({left},{y}) rectangle ({right},{y+1})")
    if not rectangles:
        return ""
    return rf"    \fill[{colour}] " + "\n      ".join(rectangles) + ";"


def _write_tikz(path, model, history, times):
    """Draw the same grid, colours, keys and spacing as the report figures."""
    side = history.shape[1]
    palette = [(S, "Susceptible", "Susceptible", "FCFCFA")]
    if model == "spir":
        palette.append((P, "Presymptomatic", "Pre-symptomatic", "DCAA40"))
    symptomatic = "Symptomatic" if model == "spir" else "Infectious"
    palette.extend([(I, symptomatic, symptomatic, "6055B7"), (R, "Recovered", "Recovered", "C1C6CA")])
    lines = [r"\begin{tikzpicture}[x=2.9bp,y=-2.9bp]"]
    for _, colour, _, hex_code in palette:
        lines.append(rf"  \definecolor{{{model}{colour}}}{{HTML}}{{{hex_code}}}")
    lines.append(rf"  \definecolor{{{model}Border}}{{HTML}}{{9EA3A6}}")
    fill_layers = palette[1:]
    if model == "sir":
        # The original SIR illustration paints infectious cells over recovered cells.
        fill_layers.reverse()
    mid = (side + (len(times) - 1) * (side + 3.4)) / 2
    for panel, t in enumerate(times):
        lines.extend([
            f"  % Hidden grid at step {t}.",
            rf"  \begin{{scope}}[shift={{({panel*(side+3.4):.1f},0)}}]",
            rf"    \node[above,inner sep=2pt] at ({side/2:g},-1) {{$t={t}$}};",
            rf"    \fill[{model}Susceptible] (0,0) rectangle ({side},{side});",
        ])
        for state, colour, _, _ in fill_layers:
            fill = _tikz_fill(history[t], state, model + colour)
            if fill:
                lines.append(fill)
        for line in range(1, side):
            lines.append(rf"    \draw[gray,opacity=.20,line width=.12pt] "
                         rf"({line},0)--({line},{side}) (0,{line})--({side},{line});")
        lines.extend([
            rf"    \draw[{model}Border,line width=.32pt] (0,0) rectangle ({side},{side});",
            r"  \end{scope}",
        ])
    if model == "sir":
        # The three key positions are relative to the centre of the panel strip.
        for (_, colour, word, _), offset in zip(palette, (-33.8, -7.8, 16.2)):
            x = mid + offset
            lines.extend([
                rf"  \filldraw[fill={model}{colour},draw={model}Border,line width=.3pt]"
                rf" ({x:g},{side+4}) rectangle ++(2.4,2.4);",
                rf"  \node[anchor=west,inner sep=0pt,font=\small] at ({x+3.7:g},{side+5.2:g}) {{{word}}};",
            ])
    else:
        lines.extend([
            r"  \newcommand{\spirKey}[2]{%",
            r"    \tikz[baseline=-.2ex]\filldraw[fill=#1,draw=spirBorder,line width=.3pt]",
            r"      (0,0) rectangle (7bp,7bp);\enspace #2%",
            r"  }",
            rf"  \node[inner sep=0pt,font=\small] at ({mid:g},{side+5.2:g}) {{%",
            r"    " + r"\quad ".join(rf"\spirKey{{{model}{colour}}}{{{word}}}" for _, colour, word, _ in palette) + "%",
            r"  };",
        ])
    lines.append(r"\end{tikzpicture}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evolution(settings, output_dir):
    """Write both panels, all full grids, all symptom maps and a count table."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = settings["evolution"]
    horizon = experiment["horizon"]
    times = np.asarray(experiment["snapshot_times"])
    if (times.ndim != 1 or times.size == 0 or times.dtype.kind not in "iu"
            or min(times) < 0 or max(times) > horizon):
        raise ValueError("Snapshot times must be integers between zero and the evolution horizon.")

    arrays = {"time": np.arange(horizon + 1), "snapshot_times": times, "state_names": STATE_NAMES}
    snapshots = {}
    with (output_dir / "evolution-counts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "time", "S", "P", "I", "R"])
        writer.writeheader()
        for model, history in _paired_runs(settings, experiment, horizon):
            observed = history == I
            counts = np.stack([(history == state).sum(axis=(1, 2)) for state in range(4)], axis=1)
            arrays[f"{model}_states"] = history
            arrays[f"{model}_observed"] = observed
            arrays[f"{model}_counts"] = counts
            rows = [{"time": t, **{name: int(row[code]) for name, code in STATE_CODES.items()}}
                    for t, row in enumerate(counts)]
            writer.writerows({"model": model, **row} for row in rows)
            snapshots[model] = [rows[t] for t in times]
            _write_tikz(output_dir / f"cellular-{model}-evolution.tikz", model, history, times)
    np.savez_compressed(output_dir / "evolution.npz", **arrays)
    return {"state_codes": STATE_CODES, "snapshot_counts": snapshots}
