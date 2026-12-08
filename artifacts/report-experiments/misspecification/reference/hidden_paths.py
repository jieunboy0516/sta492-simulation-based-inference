"""Encode each cell history by an index. Keep histories compatible with the visits."""
import numpy as np
from sir.model import S, I, R, observation
from spir.model import P1


def possible_paths(x, visits, initial_path, tau):
    """For each cell list its possible S -> P_1 ... -> I -> R sequences."""
    steps, rows, cols = initial_path.shape
    time = np.arange(steps)
    seeds = np.argwhere(initial_path[0] != S)
    cells, options, initial_index = [], [], []
    for r, c in np.ndindex(rows, cols):
        distance = np.abs(seeds - [r, c]).sum(axis=1).min()
        if distance >= steps:  # spread moves at most one edge per step
            continue
        starts = [0] if distance == 0 else range(distance, steps + 1)
        lag = 0 if initial_path[0, r, c] == I else tau
        paths = []
        for start in starts:
            # Index 'steps' denotes an event after the final visit (possibly never).
            for end in range(min(start + lag + 1, steps), steps + 1):
                path = np.full(steps, S, dtype=initial_path.dtype)
                latent = (start <= time) & (time < start + lag)
                path[latent] = P1 + time[latent] - start
                path[start + lag:end] = I
                path[end:] = R
                if np.array_equal(observation(path[visits]), x[:, r, c]):
                    paths.append(path)
        if len(paths) > 1:
            cells.append((r, c))
            options.append(paths)
            initial_index.append(next(j for j, path in enumerate(paths)
                                      if np.array_equal(path, initial_path[:, r, c])))
    lengths = np.array([len(group) for group in options], dtype=int)
    paths = np.zeros((len(cells), max(lengths, default=0), steps), dtype=initial_path.dtype)
    for i, group in enumerate(options):
        paths[i, :len(group)] = group
    rows, cols = np.array(cells, dtype=int).reshape(-1, 2).T
    return rows, cols, paths, lengths, initial_index
