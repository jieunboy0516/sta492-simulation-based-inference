"""Does an outbreak's visit maps x have positive likelihood under SIR, for visits {T} or {a, T}?

expected_coverage/reference.py's sir_initial_path is exact for consecutive visits (9, 10), but
not when a < T - 1. A cell that is not symptomatic at either visit may then have been
infectious in one of two windows, [s, a) before the first visit or [s, T) after it, and that
greedy history always takes the first. Pure SIR outbreaks observed at (5, 10) are then often
wrongly declared impossible.

Every other cell has a dominant choice: start as early as an infectious neighbour allows and
stay infectious as long as x allows. So x has positive SIR likelihood iff the hidden cells H
(never seen symptomatic) split into disjoint early relays E and late relays L with
  phase 1: from the seeds, every cell symptomatic at a is reached by step a, relaying through E;
  phase 2: from the cells symptomatic at a, every cell first symptomatic at T is reached by
           step T, relaying through L.
Both phases are monotone in their relay set, so if E = H fails phase 1 or L = H fails phase 2,
x is infeasible. Otherwise L is pruned to a minimal set, dropping first the cells closest to the
seeds (where phase 1 needs relays), and phase 1 is checked with E = H minus L. Success returns a
compatible history (a certificate). Failure after pruning is reported as undetermined.
A single visit {T} is the case a = T with no phase 2.
"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sir.model import S, I, R, neighbour_counts

FEASIBLE, INFEASIBLE, UNDETERMINED = "feasible", "infeasible", "undetermined"


def earliest_starts(start, lo, hi, end, t_from, T):
    """Steps t_from..T: an S cell starts at t in [lo, hi] once a neighbour is infectious at t-1."""
    start = start.copy()
    for t in range(t_from, T + 1):
        infectious = (start <= t - 1) & (t - 1 < end)
        free = (start > T) & (lo <= t) & (t <= hi)
        start[free & (neighbour_counts(infectious) > 0)] = t
    return start


def sir_support(x, visits, side, cluster):
    """Return (status, z); z is an SIR history z_0..z_T with m(z_t) = x at the visits if FEASIBLE."""
    T = int(visits[-1])
    never = T + 1
    if len(visits) == 1:
        x, a = np.stack([x[0], x[0]]), T
    else:
        a = int(visits[0])
    first, last = x[0], x[1]
    last_only, hidden = ~first & last, ~first & ~last
    s0 = (side - cluster) // 2
    seeds = np.zeros((side, side), dtype=bool)
    seeds[s0:s0 + cluster, s0:s0 + cluster] = True
    if np.any(seeds & last_only):
        return INFEASIBLE, None  # a seed is infectious from step 0, so it is symptomatic at a too
    relays = hidden & ~seeds

    # Start windows [lo, hi] and the end of the infectious period, all dominant choices.
    lo = np.where(last_only, a + 1, 0)
    hi = np.where(first, a, np.where(last_only, T, -1))
    end = np.where(first, np.where(last, never, T), np.where(last_only, never, 0))
    end[seeds & hidden] = a  # a seed not seen at a recovered before a

    def windows(early, late):
        return (np.where(early, 0, np.where(late, a + 1, lo)),
                np.where(early, a - 1, np.where(late, T - 1, hi)),
                np.where(early, a, np.where(late, T, end)))

    def phase1(early):
        start = earliest_starts(np.where(seeds, 0, never), *windows(early, False), 1, a)
        return np.all(start[first] <= a)

    def phase2(late):
        start = earliest_starts(np.where(first, 0, never), *windows(False, late), a + 1, T)
        return np.all(start[last_only] <= T)

    if not phase1(relays) or not phase2(relays):
        return INFEASIBLE, None
    late = relays.copy() if a < T - 1 else np.zeros_like(relays)  # no window between the visits
    if a < T - 1:
        centre = (side - 1) / 2
        for r, c in sorted(zip(*np.nonzero(relays)), key=lambda rc: abs(rc[0] - centre) + abs(rc[1] - centre)):
            late[r, c] = False
            if not phase2(late):
                late[r, c] = True
    early = relays & ~late
    if not phase1(early):
        return UNDETERMINED, None
    lo_, hi_, end_ = windows(early, late)
    start = earliest_starts(np.where(seeds, 0, never), lo_, hi_, end_, 1, T)
    time = np.arange(T + 1)[:, None, None]
    z = np.where(time < start, S, np.where(time < end_, I, R)).astype(np.int16)
    assert np.array_equal(z[a] == I, first) and np.array_equal(z[T] == I, last)
    return FEASIBLE, z
