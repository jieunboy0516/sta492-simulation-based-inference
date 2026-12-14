"""Extract the first transition of the cellular SIR trajectory shown in the report."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "sir" / "trajectory.npz"
INFECTIOUS = 1

with np.load(SOURCE) as saved:
    infected_at_start, infected_at_visit = saved["z"][:2] == INFECTIOUS
    counts = dict(new_infections=int((~infected_at_start & infected_at_visit).sum()),
                  recoveries=int((infected_at_start & ~infected_at_visit).sum()))
(HERE / "observation.json").write_text(json.dumps(counts, indent=2) + "\n")
