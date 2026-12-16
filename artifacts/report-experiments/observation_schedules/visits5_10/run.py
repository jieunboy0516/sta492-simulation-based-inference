"""Report Figure 13: SIR and SPIR(tau=2) posteriors with visits at steps 5 and 10.

Runs the six steps in observation_schedules/pipeline.py (training pairs, outbreak pair, exact
Gibbs reference, NPE and FMPE fits, their densities, HPD regions and the plot), writing every
input and output into this folder.

Run: python observation_schedules/visits5_10/run.py      all six steps (trains both networks)
     python observation_schedules/visits5_10/run.py 6    only recompute regions and redraw
Writes: summary.csv (areas, coverage of theta*), figure5-visits5-10.pdf (copied to
report/figures/cellular-posterior-comparison-visits5-10.pdf).
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from observation_schedules.pipeline import steps, main

VISITS = [5, 10]

if __name__ == "__main__":
    main(steps(HERE, VISITS, "visits5-10"))
