"""Figure 5 with visits at 5 and 10 instead of 9 and 10.

Same pipeline as visits10/run.py (the original Figure 5 scripts, run unchanged with new visit
times and paths), writing into this folder. NPE and FMPE are refit on SIR pairs observed at {5, 10}.

Run: python observation_schedules/visits5_10/run.py   (add a step number to start from it)
Writes everything into observation_schedules/visits5_10/; the figure is figure5-visits5-10.pdf/.png.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from observation_schedules.visits10.run import steps, main

VISITS = [5, 10]

if __name__ == "__main__":
    main(steps(HERE, VISITS, "visits5-10"))
