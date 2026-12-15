# Cellular SPIR simulator (report Figure 12)

- [model.py](model.py): the SIR simulator with $\tau$ pre-symptomatic steps, used as the data-generating process in Figures 13, 14 and 16.
- [example.py](example.py): report Figure 12. Simulates one outbreak with $\tau=8$ from the same seed and parameters as Figure 1 and writes `report/figures/cellular-spir-evolution.tikz` and `trajectory.npz`. Run `python spir/example.py` from `report-experiments/`.
