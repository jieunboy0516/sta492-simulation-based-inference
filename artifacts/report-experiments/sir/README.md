# Cellular SIR simulator (report Figures 1–3)

- [model.py](model.py): the simulator of Algorithm 1 and its one-step transition probabilities $K_\theta$.
- [example.py](example.py): report Figure 1. Simulates one outbreak and writes `report/figures/cellular-sir-evolution.tikz` and `trajectory.npz`. Run `python sir/example.py` from `report-experiments/`.
- [plot.py](plot.py): the TikZ renderer shared with `spir/example.py`.
- [training_pairs.py](training_pairs.py): SIR training pairs for the Figure 13 estimators (step 1 of `observation_schedules/pipeline.py`).
- [diagrams/](diagrams/): hand-written TikZ for Figures 2 and 3, input directly by the report.
