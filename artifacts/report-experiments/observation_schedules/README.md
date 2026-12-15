# Report Figure 13: SIR and SPIR posteriors

Run from `report-experiments/`:

```bash
python observation_schedules/visits5_10/run.py      # all six steps (simulates, samples, trains)
python observation_schedules/visits5_10/run.py 6    # only recompute HPD regions and redraw
```

| File | Role |
| --- | --- |
| [pipeline.py](pipeline.py) | The six steps: SIR training pairs, the SIR/SPIR(τ = 2) outbreak pair, exact Gibbs reference posteriors, NPE and FMPE fits, their densities, then HPD regions and the plot. Each step runs an existing script (named in the file) with only its visit times and paths replaced. |
| [visits5_10/run.py](visits5_10/run.py) | Runs the pipeline with visits at steps 5 and 10 and keeps every input and output in `visits5_10/`. |
| [sir_support.py](sir_support.py) | Decides whether visit maps have positive SIR likelihood and returns a compatible SIR history, including when visits are not consecutive. Used by `expected_coverage/reference.py` (Figure 14). |

Saved outputs in `visits5_10/`:
- `training-bank.npz`, `observations.npz` and `sir-draws.npz`/`spir-draws.npz` (4 chains × 8,000 Gibbs draws)
- `weights-npe/`, `weights-fmpe/`, the density grids and `regions.npz`
- `summary.csv`, which has the area and $\theta_*$-inclusion of each HPD region quoted in the text
- `figure5-visits5-10.pdf`, the figure; the report's copy is `report/figures/cellular-posterior-comparison-visits5-10.pdf`

The visits {5, 10} were chosen because most SPIR outbreaks then keep positive likelihood under SIR
(71 of the 75 in Figure 14, against about half with visits {9, 10}), so the exact SIR posterior
that Figure 14 compares against exists for them.
