# STA492 report experiments

Start with the part of the report you want to read or change. Each script keeps its editable settings at the top. The commands below use this directory as their starting point. An absolute script path works from any directory.

| Folder | What lives here | Run |
| --- | --- | --- |
| [sir/](sir/) | The basic [SIR simulator and transition kernel](sir/model.py), Figure 1 trajectory and its plot, and the SIR training pairs used by both estimators. | `python sir/example.py` |
| [spir/](spir/) | The [pre-symptomatic extension](spir/model.py), Figure 4 trajectory and its plot. Both trajectory examples use the same seed, generating parameters, and [TikZ renderer](sir/plot.py). | `python spir/example.py` |
| [npe/](npe/) | The spline [network](npe/model.py), fitting code, weights, and evaluation of its posterior on the two observed outbreaks. | `python npe/train.py` or `python npe/evaluate.py` |
| [fmpe/](fmpe/) | The flow-matching [network](fmpe/model.py), fitting code, weights, and evaluation on the same observations. | `python fmpe/train.py` or `python fmpe/evaluate.py` |
| [expected_coverage/](expected_coverage/) | Expected coverage of the Figure 5 NPE and FMPE posteriors against the exact SIR posterior on SPIR outbreaks with τ = 0, …, 4. Reuses the SPIR simulator, the Figure 5 Gibbs reference sampler and the fitted weights. | `python expected_coverage/observations.py`, then `reference.py`, `epc.py`, `plot.py` in that folder |
| [observation_schedules/](observation_schedules/) | Which visit schedules keep SPIR outbreaks inside SIR's support, and whether Figure 5 still shows the misspecification under them. Reuses the SPIR simulator and the Figure 5 Gibbs sampler. | `python observation_schedules/feasibility.py` or `python observation_schedules/figure5.py` |
| [misspecification/](misspecification/) | The paired observations, reference posterior, numerical region comparisons, and Figure 5. | `python misspecification/regions.py` or `python misspecification/plot.py` |

Both fit scripts read [the saved SIR training pairs](sir/training-bank.npz). Regenerate them with `python sir/training_pairs.py`. Each evaluation script reads its own method's weights and the [saved visit maps](misspecification/results/observations.npz), then writes `densities.npz` in its method folder.

## Follow the misspecification experiment

1. [observations.py](misspecification/observations.py) simulates the SIR and SPIR outbreaks at the same parameter pair and seed, then records visits at steps 9 and 10. The SPIR delay is two steps for this comparison and eight steps in the separate Figure 4 trajectory example.
2. [reference/likelihood.py](misspecification/reference/likelihood.py) implements $\log h_\theta(x,z)$. It checks the observed maps, then sums $\log K_\theta$ over cells and time steps. [reference/run.py](misspecification/reference/run.py) samples the uniform prior times that joint likelihood by Gibbs sampling. Each iteration redraws every uncertain cell's history from its visit-compatible histories with weights $h_\theta(x,z)$ (only the factors in `log_h_theta_cell` change), draws the number of successful transmissions at each infection, then draws $\theta_1$ and $\theta_2$ from their Beta conditionals. Before sampling it checks that the cell weights equal differences of the full `log_h_theta`. To estimate a reference grid from new draws, run `python misspecification/reference/run.py` followed by `python misspecification/reference/grid.py`. To reconstruct the published reference from the original saved draws, run `python misspecification/reference/published_grid.py`.
3. [regions.py](misspecification/regions.py) reads three named inputs, one each for the reference, NPE and FMPE. It writes the [numerical summary](misspecification/results/summary.csv), [member cells](misspecification/results/cells.csv), and [exact masks and grid edges](misspecification/results/regions.npz). To obtain just a 95% region, set `MASSES = (0.95,)` and run this script alone. To compare against a fresh Gibbs fit, change `REFERENCE` to its grid file.
4. [plot.py](misspecification/plot.py) uses those saved densities and regions to render [Figure 5](misspecification/results/posterior-comparison.pdf).

## Environment and archived results

Use Python 3.11 and `python -m pip install -r requirements.txt`. The [version constraints](constraints-macos-arm64-py311.txt) identify the published macOS environment. Rendering Figure 5 as a PDF or compiling the report requires TeX.

[Published report](misspecification/published/report.pdf) · [Published numerical results](misspecification/published/summary.json) · [Original replay code](misspecification/original_run/)

For an exact historical replay, `python run.py` invokes the original sampler and the bundled checkpoints. Add `--retrain` to repeat the original neural fits. A fresh Gibbs run produces a separate Monte Carlo estimate.
