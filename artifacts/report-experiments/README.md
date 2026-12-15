# STA492 report experiments

Start with the part of the report you want to read or change. Each script keeps its editable settings at the top. The commands below use this directory as their starting point. An absolute script path works from any directory.

| Folder | What lives here | Run |
| --- | --- | --- |
| [spir-calibration/joint-sir/](spir-calibration/joint-sir/) | SIR contraction with a separate joint NPE for each sample size. | `python spir-calibration/joint-sir/plot.py` |
| [mixture-contraction/](mixture-contraction/) | Gaussian NPE under mixture misspecification and the KL projection. | `python mixture-contraction/plot.py` |
| [spir-calibration/ensemble20/](spir-calibration/ensemble20/) | SPIR coverage using 20 fits, the [first five fits](spir-calibration/ensemble/) and [ABC](spir-calibration/abc/). | `python spir-calibration/ensemble20/plot.py` |
| [sir/](sir/) | The basic [SIR simulator and transition kernel](sir/model.py), Figure 1 trajectory and its plot, and the SIR training pairs used by both estimators. | `python sir/example.py` |
| [sir_neural_comparison/](sir_neural_comparison/) | NPE, NLE and NRE on the same first SIR update, with an exact beta reference. | `python sir_neural_comparison/observation.py`, `python sir_neural_comparison/train.py` (CUDA), then `python sir_neural_comparison/plot.py` |
| [sir_ten_step_comparison/](sir_ten_step_comparison/) | NPE, NLE and NRE on the full ten-step SIR outbreak of Figure 5(a), visited at every step so the exact posterior is closed form. | `python sir_ten_step_comparison/simulate.py`, then `train.py` and `plot.py` in that folder (CPU) |
| [spir/](spir/) | The [pre-symptomatic extension](spir/model.py), Figure 4 trajectory and its plot. Both trajectory examples use the same seed, generating parameters, and [TikZ renderer](sir/plot.py). | `python spir/example.py` |
| [npe/](npe/) | The spline [network](npe/model.py), fitting code, weights, and evaluation of its posterior on the two observed outbreaks. | `python npe/train.py` or `python npe/evaluate.py` |
| [npe/posterior_figure.py](npe/posterior_figure.py) | Archived comparison of NPE with the exact SIR posterior. Reads the saved `observation_schedules/visits5_10/regions.npz`. | `python npe/posterior_figure.py` |
| [sum_of_cosines/](sum_of_cosines/) | Exact posterior, spline NPE, and fresh `sbi` FMPE and NPSE fits on Chen et al.’s simulator. | [Training and figure commands](sum_of_cosines/README.md) |
| [fmpe/](fmpe/) | The flow-matching [network](fmpe/model.py), fitting code, weights, and evaluation on the same observations. | `python fmpe/train.py` or `python fmpe/evaluate.py` |
| [fmpe/flow_snapshots.py](fmpe/flow_snapshots.py) | Four times in the SIR presentation’s [saved flow animation](../../presentation/sir-talk/flow-data.html), with the density, sample paths and velocity field for eight observed maps. | `python fmpe/flow_snapshots.py` |
| [expected_coverage/](expected_coverage/) | Expected coverage of the Figure 5 NPE and FMPE posteriors against the exact SIR posterior on SPIR outbreaks with τ = 0, …, 4. Reuses the SPIR simulator, the Figure 5 Gibbs reference sampler and the fitted weights. | `python expected_coverage/observations.py`, then `reference.py`, `epc.py`, `plot.py` in that folder |
| [observation_schedules/](observation_schedules/) | Which visit schedules keep SPIR outbreaks inside SIR's support, and whether Figure 5 still shows the misspecification under them. Reuses the SPIR simulator and the Figure 5 Gibbs sampler. | `python observation_schedules/feasibility.py` or `python observation_schedules/figure5.py` |
| [misspecification/](misspecification/) | The paired observations, reference posterior, numerical region comparisons, and Figure 5. | `python misspecification/regions.py` or `python misspecification/plot.py` |

The report's figures use visits at steps 5 and 10. [observation_schedules/visits5_10/run.py](observation_schedules/visits5_10/run.py) runs the shared scripts below with those visits and keeps the observations, weights, draws and densities in its folder. [expected_coverage/visits5_10/run.py](expected_coverage/visits5_10/run.py) does the same for coverage.

On their own, the shared scripts default to visits at steps 9 and 10, and those outputs are not saved here. Both fit scripts then read the SIR training pairs from `python sir/training_pairs.py`. Each evaluation script reads its own method's weights and the visit maps from `python misspecification/observations.py`, then writes `densities.npz` in its method folder.

## Follow the misspecification experiment

1. [observations.py](misspecification/observations.py) simulates the SIR and SPIR outbreaks at the same parameter pair and seed, then records visits at steps 9 and 10. The SPIR delay is two steps for this comparison and eight steps in the separate Figure 4 trajectory example.
2. [reference/likelihood.py](misspecification/reference/likelihood.py) implements $\log h_\theta(x,z)$. It checks the observed maps, then sums $\log K_\theta$ over cells and time steps. [reference/run.py](misspecification/reference/run.py) samples the uniform prior times that joint likelihood by Gibbs sampling. Each iteration redraws every uncertain cell's history from its visit-compatible histories with weights $h_\theta(x,z)$ (only the factors in `log_h_theta_cell` change), draws the number of successful transmissions at each infection, then draws $\theta_1$ and $\theta_2$ from their Beta conditionals. Before sampling it checks that the cell weights equal differences of the full `log_h_theta`. To estimate a reference grid, run `python misspecification/reference/run.py` followed by `python misspecification/reference/grid.py`.
3. [regions.py](misspecification/regions.py) reads three named inputs, one each for the reference, NPE and FMPE. It writes the numerical summary (`summary.csv`), member cells (`cells.csv`), and exact masks and grid edges (`regions.npz`). To obtain just a 95% region, set `MASSES = (0.95,)` and run this script alone.
4. [plot.py](misspecification/plot.py) uses those saved densities and regions to render [the posterior comparison](observation_schedules/visits5_10/figure5-visits5-10.pdf).

## Environment

Use Python 3.11 and `python -m pip install -r requirements.txt`. The [version constraints](constraints-macos-arm64-py311.txt) identify the published macOS environment. Rendering Figure 5 as a PDF or compiling the report requires TeX.
