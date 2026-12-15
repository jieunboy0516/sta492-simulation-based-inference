# STA492 report experiments

This folder holds the code and saved results behind every computed figure in
`report/report.tex`. The table below follows the report's *Code Availability* section: find
the figure, open its folder, and run the command. Every command runs from this folder
(`artifacts/report-experiments/`) and resolves its paths from its own file, so absolute
script paths also work.

Each experiment keeps its saved results next to its code, so the **redraw** commands rebuild
a figure in seconds without training anything. The **full run** commands repeat the
simulation and training as well.

## Figures

| Report figure | Folder | Redraw from saved results | Full run |
| --- | --- | --- | --- |
| 1. SIR outbreak | [sir/](sir/) | `python sir/example.py` (simulates, no training) | same |
| 2, 3. Transition and graphical model diagrams | [sir/diagrams/](sir/diagrams/) | Hand-written TikZ, input directly by the report | – |
| 4. SIR posterior contraction | [spir-calibration/joint-sir/](spir-calibration/joint-sir/) | `python spir-calibration/joint-sir/plot.py` | `bank.py`, `train.py`, `evaluate.py`, `plot.py` in that folder (CPU) |
| 5. NPE, NLE and NRE against the exact SIR posterior | [sir_ten_step_comparison/](sir_ten_step_comparison/) | `python sir_ten_step_comparison/plot.py` | `simulate.py`, `train.py`, `plot.py` in that folder (CPU, minutes) |
| 6. Sum of cosines | [sum_of_cosines/](sum_of_cosines/) | `python sum_of_cosines/posterior.py` | See its [README](sum_of_cosines/README.md). The FMPE and NPSE fits need a CUDA GPU. |
| 7. Flow snapshots | [fmpe/flow_snapshots.py](fmpe/flow_snapshots.py) | `python fmpe/flow_snapshots.py` | Redraws the group presentation's saved flow (`presentation/group-presentation/sir-talk/flow-data.html`). Its training code is not part of this repository. |
| 8–11. Summary statistics | [`simulations/sir/`](../../simulations/sir/) at the repository root | See that folder's README | – |
| 12. SPIR outbreak | [spir/](spir/) | `python spir/example.py` (simulates, no training) | same |
| 13. SIR and SPIR posteriors | [observation_schedules/visits5_10/](observation_schedules/visits5_10/) | `python observation_schedules/visits5_10/run.py 6` | `python observation_schedules/visits5_10/run.py` (slow: Gibbs sampling and two network fits on CPU) |
| 14. Expected coverage | [expected_coverage/visits5_10/](expected_coverage/visits5_10/) | `python expected_coverage/visits5_10/run.py 4` | `python expected_coverage/visits5_10/run.py` (slow: Gibbs sampling on 75 outbreaks; reuses the Figure 13 networks) |
| 15. Mixture misspecification | [mixture-contraction/](mixture-contraction/) | `python mixture-contraction/plot.py` | `train.py`, `evaluate.py`, `plot.py` in that folder (CPU) |
| 16. NPE ensembles and ABC | [spir-calibration/ensemble20/](spir-calibration/ensemble20/) | `python spir-calibration/ensemble20/plot.py` | [ensemble/](spir-calibration/ensemble/) `train.py`, `evaluate.py`, then [abc/](spir-calibration/abc/) `coverage_abc.py`, then `fit.py`, `score.py`, `plot.py` in `ensemble20/` |

The numbers quoted around Figures 1, 12 and 13 come from `report/figures/experiment-values.tex`.
To rewrite that file from the saved results, run `python report_values.py`. It also checks the
statements the text makes about those results.

The scripts for Figures 1, 6, 7 and 12 write straight into `report/figures/`. The others write
into their own folder. The report uses copies of those files:

| Figure | Written by the script | Copy in `report/figures/` |
| --- | --- | --- |
| 4 | `spir-calibration/joint-sir/sir.pdf` | `sir-contraction.pdf` |
| 5 | `sir_ten_step_comparison/sir-ten-step-comparison.pdf` | `sir-ten-step-comparison.pdf` |
| 13 | `observation_schedules/visits5_10/figure5-visits5-10.pdf` | `cellular-posterior-comparison-visits5-10.pdf` |
| 14 | `expected_coverage/visits5_10/results/expected-coverage.pdf` | `expected-coverage-visits5-10.pdf` |
| 15 | `mixture-contraction/mixture.pdf` | `mixture-contraction.pdf` |
| 16 | `spir-calibration/ensemble20/ensemble20.pdf` | `spir-ensemble20.pdf` |

## How Figures 13 and 14 are put together

The misspecification experiment reuses the same building blocks for both figures.

| Folder | Contents |
| --- | --- |
| [sir/](sir/), [spir/](spir/) | The simulators ([sir/model.py](sir/model.py), [spir/model.py](spir/model.py)) and the SIR training pairs ([sir/training_pairs.py](sir/training_pairs.py)) |
| [misspecification/](misspecification/) | The SIR/SPIR outbreak pair, the exact reference posterior, HPD regions and the Figure 13 plot |
| [npe/](npe/), [fmpe/](fmpe/) | The two neural posterior estimators: network, training and evaluation |
| [observation_schedules/](observation_schedules/) | [pipeline.py](observation_schedules/pipeline.py) chains the steps above. [visits5_10/run.py](observation_schedules/visits5_10/run.py) runs it with the report's visits at steps 5 and 10 and keeps every input and output in `visits5_10/`. |
| [expected_coverage/](expected_coverage/) | Coverage of the Figure 13 networks on SPIR outbreaks with τ = 0,…,4. [visits5_10/run.py](expected_coverage/visits5_10/run.py) runs it and keeps its results in `visits5_10/results/`. |

`run.py` reproduces the saved results; use it. A shared script run on its own, such as
`python npe/train.py`, uses the report's settings but writes into its own folder.

Following the exact reference posterior:

1. [observations.py](misspecification/observations.py) simulates an SIR outbreak and an SPIR outbreak with τ = 2 at the same parameter pair and seed, and records the maps at steps 5 and 10.
2. [reference/likelihood.py](misspecification/reference/likelihood.py) implements $\log h_\theta(x,z)$: it checks the observed maps, then sums $\log K_\theta$ over cells and time steps. [reference/run.py](misspecification/reference/run.py) samples the uniform prior times this joint likelihood by Gibbs sampling. Each iteration redraws every uncertain cell's history from its visit-compatible histories, draws the number of successful transmissions at each infection, then draws $\theta_1$ and $\theta_2$ from their Beta conditionals. [reference/grid.py](misspecification/reference/grid.py) turns the draws into a density grid.
3. [regions.py](misspecification/regions.py) computes the HPD regions of the reference, NPE and FMPE posteriors and writes `summary.csv`.
4. [plot.py](misspecification/plot.py) draws Figure 13.

## Environment

Use Python 3.11 and `python -m pip install -r requirements.txt`. The
[version constraints](constraints-macos-arm64-py311.txt) record the macOS environment used for
every CPU result. The GPU fits for Figure 6 used [requirements-gpu.txt](requirements-gpu.txt).

The plots render text with pdfLaTeX, so TeX (with PGF, Latin Modern and TeX Gyre Heros) must be
installed. Some scripts also save a PNG preview with Poppler's `pdftoppm` (`brew install
poppler`), or with `sips` on macOS. They skip the preview if it is missing.
