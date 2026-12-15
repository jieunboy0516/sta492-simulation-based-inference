# Fixed-budget NPE ensembles on SIR and SPIR outbreaks (report Figure 16)

[Figure](ensemble20.pdf) · [PNG](ensemble20.png) · [Counts and curves](curves.csv) · [Calibration differences](summary.csv) · [LaTeX figure](figure.tex)

## What the curves measure

Each gray curve is one of 20 separately trained NPEs. Navy is the equal-weight mixture of all 20. Dashed light blue uses the original five, which are also members of the larger ensemble. Teal is [rejection ABC](../abc/README.md) on seven spatial summaries with 128 accepted neighbors. The diagonal shows ideal agreement with the SIR reference posterior. A curve below the diagonal indicates overconfidence relative to that reference, and one above it indicates conservatism.

The report tests 15 outbreaks per delay at the same generating parameter and visits 5 and 10. As in the original analysis, only outbreaks with positive SIR likelihood are included. The five panels use 15, 14, 15, 14 and 13 outbreaks. For each nominal level, the plotted quantity is the average fraction of the 2,000 thinned SIR Gibbs draws inside the estimated highest posterior density region. It measures agreement with the assumed-model posterior, not repeated inclusion of the generating parameter. The 19 interior levels are estimated from 5% to 95% in increments of 5 percentage points. The plotted curves stop at the outermost evaluated levels, matching the report’s expected coverage figure.

## Simulation and evaluation budget

The original 8,442 SIR simulations are reused for every fit, with 250 held out per fit. Increasing the size of the ensemble only increases training and evaluation work. The five original models use seeds 2400 through 2800 in increments of 100. The additional fits continue through 4300 with the same report NPE architecture and training settings. See [the original experiment](../ensemble/README.md) for details.

For each outbreak and each fit, estimate the probability of landing in the prior square using 3,000 raw flow draws. Restrict the density to that square and divide by the estimated probability. The ensemble density is
\[
q_{20}(\theta\mid x) = \frac{1}{20}\sum_{i=1}^{20}q_i(\theta\mid x).
\]
To set the ensemble thresholds, evaluate this density at 100 accepted draws from each member, 2,000 total. Each single fit uses 2,000 draws of its own. The five-member thresholds are from the original run with 400 draws per fit. All approaches use the same reference draws.

Calibration error is the mean absolute gap between nominal and expected coverage over the 19 levels. A positive gain is a reduction in error from using 20 fits. The single-fit comparison averages the 20 separate errors. The paired 95% percentile intervals use 10,000 resamples of whole outbreaks within each delay (seed 1717). They condition on the bank, fitted models, and saved Monte Carlo draws.

## Reproduction

From this folder with the repository environment active, run

```sh
python fit.py && python score.py && python plot.py
```

The scripts use paths relative to their files and run serially. Existing checkpoints are reused. To redraw only, run `python plot.py`. Inputs include the five [earlier fits](../ensemble/) and their `coverage.npz`, [ABC counts](../abc/abc.npz), plus the [report experiments](../../) files `observation_schedules/visits5_10/training-bank.npz`, `observation_schedules/visits5_10/weights-npe/npe.pt` and `expected_coverage/visits5_10/results/{observations,reference}.npz`.

In `coverage.npz`, cases follow the true entries of `feasible` in row order. The model axis follows `seeds` with the 20-member ensemble last. The arrays `log_ref`, `thresholds` and `inside` store reference log densities, region cutoffs and counts. For level index \(j\), reference membership is given by \(\texttt{log\_ref}\ge\texttt{thresholds}[:,:,j,\mathrm{None}]\). Plotting uses pdfLaTeX with PGF. The PNG preview uses Poppler’s pdftoppm and is skipped if it is missing.
