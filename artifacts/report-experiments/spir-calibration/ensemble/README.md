# Five NPE fits on a shared SIR simulation bank

Step 1 of report Figure 16. These five fits are the first five members of the 20-member ensemble in [../ensemble20/](../ensemble20/), whose `plot.py` draws the figure from this folder's `coverage.npz`.

[Numerical comparison](summary.csv) · [All levels and counts](curves.csv)

## Design

Each NPE saw the same 8,442 parameter and map pairs at visits 5 and 10. The five-fit mixture used five times the number of fits and zero additional simulations. The first member is the report NPE. The other four used its training script and architecture, varying initialization, shuffling and the validation split. Each fit held out 250 pairs. See each `weights-*/training.json` and `npe-loss.csv`.

We used 15 fixed-parameter outbreaks at each SPIR delay and retained those with positive likelihood under SIR. This leaves 15, 14, 15, 14 and 13 cases for delays 0 through 4. The report's expected coverage measures the SIR reference posterior mass of each estimated highest-density region, averaged over these outbreaks. It does not measure the fraction of regions containing the generating parameter.

We evaluated the arithmetic mixture
\[
q(\theta\mid x)=\frac15\sum_{i=1}^5 q_i(\theta\mid x).
\]
Each member was restricted to the unit square, estimating its normalization from the fraction of 3,000 raw flow draws inside the prior support. For each outbreak and fit, we used 2,000 accepted draws to estimate density cutoffs. The mixture used 400 draws per fit and evaluated the full mixture density at each draw. We then counted how many of the same 2,000 thinned SIR Gibbs draws exceeded each cutoff. The original fit was reevaluated using fresh Monte Carlo draws, so small differences from the report are expected.

For each delay, calibration error is the mean absolute difference between expected and nominal coverage across 19 levels from 5% to 95%. Positive reductions favor the mixture. We compare against both the original fit and the mean of the five individual errors. The latter avoids selecting one favorable or unfavorable seed. The 95% intervals use 10,000 paired bootstrap resamples of outbreaks within each delay, conditioning on the trained fits and Monte Carlo samples. They exclude variation from retraining on a different bank.

## Reproduce

Use the repository's Python environment (Python 3.11, torch 2.5.1, sbi 0.25.0). From this folder run

```sh
python train.py && python evaluate.py
```

Training skips saved fits. The scripts run serially and resolve paths from their source files.

Inputs are under [report-experiments](../../). Training uses `observation_schedules/visits5_10/training-bank.npz` and the report member uses `observation_schedules/visits5_10/weights-npe/npe.pt`. Evaluation uses `expected_coverage/visits5_10/results/{observations,reference}.npz`, with `epc-npe.npz` in the same folder for comparison.

In `coverage.npz`, the rows follow the true entries of `feasible` in delay then outbreak order. Models follow `seeds` with the mixture last. `inside` and `thresholds` are indexed by case, model and nominal level. `log_ref` contains the pointwise log densities at the reference draws in chain order with stride 16. `accepted` gives the number of raw draws inside the prior support for each case and fit.

## What changed

The mixture reduced average absolute calibration error relative to the mean single-fit error at all five delays. Its advantage shrank from 2.85 percentage points under SIR to 0.18 points at delay 4. At delay 2 the reduction was 0.68 points (95% paired interval 0.51 to 0.86). Against the original report fit alone, it was 1.02 points (−0.13 to 2.39). The 90% mixture region contained only 36.1% of SIR reference mass on average at delay 2, compared with 32.9% for the original fit. The gain was small relative to the remaining undercoverage.

Across the 95 delay and level pairs, the original fit's newly estimated coverage differed from the report by at most one percentage point.
