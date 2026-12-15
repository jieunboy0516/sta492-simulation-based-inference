# SPIR calibration and SIR contraction

Report Figure 4 comes from [joint-sir/](joint-sir/). Report Figure 16 comes from [ensemble20/](ensemble20/), which also uses the five fits in [ensemble/](ensemble/) and the ABC results in [abc/](abc/).

| Experiment | Figure | Estimates and methods |
| --- | --- | --- |
| Twenty NPE fits on the same bank | [Coverage curves](ensemble20/ensemble20.pdf) | [Paired results](ensemble20/summary.csv) · [Method](ensemble20/README.md) |
| Five NPE fits on one simulation bank | Dashed curves in the twenty-fit figure | [Paired results](ensemble/summary.csv) · [Method](ensemble/README.md) |
| Rejection ABC | [Coverage curves](abc/coverage.pdf) | [Counts and intervals](abc/coverage.csv) · [Method](abc/README.md) |
| Joint SIR neural posteriors | [Regions and area](joint-sir/sir.pdf) | [Area and mass](joint-sir/area.csv) · [Grid and masks](joint-sir/regions.npz) |

Both coverage experiments use the [report experiments](../README.md) with visits at steps 5 and 10. At each nominal level, expected coverage averages the fraction of SIR Gibbs draws in the estimated highest-density region over feasible outbreaks. Of 75 simulated outbreaks, 71 admit an SIR history. This measures agreement with the assumed-model posterior. A calibrated curve alone cannot establish recovery of the SPIR generating parameter.

## Joint SIR contraction

[Training and evaluation](joint-sir/README.md) use 15 separately trained networks, one per dataset size. Each network conditions directly on the first \(n\) outbreaks in the same sequence. The 90% region has area 0.0242 at \(n=1\) and 0.0013875 at \(n=15\), a 17.4-fold contraction. At \(n=15\) the posterior mean is \((0.4771,0.2605)\). The density at the generating pair exceeds the cutoff. This single sequence cannot establish bias or asymptotic convergence.
