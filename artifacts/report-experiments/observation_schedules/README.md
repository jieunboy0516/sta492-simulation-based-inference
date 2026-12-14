# Observation schedules that keep SPIR outbreaks in SIR's support

With visits at 9 and 10, about half of the SPIR(θ*, τ ≥ 1) outbreaks have zero SIR
likelihood, so the expected-coverage reference (the exact SIR posterior) does not exist for
them. These scripts compare other visit schedules on the same simulated outbreaks.

Run from `report-experiments/`:

```bash
python observation_schedules/feasibility.py
python observation_schedules/figure5.py
python observation_schedules/visits5_10/run.py
```

| Step | Reuses | Writes |
| --- | --- | --- |
| [sir_support.py](sir_support.py) | `sir/model.py` | (module) Decides whether visit maps at {T} or {a, T} have positive SIR likelihood and returns a compatible SIR history. Handles a gap between visits. |
| [feasibility.py](feasibility.py) | `spir/model.py` `simulate`, Figure 5 settings, `likelihood.py` `log_h_theta` (every history found is checked) | `results/feasibility.csv` (count / 200 per schedule and τ), `results/feasibility.npz` |
| [visits5_10/run.py](visits5_10/run.py) | The Figure 5 scripts (training pairs, observations, Gibbs reference and KDE grid, NPE/FMPE fit and evaluation, regions, plot), run unchanged with visits {5, 10} and paths in `visits5_10/`. The shared steps are defined in [visits10/run.py](visits10/run.py), whose own {10} outputs were removed. | `visits5_10/figure5-visits5-10.pdf`/`.png`, `visits5_10/summary.csv`, weights in `visits5_10/weights-npe/`, `visits5_10/weights-fmpe/` |
| [figure5.py](figure5.py) | `misspecification/reference/run.py` Gibbs sampler and chain starts, `hidden_paths.py` | `results/figure5-summary.csv`, `results/figure5-draws.npz` |

`figure5.py` samples, for the Figure 5 seed and four more, the exact posteriors of the SIR
model on the SIR outbreak, the SPIR(τ = 2) model on the SPIR outbreak, and the SIR model on the
SPIR outbreak (the target of an estimator trained on SIR). The column
`shift_from_spir_on_spir` is the Mahalanobis distance of a posterior mean from the correct
(SPIR) posterior mean, in the correct posterior's covariance.
