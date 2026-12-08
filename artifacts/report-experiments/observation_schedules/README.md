# Observation schedules that keep SPIR outbreaks in SIR's support

With visits at 9 and 10, about half of the SPIR(θ*, τ ≥ 1) outbreaks have zero SIR
likelihood, so the expected-coverage reference (the exact SIR posterior) does not exist for
them. These scripts compare other visit schedules on the same simulated outbreaks.

Run from `report-experiments/`:

```bash
python observation_schedules/feasibility.py
python observation_schedules/figure5.py
python observation_schedules/visits10/run.py
```

| Step | Reuses | Writes |
| --- | --- | --- |
| [sir_support.py](sir_support.py) | `sir/model.py` | (module) Decides whether visit maps at {T} or {a, T} have positive SIR likelihood and returns a compatible SIR history. `expected_coverage/reference.py`'s `sir_initial_path` is exact only for consecutive visits; this one also handles a gap between visits. |
| [feasibility.py](feasibility.py) | `spir/model.py` `simulate`, Figure 5 settings, `likelihood.py` `log_h_theta` (every history found is checked) | `results/feasibility.csv` (count / 200 per schedule and τ), `results/feasibility.npz` |
| [visits10/run.py](visits10/run.py) | The original Figure 5 scripts (training pairs, observations, Gibbs reference and KDE grid, NPE/FMPE fit and evaluation, regions, plot), run unchanged with visits {10} and paths in `visits10/` | `visits10/figure5-visits10.pdf`/`.png`, `visits10/summary.csv`, new weights in `visits10/weights-npe/`, `visits10/weights-fmpe/` |
| [figure5.py](figure5.py) | `misspecification/reference/run.py` Gibbs sampler and chain starts, `hidden_paths.py` | `results/figure5-summary.csv`, `results/figure5-draws.npz` |

`figure5.py` samples, for the Figure 5 seed and four more, the exact posteriors of the SIR
model on the SIR outbreak, the SPIR(τ = 2) model on the SPIR outbreak, and the SIR model on the
SPIR outbreak (the target of an estimator trained on SIR). The column
`shift_from_spir_on_spir` is the Mahalanobis distance of a posterior mean from the correct
(SPIR) posterior mean, in the correct posterior's covariance.
