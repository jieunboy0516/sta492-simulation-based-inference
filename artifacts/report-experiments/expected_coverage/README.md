# Expected coverage under increasing incubation delay (report Figure 14)

Expected coverage (report, Definition "Expected coverage") of the Figure 13 NPE and
FMPE posteriors, which were trained on SIR, on outbreaks from SPIR(θ*) with τ = 0, …, 4.
As in the report's definition (Cannon et al. 2022, eq. 9), the reference is the exact posterior
under the assumed SIR model, given each SPIR outbreak.

Run from `report-experiments/`:

```bash
python expected_coverage/visits5_10/run.py
```

This runs the four scripts below with visits {5, 10} and the weights in
`observation_schedules/visits5_10/`, and writes to `visits5_10/results/`. Add a step number to
start from that step; `python expected_coverage/visits5_10/run.py 4` only redraws the figure.
The table lists each script's own default paths, which a direct run of the script uses.

| Step | Reuses | Reads | Writes |
| --- | --- | --- | --- |
| [observations.py](observations.py) | `spir/model.py` `simulate`; settings from `misspecification/observations.py` | | `results/observations.npz` |
| [reference.py](reference.py) | `misspecification/reference/run.py` Gibbs sampler (`gibbs_chain`, Figure 13 starts, warmup and draws) with the SIR model; outbreaks with zero SIR likelihood are recorded and left out | `results/observations.npz` | `results/reference.npz` (draws, R-hat) |
| [epc.py](epc.py) | `{npe,fmpe}/weights/` (written by a direct run of `npe/train.py`, `fmpe/train.py`; `run.py` uses the report's weights instead) via `npe/model.py`, `fmpe/model.py` | the two above | `results/epc-npe.npz`, `results/epc-fmpe.npz` (reference draws inside each region, and the denominator) |
| [plot.py](plot.py) | | `results/epc-*.npz` (one panel per file present) | `results/expected-coverage.pdf`, `.png`, `.csv` |

For each dataset x, the γ-HPD region of q is {θ : q(θ | x) ≥ ĉ_γ}, where ĉ_γ is the
empirical (1 − γ)-quantile of q at `Q_DRAWS` draws from q (report, Section 2). Its
coverage is the share of reference draws inside it. The plotted value averages this
share over the datasets for each τ.
