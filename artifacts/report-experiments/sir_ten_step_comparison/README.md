# NPE, NLE and NRE against the exact SIR posterior (report Figure 5)

This uses the outbreak of Figure 13(a), observed at every step $t=1,\dots,10$. The maps then
determine every grid $z_t$, so the posterior under the uniform prior is available in closed form.
Seven counts are sufficient for $\theta$.

Run from this folder (CPU, a few minutes):

```bash
python simulate.py   # 65,536 training, 8,192 validation and 200 test outbreaks -> simulations.npz
python train.py      # MDN-NPE, MDN-NLE and NRE on the same pairs -> densities.npz, fit.json, weights.pt
python plot.py       # -> sir-ten-step-comparison.pdf (the report's copy: report/figures/sir-ten-step-comparison.pdf)
```

To redraw from the saved densities, run only `python plot.py`. `run.log` records the saved run.
All three networks use the same pairs, widths, optimizer, batch size and number of epochs (see
`fit.json`).

[calibration_check.py](calibration_check.py) is a separate check of the closed-form posterior. It
simulates outbreaks with an independent implementation of Algorithm 1 and confirms that the
$q$-HPD regions contain the true $\theta$ in a fraction $q$ of outbreaks.
