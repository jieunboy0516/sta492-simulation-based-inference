# Gaussian NPE under mixture misspecification (report Figure 15)

[Figure](mixture.pdf) · [Preview](mixture.png) · [Numerical results](results.csv) · [LaTeX caption](figure.tex)

## What happened

For one nested sequence, the distance between the neural posterior mean and the KL projection fell from 0.633 at five observations to 0.013 at 500. The path moved away from the projection at 25 and 100 observations. The 90% region shrank from 8.703 to 0.0503 square parameter units. At five observations its area was 10.1% smaller than the Gaussian likelihood benchmark. The gap was 0.8% at 500.

This supports contraction toward the projection on this sequence. One sequence cannot establish convergence or repeated-sampling coverage. The estimator uses Gaussian sufficient statistics and an output transformation tailored to the expected scale of posterior uncertainty. The experiment tests whether this estimator tracks Gaussian inference on mixture data. It does not show that a generic network learns the rate from raw observations.

## Design

The observations come from \(P_*=0.8\mathcal N(0,1)+0.2\mathcal N(3,1)\). The simulator draws from \(\mathcal N(\mu,\sigma^2)\) with independent uniform priors over \([-3,4]\) and \([0.1,4]\). The dark cross marks the main component's parameters. The star marks the minimizer of
\[
D_{\mathrm{KL}}(P_*\Vert P_{\mu,\sigma})=
\tfrac12\log(2\pi)+\log\sigma+
\frac{2.44+(\mu-0.6)^2}{2\sigma^2}-H(P_*).
\]
Matching the mixture mean and standard deviation gives \((0.6,\sqrt{2.44})\). Numerical integration of the mixture entropy gives a minimum divergence of 0.07291 nats. The heatmap clips values above 2 nats, using a square-root color scale. The plot zooms into the region containing all contours.

[train.py](train.py) trains seven separate neural spline flows. For each size, 16,384 training and 1,024 validation sets each have their own parameter pair. Each flow conditions jointly on the sample mean and standard deviation (divisor \(n\)), which are sufficient for the Gaussian likelihood. It predicts a density for
\[
z=\left(\sqrt n(\mu-\bar x)/s,\ \sqrt{2n}\log(\sigma/s)\right).
\]
This invertible change of coordinates keeps the training scale comparable across sizes and supplies no mixture parameters. The flows have four transforms, eight bins, 48 hidden units and one residual block. Training uses Adam with cosine learning-rate decay and retains the minimum validation loss. Seeds and optimizer settings are in the script. The mixture observations are used only for evaluation.

[evaluate.py](evaluate.py) multiplies the fitted density in transformed coordinates by the Jacobian \(\sqrt{2}n/(s\sigma)\), restricts to prior support and normalizes on a midpoint grid with spacing 0.005. The reference uses the Gaussian log likelihood \(-n[\log\sigma+(s^2+(\bar x-\mu)^2)/(2\sigma^2)]\) up to a constant. Each region includes the highest-density cells up to at least 90% mass. All achieved masses are within 0.00004 of target. Doubling the grid spacing changes the neural areas by at most 0.30%. Small irregularities in the learned contours are retained. The dashed line uses the Gaussian large-sample ellipse area \(\pi(-2\log 0.1)\sigma_\dagger^2/(\sqrt{2}n)\).

## Reproduce

With the workspace environment active, run from this folder

```sh
python train.py && python evaluate.py && python plot.py
```

The scripts use paths relative to their own directory. Training reuses existing checkpoints. Run in a fresh folder with just the scripts to refit. To redraw from [regions.npz](regions.npz), run only [plot.py](plot.py). The environment uses Python 3.11, NumPy, SciPy, PyTorch 2.5.1, sbi 0.25.0 and Matplotlib with pdfLaTeX, PGF, Latin Modern and TeX Gyre Heros; pdftoppm (optional) makes the PNG preview.

The observation sequence and component indicators are in `observations.npz`. Each `bank-*.npz` stores parameters and sufficient statistics, each `fit-*.pt` stores weights and selected epoch, and each `loss-*.csv` records training and validation losses. In `regions.npz`, `mask`, `exact_mask` and `logq` index sample size, standard deviation and mean in that order. Log densities have their peak subtracted. The CSV includes posterior means, distances, areas, cell counts and enclosed masses.
