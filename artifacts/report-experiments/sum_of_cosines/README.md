# Sum of cosines at the observation zero (report Figure 6)

To redraw Figure 6 from the saved draws, run `python posterior.py`. It writes
`report/figures/sum-of-cosines-posterior.pdf` and needs no GPU.

The FMPE and NPSE fits ran on a rented NVIDIA RTX 4090 (RunPod) with the environment in
[../requirements-gpu.txt](../requirements-gpu.txt). Their training scripts require CUDA. The NPSE
in the figure was trained in two stages: run `npse_gpu/train.py` and then `npse_continued/train.py`,
in that order. The spline NPE baseline (`fit.py`) runs on CPU.

Chen, Bansal and Scott’s Figure 1 compares a conditional normalizing flow and a conditional diffusion with the exact posterior. The simulator here draws independent uniform angles in $(-\pi,\pi)^2$ and adds standard normal noise to the sum of three cosines. The neural estimators see $\theta/\pi$ and $x/4$, as in Appendix F.2. Stored posterior draws use radians. [Paper](https://proceedings.mlr.press/v258/chen25d.html) · [Authors’ simulator](https://github.com/TianyuCodings/cDiff/blob/main/datasets/cos.py)

The reported GPU runs used `sbi==0.25.0` on an RTX 4090. The exact PyTorch builds and fitted settings are saved in each run’s `fit.json`. Run these commands from this directory.

| Command | Experiment | Saved output |
| --- | --- | --- |
| `python fit.py` | Fit the spline NPE baseline and save the exact and fitted density grids. | `densities.npz`, `fit.json` |
| `python width_comparison/train.py --width 256` | Fit the conditional velocity field with an `sbi` flow-matching network on CUDA, select the checkpoint by held-out loss, and sample at zero. | `width_comparison/256/` |
| `python npse_gpu/train.py` | Fit the conditional score with `sbi.inference.NPSE` and draw from its probability-flow ODE posterior. | `npse_gpu/` |
| `python npse_continued/train.py` | Continue from the original NPSE weights on CUDA, select by held-out denoising loss, and sample at zero. | `npse_continued/` |
| `python posterior.py` | Redraw the report figure and evaluate the saved samples and spline NPE grid. | `comparison.json` and [the sum-of-cosines figure](../../../report/figures/sum-of-cosines-posterior.pdf) |

Both figure fits use four hidden layers of 256 units. FMPE trains from scratch for 550 epochs with a cosine learning-rate schedule, and its selected checkpoint is epoch 550. NPSE reached its minimum initial validation loss at its 120-epoch limit, so `npse_continued/train.py` continues it from `npse_gpu/weights.pt` on the same simulation bank. The continuation restarts Adam, because the original checkpoint contained only network weights, and selected epoch 550 out of 580. Both select checkpoints on held-out pairs with fixed times and noise.

The two standard `sbi` fits use the same 131,072 simulated pairs with a 10% validation split. Each method selects its checkpoint using its own validation loss. In the authors’ protocol, each seed sees 25.6 million fresh pairs in 200,000 updates. The saved spline NPE comparison was previously trained on 65,536 pairs. It has four spline transforms; the authors used 32 affine coupling layers. FMPE is an additional comparison in this report. [Authors’ training script](https://github.com/TianyuCodings/cDiff/blob/main/scripts/run_raw.sh)

For the comparison, the area of each square plotting bin converts its probability mass into a density. For the sampled panels, the denominator is the full 100,000 draws. The shared color scale saturates at 0.05. The numerical comparison uses the uncapped masses on a $48\times48$ grid plus an outside-support bin. The exact probabilities come from midpoint quadrature. The `exact_sample_tv` entry measures the sampling discrepancy for a multinomial draw of the same size from the exact bin probabilities. The `uniform_tv` entry gives the error from returning the prior at this observation.
