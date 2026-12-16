# Joint SIR posterior contraction (report Figure 4)

[Figure](sir.pdf) · [PNG](sir.png) · [Means, areas and masses](area.csv) · [Grid and region membership](regions.npz)

## Experiment

Each of the 15 networks estimates a separate conditional density
\[
q_{\phi_n}(\theta\mid X_1,\ldots,X_n), \qquad n=1,\ldots,15.
\]
Every training example has one parameter pair and \(n\) independent outbreaks simulated at that pair. Each outbreak consists of two binary symptomatic maps at steps 5 and 10 on the report's \(24\times24\) lattice. The report's prior is uniform on the unit square. The training objective for each network is
\[
-\frac1{8192}\sum_{i=1}^{8192}
\log q_{\phi_n}\bigl(\theta^{(i)}\mid X^{(i)}_{1:n}\bigr).
\]

[bank.py](bank.py) uses the first outbreak of each of the report's 8,442 pairs and simulates 14 additional independent outbreaks per parameter with its original SIR simulator. The training and validation datasets at size \(n\) use the first \(n\) outbreaks in each row, keeping parameter draws and the 8,192/250 split fixed. The number of outbreak simulations seen by a network therefore grows linearly with \(n\). The 15 networks share no fitted parameters. [sets.npz](sets.npz) contains the packed maps, parameters, visits and simulation seeds.

[train.py](train.py) uses the report's four-transform neural spline flow with eight bins, one residual block and 48 hidden features. A trainable permutation-invariant encoder replaces the single-map identity embedding. For each outbreak it processes all 1,152 binary inputs through a learned layer. It also computes seven spatial features (square roots of counts, mean radii, adjacent symptomatic pairs per symptomatic cell at both visits, and the fraction of step-5 symptomatic cells still symptomatic at step 10). A shared neural network combines the cell and spatial features for each outbreak. The flow conditions on their pooled representation, averaging across outbreaks within the set. The encoder and flow are trained together from scratch for each \(n\), using Adam, batches of 512, cosine decay from 0.001, and at most 80 epochs. The saved checkpoint minimizes validation loss, with patience 12.

[evaluate.py](evaluate.py) conditions the network for each \(n\) on the first \(n\) zero-delay outbreaks in the report's coverage experiment. These simulated observations share the generating pair \((0.49896,0.26451)\) and are independent of training. The script checks invariance to order reversal and compares cached evaluations against direct network calls. It normalizes each separate density on the prior square using a \(400\times400\) midpoint grid, computes its posterior mean, and adds cells in decreasing density order until the mass reaches 90%. Area is the fraction of the 160,000 cells included. The coarser area check uses every other grid point along each axis. The CSV reports membership of the grid cell containing the generating value.

[plot.py](plot.py) interpolates contours at the lowest included density. The path joins all 15 posterior means in increasing order of \(n\). The color key below the panels identifies the five contours. The right panel shows raw area $A_n$ on logarithmic axes with $A_1/n$ anchored at the one-outbreak area $A_1=0.0242$. The array `mask[n-1]` gives region membership, with recovery along rows and transmission along columns.

## Reproduction

From this folder with the workspace Python environment active, run

```sh
python bank.py && python train.py && python evaluate.py && python plot.py
```

The full command regenerates the deterministic bank and reuses existing checkpoints. To retrain from scratch, run the scripts in a fresh sibling folder. To redraw only, run `python plot.py` with the saved `regions.npz`. All paths resolve relative to the scripts. Python 3.11, PyTorch 2.5.1 and sbi 0.25.0 were used on CPU in one process per step.

Inputs under [report-experiments](../../) are `observation_schedules/visits5_10/training-bank.npz`, `sir/model.py` and `expected_coverage/visits5_10/results/observations.npz`.

## Checks

The CSV also compares the network log density evaluated at the exact generating parameter against the log density cutoff. At \(n=15\) these were 5.673 and 4.931, respectively. All 15 grid regions contain between 90.00% and 90.06% of normalized mass. The maximum relative area difference on the coarser grid is 1.07%. The path reflects both the addition of new outbreaks and differences between independently trained networks.

[LaTeX figure and caption](figure.tex) use the copy of the vector PDF in the report's `figures/sir-contraction.pdf`. Rendering with `plot.py` requires pdfLaTeX, PGF, Latin Modern, TeX Gyre Heros. The script writes the PDF here, plus a 300 dpi PNG preview if Poppler's `pdftoppm` is installed.
