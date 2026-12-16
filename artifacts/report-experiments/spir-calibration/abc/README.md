# Rejection ABC on SPIR outbreaks (ABC curves in report Figure 16)

Run `python coverage_abc.py` from this directory with its Python environment (NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2). The script resolves paths relative to itself. To redraw from saved counts, run `python -c 'from coverage_abc import plot; plot()'` within this directory.

The inputs under `../../` are

- `observation_schedules/visits5_10/training-bank.npz` with 8,192 SIR training pairs from the uniform prior. The 250 validation pairs are excluded.
- `expected_coverage/visits5_10/results/observations.npz` with SPIR maps at visits 5 and 10 and the report's fixed generating parameters.
- `expected_coverage/visits5_10/results/reference.npz` with SIR Gibbs draws and feasibility masks. Following the report code we keep every 16th draw in each of four chains, giving 2,000 draws per feasible outbreak.

[Coverage curves](coverage.pdf) · [PNG](coverage.png) · [Counts and intervals](coverage.csv)

For each outbreak, accept the closest \(k\) simulations, breaking ties in bank order. Hamming counts disagreements across both binary maps. The other panels use Euclidean distance after dividing each summary by its training standard deviation. At each visit we measure the symptomatic count, mean distance from the grid center (zero for empty maps), and number of symptomatic pairs sharing an edge. The seventh summary counts cells symptomatic at both visits.

Smooth accepted parameters on a \(256\times256\) grid over the unit square with a Gaussian kernel reflected at each boundary. The diagonal bandwidth in coordinate \(j\) is \(s_j k^{-1/6}\), with \(s_j\) the accepted sample standard deviation. Include cells in decreasing density order until their mass reaches \(\gamma\), including ties. The maximum excess mass was below 0.00044.

Expected coverage is the average **SIR reference posterior mass** in these ABC regions. Only outbreaks with positive SIR likelihood contribute (15, 14, 15, 14, 13 by increasing delay). Bands show pointwise 95% percentile intervals from 10,000 bootstrap resamples of outbreaks within delay, conditional on the bank and saved Gibbs draws. They do not measure repeated-sampling inclusion of the generating parameter.

At \(\gamma=0.8\), summary ABC with 128 accepted draws covers 29,711/30,000 reference draws at \(\tau=0\), 23,619/30,000 at \(\tau=2\), and 5,855/26,000 at \(\tau=4\). Accepting 512 increases the last fraction to 7,366/26,000. Full-map Hamming performs poorly even at zero delay, covering 3,270/30,000. Its accepted maps average only 17 symptomatic cell-visits there, compared with 89 observed and 88 for summary ABC with the same acceptance count. Hamming can favor sparse maps when infections occupy different cells.

In [abc.npz](abc.npz), the first three axes of per-outbreak results index method, delay and outbreak. For feasible outbreaks, \(\texttt{first\_level}\le j\) gives the region for zero-based level index \(j\). Grid edges apply to both parameters in bank order. The archive also includes the achieved masses, bandwidths, tolerances, accepted bank indices (padded with \(-1\)), counts, denominators, and bootstrap settings.
