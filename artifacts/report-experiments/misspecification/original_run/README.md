# Original published run

This directory preserves the original sampling and rendering code for [the published results](../published/). The [experiment guide](../../README.md) links to the individual calculations and their current implementations.

From the experiment guide's directory, run `python run.py` to replay the original chains and use the bundled neural checkpoints. Add `--retrain` to regenerate the original training bank and fits. The output goes to a fresh directory under `misspecification/runs/`. `python misspecification/original_run/verify.py PATH` compares it with the published arrays. The original settings are in [settings.json](settings.json).

The historical chain sampled hidden infection intervals and auxiliary transmission counts. The final reference density averaged conditional Beta bin masses over its retained draws. The newer [Gibbs script](../reference/run.py) uses the report's joint likelihood and transition kernel directly and produces a separate estimate.
