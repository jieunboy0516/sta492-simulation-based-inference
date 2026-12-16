---
name: reproducible-experiment
description: Implement small, reproducible computational experiments whose code a reader can map directly to the task or report.
---

# Reproducible experiment

Treat each requested calculation as something a reader will open, understand, edit, and run on its own. Group files by the models, methods, or high-level experiments named in the task. Keep related steps, including plots, as short runnable scripts in the same folder. Put editable constants such as `SEED`, `THETA`, observation times, and output settings at the top, with units where needed.

Follow the order, names, and equations in the task. If a report defines a joint likelihood or statistic, give it an identifiable function and use that function in the calculation. Use a library for standard algorithms such as MCMC. Keep the target distribution and the library call together. Omit configuration machinery, defensive wrappers, and checks for hypothetical misuse. Keep checks that protect the meaning of a result.

Run each experiment with one command. If it shares a model or consumes another experiment's output, name that dependency and the exact input file beside the entry point. Allow a downstream calculation to run directly on saved inputs.

Save the effective settings and the actual numerical result used in the analysis. For a region, save its coordinates and membership. For a proportion, report the count and denominator. Give the reader the run command and the result location.
