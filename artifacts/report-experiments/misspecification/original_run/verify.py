"""Compare one rerun of the reported experiment with the saved numerical results."""
import argparse
from pathlib import Path

import numpy as np


PUBLISHED = Path(__file__).resolve().parents[1] / "published"


def check_arrays(run, archive):
    with np.load(PUBLISHED / archive) as expected, np.load(run / archive) as observed:
        if set(observed.files) != set(expected.files):
            raise ValueError(f"Different output arrays in {archive}")
        for key in expected.files:
            left, right = observed[key], expected[key]
            label = f"{archive}: {key}"
            if left.shape != right.shape:
                raise AssertionError(f"{label}: array shapes differ.")
            if right.dtype.kind == "f":
                np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-12, err_msg=label)
            else:
                np.testing.assert_array_equal(left, right, err_msg=label)
    print(f"Matched {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory printed by run.py")
    run = parser.parse_args().run
    for archive in ("figures/evolution.npz", "posterior-grids.npz",
                    "reference/sir-reference-draws.npz", "reference/spir-reference-draws.npz"):
        check_arrays(run, archive)
    if (run / "training").is_dir():
        import torch

        check_arrays(run, "training/training-bank.npz")
        for method in ("npe", "fmpe"):
            name = Path("training") / f"{method}.pt"
            expected = torch.load(PUBLISHED / name, map_location="cpu", weights_only=True)
            fitted = torch.load(run / name, map_location="cpu", weights_only=True)
            if expected.keys() != fitted.keys():
                raise AssertionError(f"{name}: different checkpoint tensors")
            for key in expected:
                torch.testing.assert_close(fitted[key], expected[key], rtol=0, atol=0)
            print(f"Matched every parameter in {name}")
