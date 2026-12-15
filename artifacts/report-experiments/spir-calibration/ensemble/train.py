"""Fit additional report NPEs on the same simulation bank."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1]
SCHEDULE = REPORT / "observation_schedules/visits5_10"
DATA = REPORT / "expected_coverage/visits5_10/results"
SEEDS = [2400, 2500, 2600, 2700, 2800]
sys.path.insert(0, str(REPORT))
from observation_schedules.visits10.run import run_main


def weights(seed):
    return SCHEDULE / "weights-npe" if seed == 2400 else HERE / f"weights-{seed}"


def fit(seed):
    if not (weights(seed) / "training.json").exists():
        run_main("npe.train", BANK=SCHEDULE / "training-bank.npz", OUTPUT=weights(seed),
                 MODEL_SEED=seed, TRAINING_SEED=seed + 1)


if __name__ == "__main__":
    for seed in SEEDS[1:]:
        fit(seed)
