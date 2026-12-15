"""Extend the original five NPEs with 15 independent fits on the same bank."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ensemble"))
from train import SCHEDULE, DATA, SEEDS as ORIGINAL, weights as original_weights, run_main

SEEDS = list(range(2400,4400,100))
assert SEEDS[:5]==ORIGINAL

def weights(seed):
    return original_weights(seed) if seed in ORIGINAL else HERE/f"weights-{seed}"

if __name__=="__main__":
    for seed in SEEDS[5:]:
        if not (weights(seed)/"training.json").exists():
            print("Training",seed,flush=True)
            run_main("npe.train",BANK=SCHEDULE/"training-bank.npz",OUTPUT=weights(seed),
                     MODEL_SEED=seed,TRAINING_SEED=seed+1)
