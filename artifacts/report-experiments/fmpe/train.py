"""Fit the FMPE posterior estimator on the shared SIR training pairs."""
import json
from os.path import relpath
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sbi.inference import FMPE
from sbi.utils import BoxUniform
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fmpe.model import fmpe

BANK = HERE.parent / "sir/training-bank.npz"
OUTPUT = HERE / "weights"
MODEL_SEED, TRAINING_SEED = 2400, 2401
N_VALIDATION = 250
BATCH, LEARNING_RATE, PATIENCE, EPOCHS = 128, 0.0005, 25, 250
VALIDATION_TIMES = 4

if __name__ == "__main__":
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=True)
    with np.load(BANK) as bank:
        shape = tuple(map(int, bank["map_shape"]))
        theta = torch.tensor(bank["theta"], dtype=torch.float32)
        x = torch.tensor(np.unpackbits(bank["maps"], axis=1, count=np.prod(shape)),
                         dtype=torch.float32)
        visits = bank["visits"].tolist()

    prior = BoxUniform(torch.zeros(2), torch.ones(2))
    torch.manual_seed(MODEL_SEED)
    with TemporaryDirectory() as log_dir, SummaryWriter(log_dir) as log:
        trainer = FMPE(prior=prior, vf_estimator=fmpe(shape), summary_writer=log)
        trainer.append_simulations(theta, x)
        torch.manual_seed(TRAINING_SEED)
        net = trainer.train(training_batch_size=BATCH, learning_rate=LEARNING_RATE,
                            stop_after_epochs=PATIENCE, max_num_epochs=EPOCHS - 1,
                            validation_fraction=N_VALIDATION / len(theta), validation_times=VALIDATION_TIMES)
    net.load_state_dict(trainer._best_model_state_dict)
    torch.save(net.state_dict(), OUTPUT / "fmpe.pt")
    losses = np.column_stack((trainer.summary["training_loss"], trainer.summary["validation_loss"]))
    np.savetxt(OUTPUT / "fmpe-loss.csv", losses, delimiter=",",
               header="training_loss,validation_loss", comments="")
    settings = dict(visits=visits, map_shape=shape, bank=relpath(BANK, OUTPUT),
                    model_seed=MODEL_SEED, training_seed=TRAINING_SEED, validation=N_VALIDATION,
                    batch=BATCH, learning_rate=LEARNING_RATE, patience=PATIENCE, epochs=EPOCHS,
                    fm_validation_times=VALIDATION_TIMES)
    (OUTPUT / "training.json").write_text(json.dumps(settings, indent=2))
