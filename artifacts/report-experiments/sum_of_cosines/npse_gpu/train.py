"""Fit a larger sbi NPSE on the shared cosine training bank, using one CUDA GPU.

Run python npse_gpu/train.py. Requires the sibling cosine_data.py, sbi 0.25.0 and CUDA.
"""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sbi
import torch
from sbi.inference import NPSE
from sbi.neural_nets import posterior_score_nn
from sbi.inference.posteriors.posterior_parameters import VectorFieldPosteriorParameters
from sbi.utils import BoxUniform
from torch.utils.tensorboard import SummaryWriter

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from cosine_data import DATA_SEED, training_data

SEED = 591
WIDTH, LAYERS = 256, 4
EPOCHS, PATIENCE = 120, 25
BATCH, RATE = 1024, 0.0005
DRAWS = 100_000
TOL = 1e-4


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    theta, x = training_data()
    prior = BoxUniform(-torch.ones(2), torch.ones(2), device="cuda")
    builder = posterior_score_nn("mlp", sde_type="ve", hidden_features=WIDTH,
                                 num_layers=LAYERS, layer_norm=False, z_score_x=None,
                                 z_score_theta=None, t_embedding_dim=16)
    with TemporaryDirectory() as logs, SummaryWriter(logs) as writer:
        trainer = NPSE(prior=prior, device="cuda", vf_estimator=builder, summary_writer=writer)
        trainer.append_simulations(theta, x)
        net = trainer.train(training_batch_size=BATCH, learning_rate=RATE, validation_fraction=.1,
                            validation_times=5, max_num_epochs=EPOCHS-1, stop_after_epochs=PATIENCE)
    net.load_state_dict(trainer._best_model_state_dict)
    torch.save({name: p.cpu() for name,p in net.state_dict().items()}, OUT / "weights.pt")
    losses = trainer.summary["validation_loss"]
    settings = dict(seed=SEED, data_seed=DATA_SEED, device=torch.cuda.get_device_name(),
                    torch=torch.__version__, sbi=sbi.__version__, sde="ve", layer_norm=False,
                    hidden_width=WIDTH, num_layers=LAYERS, time_embedding=16,
                    parameter_count=sum(p.numel() for p in net.parameters()),
                    batch=BATCH, rate=RATE, epochs_run=len(losses), max_epochs=EPOCHS,
                    selected_epoch=int(np.argmin(losses))+1, patience=PATIENCE,
                    bank_size=len(theta), training=len(trainer.train_indices), validation=len(trainer.val_indices),
                    validation_times=5, training_loss_ema=trainer.summary["training_loss"],
                    validation_loss_ema=losses, draws=DRAWS, observation=0, sample_units="radians",
                    sampling_seed=SEED+1, ode_atol=TOL, ode_rtol=TOL, box_prior_rejection=True)
    (OUT / "fit.json").write_text(json.dumps(settings, indent=2) + "\n")
    posterior = trainer.build_posterior(net, sample_with="ode", posterior_parameters=
        VectorFieldPosteriorParameters(neural_ode_kwargs={"atol": TOL, "rtol": TOL}))
    torch.manual_seed(SEED+1)
    with torch.no_grad():
        samples = posterior.sample((DRAWS,), x=torch.zeros(1,device="cuda"), max_sampling_batch_size=4096)
    assert samples.shape == (DRAWS,2) and torch.isfinite(samples).all() and (samples.abs()<=1).all()
    np.save(OUT / "samples.npy", samples.cpu().numpy() * np.pi)


if __name__ == "__main__":
    main()
