"""Continue npse_gpu/weights.pt on the original data split. Run python npse_continued/train.py."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sbi.inference import NPSE
from sbi.inference.posteriors.posterior_parameters import VectorFieldPosteriorParameters
from sbi.neural_nets import posterior_score_nn
from sbi.utils import BoxUniform
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cosine_data import training_data

START = 120
MAX = 580  # Last evaluated epoch of the reported run.
CHECK_INTERVAL = 10
RATE = 0.0003
BATCH = 1024
SEED_INITIALIZATION = 591
SEED_TRAINING = 2931
SEED_VALIDATION = 9834
DRAWS = 100000


def initialize(writer):
    # Replay the original seed and initialization through sbi's train/validation split.
    torch.manual_seed(SEED_INITIALIZATION)
    theta, x = training_data()
    prior = BoxUniform(-torch.ones(2), torch.ones(2), device="cuda")
    builder = posterior_score_nn("mlp", sde_type="ve", hidden_features=256,
                                 num_layers=4, layer_norm=False, z_score_x=None,
                                 z_score_theta=None, t_embedding_dim=16)
    trainer = NPSE(prior=prior, device="cuda", vf_estimator=builder, summary_writer=writer)
    trainer.append_simulations(theta, x)
    trainer.get_dataloaders(0, BATCH, 0.1, False)
    train, held = trainer.train_indices, trainer.val_indices
    model = builder(theta[train], x[train]).cuda()
    model.load_state_dict(torch.load(HERE.parent / "npse_gpu/weights.pt", weights_only=True))
    return trainer, model, theta[train].cuda(), x[train].cuda(), theta[held].cuda(), x[held].cuda()


@torch.no_grad()
def validation(model, theta, x):
    # Use the same five sbi validation times and identical noise for every checkpoint.
    model.eval()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(SEED_VALIDATION)
        total = torch.zeros((), device="cuda")
        times = torch.linspace(model.t_min+0.05, model.t_max-0.05, 5, device="cuda")
        for t in times:
            for z, y in zip(theta.split(2048), x.split(2048)):
                total += model.loss(z, y, times=t.expand(len(z))).sum()
        return total.item() / (len(theta)*len(times))


def train(model, theta, x, held_theta, held_x):
    torch.manual_seed(SEED_TRAINING)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=.4, patience=4, threshold=.0001, threshold_mode="rel", min_lr=1.92e-5)
    best = validation(model, held_theta, held_x)
    best_epoch = START
    history = [[START, best, RATE]]
    for epoch in range(START, MAX+1):
        if epoch > START:
            model.train()
            for ids in torch.randperm(len(theta), device="cuda").split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(theta[ids], x[ids]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
        if (epoch-START) % CHECK_INTERVAL:
            continue
        if epoch > START:
            score = validation(model, held_theta, held_x)
            history.append([epoch, score, optimizer.param_groups[0]["lr"]])
            scheduler.step(score)
            if score < best:
                best, best_epoch = score, epoch
        if epoch == best_epoch:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, HERE / "weights.tmp")
            (HERE / "weights.tmp").replace(HERE / "weights.pt")
        settings = dict(start_epoch=START, epoch=epoch, selected_epoch=best_epoch,
                        best_fixed_validation=best, learning_rate=RATE,
                        reset_optimizer="Adam state was not present in original checkpoint",
                        train_pairs=len(theta), validation_pairs=len(held_theta),
                        train_seed=SEED_TRAINING, validation_seed=SEED_VALIDATION,
                        batch=BATCH, history_epoch_validation_lr=history)
        (HERE / "fit.tmp").write_text(json.dumps(settings, indent=2)+"\n")
        (HERE / "fit.tmp").replace(HERE / "fit.json")
        print(epoch, best_epoch, history[-1], flush=True)
        if epoch-best_epoch >= 100:
            break


def sample(trainer, model):
    settings = json.loads((HERE / "fit.json").read_text())
    model.load_state_dict(torch.load(HERE / "weights.pt", weights_only=True))
    posterior = trainer.build_posterior(
        model.eval(), sample_with="ode", posterior_parameters=VectorFieldPosteriorParameters(
            neural_ode_kwargs={"atol": 1e-4, "rtol": 1e-4}))
    torch.manual_seed(592)
    with torch.no_grad():
        theta = posterior.sample((DRAWS,), x=torch.zeros(1, device="cuda"),
                                 max_sampling_batch_size=4096, show_progress_bars=False)
    assert theta.shape == (DRAWS, 2) and (theta.abs() <= 1).all()
    np.save(HERE / "samples.npy", theta.cpu().numpy() * np.pi)
    (HERE / "sample_epoch.txt").write_text(str(settings["selected_epoch"])+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    with TemporaryDirectory() as logs, SummaryWriter(logs) as writer:
        trainer, model, *data = initialize(writer)
        if not args.sample_only:
            train(model, *data)
        sample(trainer, model)
