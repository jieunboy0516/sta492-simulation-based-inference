"""Train one arm of the paired FMPE width comparison on CUDA with sbi 0.25.0."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sbi.inference.posteriors.vector_field_posterior import VectorFieldPosterior
from sbi.neural_nets import posterior_flow_nn
from sbi.utils import BoxUniform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cosine_data import DATA_SEED, training_data

EPOCHS = 550
BATCH = 1024
LAYERS = 4
TIME_FEATURES = 16
INITIAL_LR = .001
FINAL_LR = .00008
SPLIT_SEED = 4107
INIT_SEED = 4107
TRAIN_SEED = 715
VALIDATION_SEED = 9325
SAMPLE_SEED = 4108
DRAWS = 100_000


@torch.no_grad()
def held_out_loss(model, theta, x):
    # Every checkpoint and both widths get the same times and Gaussian noise.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(VALIDATION_SEED)
        total = torch.zeros((), device="cuda")
        times = torch.linspace(.05, .95, 6, device="cuda")
        for t in times:
            for z, y in zip(theta.split(BATCH), x.split(BATCH)):
                total += model.loss(z, y, times=t.expand(len(z))).sum()
        return total.item() / (len(times) * len(theta))


def train(width):
    out = HERE / str(width)
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    theta, x = training_data()
    order = torch.randperm(len(theta), generator=torch.Generator().manual_seed(SPLIT_SEED))
    split = int(0.9 * len(order))
    train_ids, val_ids = order[:split], order[split:]
    train_theta, train_x = theta[train_ids].cuda(), x[train_ids].cuda()
    val_theta, val_x = theta[val_ids].cuda(), x[val_ids].cuda()

    torch.manual_seed(INIT_SEED)
    builder = posterior_flow_nn("mlp", hidden_features=width, num_layers=LAYERS,
                                t_embedding_dim=TIME_FEATURES, z_score_x=None)
    model = builder(theta[train_ids], x[train_ids]).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=FINAL_LR)
    # Width changes the number of initialization draws. Reseed before sampling batches.
    torch.manual_seed(TRAIN_SEED)
    best = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(len(train_ids), device="cuda")
        for ids in permutation.split(BATCH):
            loss = model.loss(train_theta[ids], train_x[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        scheduler.step()
        if epoch % 10:
            continue
        model.eval()
        val_loss = held_out_loss(model, val_theta, val_x)
        history.append([epoch, val_loss])
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), out / "weights.pt")
        print(epoch, val_loss, flush=True)
        settings = dict(width=width, layers=LAYERS, time_features=TIME_FEATURES,
                        parameters=sum(p.numel() for p in model.parameters()), training=len(train_ids),
                        validation=len(val_ids), epochs=epoch, selected_epoch=best_epoch,
                        held_out_loss=history, batch=BATCH, initial_lr=INITIAL_LR, final_lr=FINAL_LR,
                        schedule="cosine", planned_epochs=EPOCHS, gradient_clip=5., data_seed=DATA_SEED,
                        split_seed=SPLIT_SEED, init_seed=INIT_SEED, train_seed=TRAIN_SEED,
                        validation_seed=VALIDATION_SEED, sample_seed=SAMPLE_SEED, posterior_draws=DRAWS,
                        held_out_indices_sha256=hashlib.sha256(val_ids.numpy().tobytes()).hexdigest(),
                        device=torch.cuda.get_device_name(), sbi=version("sbi"), torch=torch.__version__)
        (out / "fit.json").write_text(json.dumps(settings, indent=2) + "\n")

    model.load_state_dict(torch.load(out / "weights.pt", weights_only=True))
    prior = BoxUniform(-torch.ones(2), torch.ones(2), device="cuda")
    posterior = VectorFieldPosterior(model.eval(), prior, device="cuda", sample_with="ode")
    torch.manual_seed(SAMPLE_SEED)
    with torch.no_grad():
        draws = posterior.sample((DRAWS,), x=torch.zeros(1, device="cuda"),
                                 max_sampling_batch_size=4096, show_progress_bars=False)
    assert draws.shape == (DRAWS, 2) and (draws.abs() <= 1).all()
    np.save(out / "samples.npy", (draws.cpu() * np.pi).numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, choices=(128, 256), required=True)
    train(parser.parse_args().width)
