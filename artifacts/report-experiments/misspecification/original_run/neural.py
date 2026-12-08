"""Train the two SIR-only estimators and evaluate them on both outbreaks."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sbi.inference import FMPE, NPE
from sbi.inference.posteriors import DirectPosterior
from sbi.neural_nets import posterior_flow_nn, posterior_nn
from sbi.samplers.ode_solvers import build_neural_ode
from sbi.utils import BoxUniform
from torch import nn
from torch.utils.tensorboard import SummaryWriter


NPE_OPTIONS = {"num_transforms": 4, "num_bins": 8, "num_blocks": 1, "hidden_features": 48}
FMPE_OPTIONS = {"hidden_features": 128, "num_layers": 3, "t_embedding_dim": 16}
FIT_KEYS = (
    "training_simulations", "validation_simulations", "prior_draws", "bank_seed",
    "model_seed", "training_seed", "batch_size", "learning_rate", "epoch_limit",
    "patience", "fm_validation_times",
)


def training_protocol(settings):
    """Fields that must match the fit, independently of the evaluated outbreak."""
    return {
        "simulator": "cellular SIR with four edge-sharing neighbors and synchronous updates",
        "prior": "independent uniform transmission and recovery probabilities on [0,1]",
        "grid_side": settings["grid_side"],
        "initial_cluster_side": settings["initial_cluster_side"],
        "visits": settings["posterior"]["visits"],
        "fit": {k: settings["neural"][k] for k in FIT_KEYS},
        "architectures": {
            "npe": {"model": "nsf", "embedding": "flattened raw maps", **NPE_OPTIONS},
            "fmpe": {
                "embedding": "visits as channels; conv(12,5,3,2), SiLU, conv(16,3,2,1), "
                             "SiLU, adaptive average pool 2x2, linear 64 to 24",
                **FMPE_OPTIONS,
            },
        },
    }


def checkpoint_hashes(model_dir):
    return {f"{name}.pt": hashlib.sha256((model_dir / f"{name}.pt").read_bytes()).hexdigest()
            for name in ("npe", "fmpe")}


def unit_square_prior():
    return BoxUniform(low=torch.zeros(2), high=torch.ones(2))


def estimator_builder(method, map_shape):
    """Use the architectures fitted to raw binary visit maps in Figure 5."""
    if method == "npe":
        return posterior_nn(
            "nsf", embedding_net=nn.Identity(), z_score_x=None, **NPE_OPTIONS,
        )
    # FMPE treats visits as image channels; NPE receives the flattened maps.
    encoder = nn.Sequential(
        nn.Unflatten(1, map_shape),
        nn.Conv2d(map_shape[0], 12, 5, stride=3, padding=2), nn.SiLU(),
        nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.SiLU(),
        nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(64, 24),
    )
    return posterior_flow_nn(
        embedding_net=encoder, z_score_x=None, **FMPE_OPTIONS,
    )


def training_bank(settings):
    """Return the exact SIR training pairs, including every outbreak seed."""
    from trajectories import I, simulate

    fit = settings["neural"]
    count = fit["training_simulations"] + fit["validation_simulations"]
    if fit["prior_draws"] < count:
        raise ValueError("prior_draws must cover the training and validation simulations.")
    visits = settings["posterior"]["visits"]
    side = settings["grid_side"]
    rng = np.random.default_rng(fit["bank_seed"])
    # The study drew a larger prior bank before drawing outbreak seeds. Keep that
    # offset even though only its first 8,442 pairs are used for these networks.
    theta = rng.random((fit["prior_draws"], 2))[:count]
    seeds = rng.integers(0, 2**32, size=fit["prior_draws"])[:count]
    maps = np.empty((count, len(visits), side, side), dtype=bool)
    for i, (parameters, seed) in enumerate(zip(theta, seeds, strict=True)):
        history = simulate(
            parameters, seed=int(seed), side=side,
            cluster_side=settings["initial_cluster_side"], horizon=max(visits),
            delay=0, initially_symptomatic=True,
        )
        maps[i] = history[visits] == I
    return theta, seeds, maps


def train(settings, model_dir):
    """Generate the SIR bank and save the best validation checkpoint for each fit."""
    fit = settings["neural"]
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    theta, seeds, maps = training_bank(settings)
    np.savez_compressed(
        model_dir / "training-bank.npz", theta=theta, seeds=seeds,
        map_shape=maps.shape[1:], visits=settings["posterior"]["visits"],
        maps=np.packbits(maps.reshape(len(theta), -1), axis=1),
    )
    parameters = torch.tensor(theta, dtype=torch.float32)
    observations = torch.tensor(maps.reshape(len(theta), -1), dtype=torch.float32)
    for method in ("npe", "fmpe"):
        torch.manual_seed(fit["model_seed"])
        builder = estimator_builder(method, maps.shape[1:])
        with TemporaryDirectory() as logs, SummaryWriter(logs) as writer:
            options = dict(prior=unit_square_prior(), show_progress_bars=False, summary_writer=writer)
            if method == "npe":
                trainer = NPE(density_estimator=builder, **options)
                validation_options = {}
            else:
                trainer = FMPE(vf_estimator=builder, **options)
                validation_options = {"validation_times": fit["fm_validation_times"]}
            trainer.append_simulations(parameters, observations)
            torch.manual_seed(fit["training_seed"])
            net = trainer.train(
                training_batch_size=fit["batch_size"],
                # sbi 0.25 starts at epoch zero and includes max_num_epochs.
                max_num_epochs=fit["epoch_limit"] - 1,
                stop_after_epochs=fit["patience"], learning_rate=fit["learning_rate"],
                validation_fraction=fit["validation_simulations"] / len(theta),
                **validation_options,
            )
        if (len(trainer.train_indices), len(trainer.val_indices)) != (
                fit["training_simulations"], fit["validation_simulations"]):
            raise RuntimeError("sbi's train/validation split differs from the requested counts.")
        net.load_state_dict(trainer._best_model_state_dict)
        torch.save(net.state_dict(), model_dir / f"{method}.pt")
        training = trainer.summary["training_loss"]
        validation = trainer.summary["validation_loss"]
        with (model_dir / f"{method}-loss.csv").open("w", newline="") as file:
            output = csv.writer(file)
            output.writerow(["epoch", "training_loss", "validation_loss"])
            for epoch, (loss, val_loss) in enumerate(zip(training, validation, strict=True), 1):
                output.writerow([epoch, loss, val_loss])
        print(f"{method.upper()}: {len(validation)} epochs, best validation loss {min(validation):.8g}",
              flush=True)
    manifest = {"training": training_protocol(settings), "sha256": checkpoint_hashes(model_dir)}
    (model_dir / "checkpoints.json").write_text(json.dumps(manifest, indent=2) + "\n")


def evaluate(settings, observations, model_dir):
    """Return normalized densities; rows are recovery and columns transmission."""
    fit = settings["neural"]
    side = settings["posterior"]["grid_size"]
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "checkpoints.json").read_text())
    if manifest["training"] != training_protocol(settings):
        raise ValueError("The neural training protocol differs from these checkpoints. "
                         "Refit the networks using the requested settings.")
    if manifest["sha256"] != checkpoint_hashes(model_dir):
        raise ValueError(f"Checkpoint checksum mismatch in {model_dir}.")
    map_shape = (len(settings["posterior"]["visits"]), settings["grid_side"], settings["grid_side"])
    if any(maps.shape != map_shape for maps in observations.values()):
        raise ValueError(f"Expected visit maps with shape {map_shape}.")
    torch.set_num_threads(1)
    axis = (torch.arange(side) + 0.5) / side
    points = torch.cartesian_prod(axis, axis)[:, None, :]
    # sbi's builders infer tensor shapes and install normalizers from an example.
    # Loading the state dict replaces those normalizers with their fitted values.
    example_parameters = torch.tensor([[0.2, 0.3], [0.7, 0.8]])
    example_maps = torch.zeros(2, int(np.prod(map_shape)))
    grids = {}
    for method in ("npe", "fmpe"):
        net = estimator_builder(method, map_shape)(example_parameters, example_maps)
        net.load_state_dict(torch.load(Path(model_dir) / f"{method}.pt",
                                       map_location="cpu", weights_only=True))
        net.eval()
        if method == "npe":
            posterior = DirectPosterior(net, unit_square_prior())
        else:
            flow = build_neural_ode(net.ode_fn, net.net, net.mean_base, net.std_base,
                                    exact=True, atol=fit["ode_atol"], rtol=fit["ode_rtol"])
        with torch.no_grad():
            for name, maps in observations.items():
                condition = torch.tensor(maps.reshape(1, -1), dtype=torch.float32)
                batches = points.split(fit["density_batch_size"])
                if method == "npe":
                    scores = [posterior.log_prob_batched(z, condition, norm_posterior=False)
                              for z in batches]
                else:
                    conditional_flow = flow(condition)
                    scores = [conditional_flow.log_prob(z) for z in batches]
                values = torch.cat(scores).reshape(side, side).T.double()
                mass = (values - values.logsumexp((0, 1))).exp()
                grids[f"{name}_{method}"] = mass.numpy() * side**2
    return grids
