"""Figure 13 FMPE network for raw observation maps."""
from torch import nn
from sbi.neural_nets import posterior_flow_nn


def fmpe(shape):
    encoder = nn.Sequential(nn.Unflatten(1, shape),
                            nn.Conv2d(shape[0], 12, 5, stride=3, padding=2), nn.SiLU(),
                            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.SiLU(),
                            nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(64, 24))
    return posterior_flow_nn(embedding_net=encoder, z_score_x=None,
                             hidden_features=128, num_layers=3, t_embedding_dim=16)
