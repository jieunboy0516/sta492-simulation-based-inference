"""Figure 13 NPE network for raw observation maps."""
from torch import nn
from sbi.neural_nets import posterior_nn


def npe():
    return posterior_nn("nsf", embedding_net=nn.Identity(), z_score_x=None,
                        num_transforms=4, num_bins=8, num_blocks=1, hidden_features=48)
