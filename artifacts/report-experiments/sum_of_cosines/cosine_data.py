"""Chen et al., Example 1 and Appendix F.2. The public interface uses scaled coordinates."""
import numpy as np
import torch

SIMULATIONS = 131072
DATA_SEED = 492


def f(theta1, theta2):
    """Conditional mean in the paper's angular coordinates (radians)."""
    return np.cos(theta1 - theta2) + np.cos(2 * theta1 + theta2) + np.cos(3 * theta1 - 4 * theta2)


def training_data():
    """Independent joint draws, returned as (theta/pi, x/4) per Appendix F.2."""
    rng = np.random.default_rng(DATA_SEED)
    theta_scaled = rng.uniform(-1, 1, (SIMULATIONS, 2))
    x = f(*(np.pi * theta_scaled.T)) + rng.normal(size=SIMULATIONS)
    return torch.from_numpy(theta_scaled).float(), torch.from_numpy(x[:, None] / 4).float()
