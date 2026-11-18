import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple


def generate_lorenz96(
    num_steps: int = 20000,
    d: int = 10,
    f: float = 8.0,
    dt: float = 0.05,
    transient_steps: int = 2000,
) -> np.ndarray:
    """Generate chaotic trajectory from Lorenz-96 system using RK4.

    dX_i/dt = (X_{i+1} - X_{i-2}) * X_{i-1} - X_i + F (periodic boundary conditions)

    For F=8.0, this system exhibits rich spatiotemporal chaos and turbulence.

    Args:
        num_steps: Total trajectory steps to collect (after transient discard)
        d: Spatial dimension (number of variables)
        f: External forcing constant (F=8 is fully chaotic)
        dt: Integration step
        transient_steps: Steps to discard to reach chaotic attractor

    Returns:
        trajectory: (num_steps, d) float32 numpy array
    """
    total_steps = num_steps + transient_steps
    X = np.random.randn(d).astype(np.float64) * 0.1
    X[0] += f  # Perturb equilibrium

    def lorenz96_deriv(x: np.ndarray) -> np.ndarray:
        return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + f

    trajectory = np.empty((total_steps, d), dtype=np.float64)

    for i in range(total_steps):
        k1 = lorenz96_deriv(X)
        k2 = lorenz96_deriv(X + 0.5 * dt * k1)
        k3 = lorenz96_deriv(X + 0.5 * dt * k2)
        k4 = lorenz96_deriv(X + dt * k3)
        X = X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        trajectory[i] = X

    # Discard initial transient
    chaotic_data = trajectory[transient_steps:].astype(np.float32)
    return chaotic_data


class TimeSeriesWindowDataset(Dataset):
    """Sliding window dataset for sequence forecasting."""

    def __init__(self, data: np.ndarray, seq_len: int = 96, pred_len: int = 96):
        self.data = torch.from_numpy(data)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.total_len = len(data) - seq_len - pred_len + 1

    def __len__(self) -> int:
        return max(0, self.total_len)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return x, y


def get_lorenz96_loaders(
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
    d: int = 10,
    f: float = 8.0,
) -> Tuple[DataLoader, DataLoader, np.ndarray, np.ndarray]:
    """Generates train/val DataLoaders for Lorenz-96 chaos."""
    data = generate_lorenz96(num_steps=10000, d=d, f=f, dt=0.05)

    # Split before fitting normalization statistics so validation remains unseen.
    split = int(len(data) * 0.8)
    train_raw = data[:split]
    val_raw = data[split:]
    mean = train_raw.mean(axis=0, keepdims=True)
    std = train_raw.std(axis=0, keepdims=True) + 1e-6
    train_data = (train_raw - mean) / std
    val_data = (val_raw - mean) / std

    train_ds = TimeSeriesWindowDataset(train_data, seq_len=seq_len, pred_len=pred_len)
    val_ds = TimeSeriesWindowDataset(val_data, seq_len=seq_len, pred_len=pred_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, mean, std
