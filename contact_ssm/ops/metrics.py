"""Wasserstein-1 Optimal Transport & Phase-Space Distribution Metrics.

Statistical Metrics and Distribution Distance Operators for Dynamical Sequence Evaluation.
Used to evaluate long-horizon chaotic rollouts where point MSE is uninformative
due to positive Lyapunov exponents (the butterfly effect), but the underlying
attractor measure (distribution in phase space) must be preserved.
"""

import torch
import numpy as np
from scipy import stats
from typing import Dict, Any, Tuple


def wasserstein_1d(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact 1-Wasserstein distance between two 1D empirical distributions on GPU.

    Computes the exact empirical 1-Wasserstein distance, including when
    the two samples have different sizes.
    """
    if u.ndim != 1 or v.ndim != 1:
        raise ValueError("Expected 1D tensors")
    if u.numel() == 0 or v.numel() == 0:
        raise ValueError("Wasserstein distance requires non-empty samples")
    u_sorted = torch.sort(u).values
    v_sorted = torch.sort(v).values
    support = torch.sort(torch.cat([u_sorted, v_sorted])).values
    widths = support[1:] - support[:-1]
    u_cdf = torch.searchsorted(u_sorted, support[:-1], right=True) / u_sorted.numel()
    v_cdf = torch.searchsorted(v_sorted, support[:-1], right=True) / v_sorted.numel()
    return torch.sum(torch.abs(u_cdf - v_cdf) * widths)


def marginal_wasserstein_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compute mean 1-Wasserstein distance across all multivariate channels.

    Args:
        pred: (N_samples, D_channels) or (B, L, D) flattened
        target: (N_samples, D_channels) or (B, L, D) flattened

    Returns:
        Scalar tensor with average W_1 distance across all D coordinates.
    """
    pred_flat = pred.reshape(-1, pred.shape[-1])
    target_flat = target.reshape(-1, target.shape[-1])
    D = pred_flat.shape[-1]
    if target_flat.shape[-1] != D:
        raise ValueError("pred and target must have the same number of channels")

    w1_vals = []
    for d in range(D):
        w1_d = wasserstein_1d(pred_flat[:, d], target_flat[:, d])
        w1_vals.append(w1_d)

    return torch.stack(w1_vals).mean()


def sliced_wasserstein_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_projections: int = 128,
) -> torch.Tensor:
    """Sliced Wasserstein Distance (SWD) in D-dimensional phase space.

    Projects high-dimensional distributions onto random unit vectors
    on S^(D-1) and averages the exact 1D Wasserstein distances.
    Runs entirely on GPU via matrix multiplication and sorting.

    Args:
        pred: (N, D)
        target: (N, D)
        num_projections: Number of random slicing directions

    Returns:
        Scalar SWD tensor
    """
    pred_flat = pred.reshape(-1, pred.shape[-1])
    target_flat = target.reshape(-1, target.shape[-1])
    D = pred_flat.shape[-1]
    if target_flat.shape[-1] != D:
        raise ValueError("pred and target must have the same number of channels")
    device = pred.device
    dtype = pred.dtype

    # Sample random directions uniformly on S^(D-1)
    thetas = torch.randn(num_projections, D, device=device, dtype=dtype)
    thetas = thetas / torch.norm(thetas, p=2, dim=-1, keepdim=True)

    # Project samples: (N, num_projections)
    pred_proj = torch.matmul(pred_flat, thetas.T)
    target_proj = torch.matmul(target_flat, thetas.T)

    # Use the exact 1D empirical distance for each projection. This avoids
    # silently discarding samples when the two distributions have different sizes.
    distances = [
        wasserstein_1d(pred_proj[:, i], target_proj[:, i])
        for i in range(num_projections)
    ]
    return torch.stack(distances).mean()


def compute_attractor_diagnostics(
    pred_samples: np.ndarray,
    true_samples: np.ndarray,
) -> Dict[str, Any]:
    """Rigorous statistical diagnostic suite matching TwoChainAnalysis.

    Args:
        pred_samples: (N, D) numpy array
        true_samples: (N, D) numpy array

    Returns:
        Dict with W1 distance, Kolmogorov-Smirnov test statistic, and p-value.
    """
    pred_flat = pred_samples.reshape(-1, pred_samples.shape[-1])
    true_flat = true_samples.reshape(-1, true_samples.shape[-1])
    D = pred_flat.shape[-1]

    channel_stats = []
    for d in range(D):
        u = pred_flat[:, d]
        v = true_flat[:, d]
        w1 = stats.wasserstein_distance(u, v)
        ks_stat, ks_pval = stats.ks_2samp(u, v)
        channel_stats.append({
            "channel": d,
            "w1": float(w1),
            "ks_stat": float(ks_stat),
            "ks_pval": float(ks_pval),
        })

    mean_w1 = float(np.mean([s["w1"] for s in channel_stats]))
    mean_ks = float(np.mean([s["ks_stat"] for s in channel_stats]))

    return {
        "mean_w1_attractor_distance": mean_w1,
        "mean_ks_statistic": mean_ks,
        "per_channel": channel_stats,
    }
