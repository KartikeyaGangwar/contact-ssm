import torch
import torch.nn as nn
from typing import Optional


class RevIN(nn.Module):
    """Reversible Instance Normalization (Kim et al., ICLR 2022).

    Normalizes each time series instance to zero-mean and unit variance,
    then denormalizes the model's future forecast using the saved statistics.
    Crucial for mitigating distribution shift and non-stationarity.

    Args:
        num_features: Number of variates / channels C
        eps: Small epsilon to prevent division by zero
        affine: Whether to learn per-channel affine parameters (gamma, beta)
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor:
               - In 'norm' mode: shape (B, L, C)
               - In 'denorm' mode: shape (B, H, C)
            mode: 'norm' or 'denorm'
        """
        if mode == "norm":
            return self._normalize(x)
        elif mode == "denorm":
            return self._denormalize(x)
        else:
            raise NotImplementedError(f"Mode {mode} not recognized. Use 'norm' or 'denorm'.")

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        self.mean = torch.mean(x, dim=1, keepdim=True).detach()  # (B, 1, C)
        self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()  # (B, 1, C)

        x_norm = (x - self.mean) / self.stdev
        if self.affine:
            x_norm = x_norm * self.affine_weight + self.affine_bias
        return x_norm

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, C)
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x_denorm = x * self.stdev + self.mean
        return x_denorm
