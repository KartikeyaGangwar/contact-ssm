import math
import torch
import torch.nn as nn
from typing import Optional


class MexicanHatWaveletEmbedding(nn.Module):
    """Multi-Scale Mexican Hat (Ricker) Wavelet Feature Embedding.

    Inspired by Kartikeya's Undergraduate Dissertation on CP-HNN:
        psi(u) = (1 - u^2 / sigma^2) * exp(-u^2 / (2 * sigma^2))

    Mathematically proportional to the negative Laplacian of a Gaussian (-nabla^2 G).
    Possesses compact time-frequency support, eliminating Gibbs-type ringing artifacts
    and non-local oscillations on sharp non-stationary shocks and regime shifts.

    Args:
        c_in: Number of input channels / variates
        d_model: Target latent embedding dimension
        num_wavelets: Number of multi-scale wavelet dilation basis functions
        wavelet_scale: Initial scale standard deviation
        learnable: Whether scales and projection matrices are learnable
        include_time_index: Whether to include normalized temporal index t in [0, 1]
    """

    def __init__(
        self,
        c_in: int,
        d_model: int,
        num_wavelets: int = 16,
        wavelet_scale: float = 1.0,
        learnable: bool = True,
        include_time_index: bool = True,
    ):
        super().__init__()
        self.c_in = c_in
        self.d_model = d_model
        self.num_wavelets = num_wavelets
        self.include_time_index = include_time_index

        in_features = c_in + (1 if include_time_index else 0)

        # Multi-scale projection matrix B
        B_init = torch.randn(in_features, num_wavelets) * 0.5
        # Multi-scale bandwidth parameter sigma across octaves (dyadic wavelet scales)
        # Logarithmically spaced scales from 0.1 to 2.0
        scales_init = torch.logspace(
            math.log10(0.1 * wavelet_scale),
            math.log10(2.0 * wavelet_scale),
            steps=num_wavelets,
        )

        if learnable:
            self.B = nn.Parameter(B_init)
            self.log_sigma = nn.Parameter(torch.log(scales_init))
        else:
            self.register_buffer("B", B_init)
            self.register_buffer("log_sigma", torch.log(scales_init))

        # Output feature dimension: original features + Mexican Hat + Gaussian envelope
        wavelet_features_dim = in_features + 2 * num_wavelets

        self.proj = nn.Linear(wavelet_features_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (Batch, Seq_Len, C)

        Returns:
            Embedded tensor of shape (Batch, Seq_Len, d_model)
        """
        B, L, C = x.shape

        if self.include_time_index:
            t = torch.linspace(0.0, 1.0, steps=L, device=x.device, dtype=x.dtype)
            t = t.view(1, L, 1).expand(B, L, 1)
            feat = torch.cat([x, t], dim=-1)  # (B, L, C + 1)
        else:
            feat = x

        # Scale parameter sigma: (num_wavelets,)
        sigma = torch.exp(self.log_sigma).clamp(min=1e-3)

        # Normalized coordinates: u = (feat @ B) / sigma
        u = torch.matmul(feat, self.B) / sigma.view(1, 1, -1)  # (B, L, num_wavelets)
        u_sq = u * u

        # 1. Mexican Hat (Ricker) Wavelet: (1 - u^2) * exp(-u^2 / 2)
        # Directly proportional to -nabla^2 Gaussian (Poisson differential operator)
        gauss_env = torch.exp(-0.5 * u_sq)
        mexican_hat = (1.0 - u_sq) * gauss_env

        # Concatenate: [feat, mexican_hat, gauss_env]
        wavelet_repr = torch.cat([feat, mexican_hat, gauss_env], dim=-1)

        # Project to d_model with LayerNorm
        out = self.norm(self.proj(wavelet_repr))
        return out
