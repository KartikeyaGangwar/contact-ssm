import math
import torch
import torch.nn as nn
from typing import Optional


class MultiScaleFourierEmbedding(nn.Module):
    """Multi-Scale Fourier Feature Embedding inspired by CPA-SHNN.

    Maps input variates and temporal coordinates to high-dimensional
    sinusoidal projections to eliminate spectral bias on high frequencies
    and chaotic singularities:
        gamma(x) = [x, sin(2 pi x B), cos(2 pi x B)]

    Args:
        c_in: Input channel / feature dimension
        d_model: Target embedding dimension
        num_fourier: Number of Fourier frequency basis vectors
        fourier_scale: Standard deviation of Gaussian frequency initialization
        learnable: Whether frequency matrix B is learnable
        include_time_index: Whether to concatenate normalized time coordinates
    """

    def __init__(
        self,
        c_in: int,
        d_model: int,
        num_fourier: int = 16,
        fourier_scale: float = 1.0,
        learnable: bool = False,
        include_time_index: bool = True,
    ):
        super().__init__()
        self.c_in = c_in
        self.d_model = d_model
        self.num_fourier = num_fourier
        self.include_time_index = include_time_index

        in_features = c_in + (1 if include_time_index else 0)

        # Random Gaussian frequency projection matrix B
        B_init = torch.randn(in_features, num_fourier) * fourier_scale
        if learnable:
            self.B = nn.Parameter(B_init)
        else:
            self.register_buffer("B", B_init)

        # Dimension after Fourier embedding: original features + 2 * num_fourier
        fourier_dim = in_features + 2 * num_fourier

        # Linear projection to target d_model
        self.proj = nn.Linear(fourier_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, L, C)

        Returns:
            Embedded tensor of shape (B, L, d_model)
        """
        B, L, C = x.shape

        if self.include_time_index:
            # Normalized temporal index: [0, 1]
            t = torch.linspace(0.0, 1.0, steps=L, device=x.device, dtype=x.dtype)
            t = t.view(1, L, 1).expand(B, L, 1)
            feat = torch.cat([x, t], dim=-1)  # (B, L, C + 1)
        else:
            feat = x

        # Fourier Projection: 2 pi * (feat @ B)
        proj = 2.0 * math.pi * torch.matmul(feat, self.B)  # (B, L, num_fourier)

        # Concatenate: [feat, sin(proj), cos(proj)]
        fourier_features = torch.cat([feat, torch.sin(proj), torch.cos(proj)], dim=-1)

        # Project to d_model + LayerNorm
        out = self.norm(self.proj(fourier_features))
        return out
