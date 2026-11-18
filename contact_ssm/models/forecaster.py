import torch
import torch.nn as nn
from typing import Optional

from contact_ssm.layers.contact_cell import ContactSSMBlock
from contact_ssm.layers.fourier_embedding import MultiScaleFourierEmbedding
from contact_ssm.layers.wavelet_embedding import MexicanHatWaveletEmbedding
from contact_ssm.layers.revin import RevIN


class ContactSSMForecaster(nn.Module):
    """Deep Geometric Contact-SSM Network for Long-Horizon Forecasting.

    Architecture:
    1. Reversible Instance Normalization (RevIN - ICLR 2022)
    2. Channel-Independence (CI - PatchTST paradigm)
    3. Multi-Scale Mexican Hat Wavelet Embedding (CP-HNN / Poisson Laplacian inspired)
    4. Deep Stack of N ContactSSMBlocks (each with O(L) parallel associative scan)
    5. Direct Multi-Horizon Linear Projection Head

    Args:
        c_in: Number of input channels / multivariate series
        seq_len: Historical lookback horizon L
        pred_len: Future prediction horizon H
        d_model: Latent channel dimension
        d_state: Number of latent contact-Hamiltonian modes per layer
        n_layers: Number of stacked ContactSSM blocks
        gamma_max: Upper bound on contact dissipation
        embedding_type: 'wavelet' (Mexican Hat), 'fourier', or 'linear'
        num_basis: Number of multi-scale basis functions (wavelets or fourier)
        basis_scale: Scale factor for basis initialization
        use_revin: Whether to use Reversible Instance Normalization
        channel_independence: Whether to process channels independently (CI)
        dropout: Dropout rate
    """

    def __init__(
        self,
        c_in: int,
        seq_len: int = 96,
        pred_len: int = 96,
        d_model: int = 64,
        d_state: int = 32,
        n_layers: int = 3,
        gamma_max: float = 1.0,
        embedding_type: str = "wavelet",
        use_fourier: bool = False,
        num_basis: int = 16,
        basis_scale: float = 1.0,
        fourier_scale: Optional[float] = None,
        use_revin: bool = True,
        channel_independence: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.use_revin = use_revin
        self.channel_independence = channel_independence

        # Handle backward compatibility: if use_fourier=True passed explicitly
        if use_fourier and embedding_type != "fourier":
            embedding_type = "fourier"
        self.embedding_type = embedding_type
        if fourier_scale is not None:
            basis_scale = fourier_scale

        # RevIN module
        if use_revin:
            self.revin = RevIN(num_features=c_in, affine=True)

        # Backbone input dimension: 1 if Channel-Independent, else c_in
        backbone_c_in = 1 if channel_independence else c_in

        # Feature embedding selection
        if embedding_type == "wavelet":
            self.enc_embedding = MexicanHatWaveletEmbedding(
                c_in=backbone_c_in,
                d_model=d_model,
                num_wavelets=num_basis,
                wavelet_scale=basis_scale,
                learnable=True,
                include_time_index=True,
            )
        elif embedding_type == "fourier":
            self.enc_embedding = MultiScaleFourierEmbedding(
                c_in=backbone_c_in,
                d_model=d_model,
                num_fourier=num_basis,
                fourier_scale=basis_scale,
                include_time_index=True,
            )
        else:
            self.enc_embedding = nn.Linear(backbone_c_in, d_model)

        self.dropout = nn.Dropout(dropout)

        # Stacked Contact-SSM layers
        self.layers = nn.ModuleList([
            ContactSSMBlock(
                d_model=d_model,
                d_state=d_state,
                gamma_max=gamma_max,
            )
            for _ in range(n_layers)
        ])

        # Final Normalization
        self.final_norm = nn.LayerNorm(d_model)

        # Multi-Horizon Projection Head: Maps lookback L -> prediction H
        self.head = nn.Sequential(
            nn.Linear(seq_len, pred_len),
            nn.Dropout(dropout),
        )

        # Output projection back to variate dimension
        self.out_proj = nn.Linear(d_model, backbone_c_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (Batch, seq_len, c_in)

        Returns:
            Forecasted tensor of shape (Batch, pred_len, c_in)
        """
        B, L, C = x.shape
        assert L == self.seq_len, f"Expected seq_len {self.seq_len}, got {L}"

        # 1. RevIN Normalization
        if self.use_revin:
            x = self.revin(x, mode="norm")

        # 2. Channel-Independence Reshape
        if self.channel_independence:
            # (B, L, C) -> (B * C, L, 1)
            x_in = x.permute(0, 2, 1).reshape(B * C, L, 1)
        else:
            x_in = x

        # 3. Fourier / Feature Embedding
        h = self.enc_embedding(x_in)  # (B * C or B, L, d_model)
        h = self.dropout(h)

        # 4. Stacked Contact-SSM Blocks
        for layer in self.layers:
            h = layer(h, use_parallel=True)

        h = self.final_norm(h)

        # 5. Temporal Projection: (N, d_model, L) -> (N, d_model, H)
        h_trans = h.transpose(1, 2)
        h_pred = self.head(h_trans).transpose(1, 2)  # (N, pred_len, d_model)

        # 6. Variate Projection
        out = self.out_proj(h_pred)  # (N, pred_len, backbone_c_in)

        # 7. Channel-Independence Reconstruct
        if self.channel_independence:
            # (B * C, pred_len, 1) -> (B, C, pred_len) -> (B, pred_len, C)
            out = out.view(B, C, self.pred_len).permute(0, 2, 1)

        # 8. RevIN Denormalization
        if self.use_revin:
            out = self.revin(out, mode="denorm")

        return out
