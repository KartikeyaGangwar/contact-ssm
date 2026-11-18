import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAvg(nn.Module):
    """Moving average block to highlight the trend component."""

    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be positive")
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # padding on the both ends of time series
        left_pad = (self.kernel_size - 1) // 2
        right_pad = self.kernel_size - 1 - left_pad
        front = x[:, 0:1, :].repeat(1, left_pad, 1)
        end = x[:, -1:, :].repeat(1, right_pad, 1)
        x = torch.cat([front, x, end], dim=1)
        x = x.permute(0, 2, 1)
        x = self.avg(x)
        x = x.permute(0, 2, 1)
        return x


class SeriesDecomp(nn.Module):
    """Series decomposition block (Trend + Seasonal)."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x: torch.Tensor):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class DLinear(nn.Module):
    """DLinear Baseline (Zeng et al., AAAI 2023).

    Decomposes into trend and seasonal components and applies linear layers.
    Famous for outperforming vanilla Transformers on time series.
    """

    def __init__(self, c_in: int, seq_len: int = 96, pred_len: int = 96, moving_avg: int = 25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_in = c_in

        self.decompsition = SeriesDecomp(moving_avg)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)

        seasonal_output = self.linear_seasonal(seasonal_init)
        trend_output = self.linear_trend(trend_init)

        x = seasonal_output + trend_output
        return x.permute(0, 2, 1)


class StandardSSM(nn.Module):
    """Standard Diagonal Dissipative SSM (Mamba/S4 style without Contact Geometry).

    Latent recurrence:
        h_{t+1} = exp(-softplus(lambda)) * h_t + B x_t
    Strictly contractive (only exponential decay, no Hamiltonian phase preservation).
    """

    def __init__(
        self,
        c_in: int,
        seq_len: int = 96,
        pred_len: int = 96,
        d_model: int = 64,
        d_state: int = 64,
        n_layers: int = 3,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        self.in_proj = nn.Linear(c_in, d_model)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 2 * d_model),
                nn.SiLU(),
                nn.Linear(2 * d_model, d_model),
            )
            for _ in range(n_layers)
        ])

        # Dissipative decay parameters (strictly positive real decay)
        self.decay_params = nn.Parameter(torch.randn(n_layers, d_model) * 0.1 + 1.0)
        self.head = nn.Linear(seq_len, pred_len)
        self.out_proj = nn.Linear(d_model, c_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        h = self.in_proj(x)

        for l, layer in enumerate(self.layers):
            decay = torch.exp(-F.softplus(self.decay_params[l])).view(1, 1, -1)
            # Recurrent dissipative flow
            h_residual = h
            h = layer(h) * decay + h_residual

        h_pred = self.head(h.transpose(1, 2)).transpose(1, 2)
        return self.out_proj(h_pred)
