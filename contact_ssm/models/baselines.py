import torch
import torch.nn as nn
import torch.nn.functional as F

from contact_ssm.layers.revin import RevIN
from contact_ssm.ops.scan import parallel_associative_scan_1d, parallel_associative_scan_2x2


class MovingAvg(nn.Module):
    """Moving average block to highlight the trend component."""

    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be positive")
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left_pad = (self.kernel_size - 1) // 2
        right_pad = self.kernel_size - 1 - left_pad
        front = x[:, 0:1, :].repeat(1, left_pad, 1)
        end = x[:, -1:, :].repeat(1, right_pad, 1)
        x = torch.cat([front, x, end], dim=1)
        x = x.permute(0, 2, 1)
        x = self.avg(x)
        return x.permute(0, 2, 1)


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
    """DLinear Baseline (Zeng et al., AAAI 2023)."""

    def __init__(self, c_in: int, seq_len: int = 96, pred_len: int = 96, moving_avg: int = 25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_in = c_in

        self.decompsition = SeriesDecomp(moving_avg)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_output = self.linear_seasonal(seasonal_init.permute(0, 2, 1))
        trend_output = self.linear_trend(trend_init.permute(0, 2, 1))
        return (seasonal_output + trend_output).permute(0, 2, 1)


class DissipativeSSMBlock(nn.Module):
    """Genuine Diagonal Contractive State-Space Block (S4D/Selective Decay style).

    Latent recurrence across time t:
        h_{t} = exp(-dt_t * lambda_t) * h_{t-1} + B_t x_t,  lambda_t > 0
    Executed via parallel 1D associative prefix scan across sequence length L,
    sharing the exact same backbone normalization, causal conv1d, and gating
    structure as ContactSSMBlock so architectural differences isolate the
    geometric state-space operator cleanly.
    """

    def __init__(self, d_model: int, d_state: int = 64, d_conv: int = 4, dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_min = dt_min
        self.dt_max = dt_max

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=d_conv, groups=d_model, padding=d_conv - 1)

        self.dt_proj = nn.Linear(d_model, d_state)
        self.b_proj = nn.Linear(d_model, d_state)
        # Strictly negative real eigenvalues: A_diag = -exp(A_log)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, float(d_state), d_state)))

        self.out_readout = nn.Linear(d_state, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        residual = x
        u, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[:, :, :L].transpose(1, 2))

        dt = self.dt_min + (self.dt_max - self.dt_min) * torch.sigmoid(self.dt_proj(u))
        decay = torch.exp(-dt * torch.exp(self.A_log).view(1, 1, -1))
        b_in = self.b_proj(u) * dt

        h_seq = parallel_associative_scan_1d(decay, b_in)
        y = self.out_readout(h_seq) * F.silu(gate)
        return self.out_proj(y) + residual


class StandardSSM(nn.Module):
    """Dissipative Diagonal State-Space Forecaster (matched RevIN + CI + temporal scan)."""

    def __init__(
        self,
        c_in: int,
        seq_len: int = 96,
        pred_len: int = 96,
        d_model: int = 64,
        d_state: int = 64,
        n_layers: int = 2,
        use_revin: bool = True,
        channel_independence: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.use_revin = use_revin
        self.channel_independence = channel_independence

        if use_revin:
            self.revin = RevIN(num_features=c_in, affine=True)

        backbone_c_in = 1 if channel_independence else c_in
        self.in_proj = nn.Linear(backbone_c_in, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            DissipativeSSMBlock(d_model=d_model, d_state=d_state) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(seq_len, pred_len), nn.Dropout(dropout))
        self.out_proj = nn.Linear(d_model, backbone_c_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        if self.use_revin:
            x = self.revin(x, mode="norm")
        x_in = x.permute(0, 2, 1).reshape(B * C, L, 1) if self.channel_independence else x

        h = self.dropout(self.in_proj(x_in))
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        h_pred = self.head(h.transpose(1, 2)).transpose(1, 2)
        out = self.out_proj(h_pred)

        if self.channel_independence:
            out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        if self.use_revin:
            out = self.revin(out, mode="denorm")
        return out


class ForwardEulerBlock(nn.Module):
    """Non-symplectic Forward Euler discretization ablation block on (q, p)."""

    def __init__(self, d_model: int, d_state: int = 32, d_conv: int = 4, dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=d_conv, groups=d_model, padding=d_conv - 1)
        self.dt_proj = nn.Linear(d_model, d_state)
        self.gamma_proj = nn.Linear(d_model, d_state)
        self.mass_proj = nn.Linear(d_model, d_state)
        self.stiff_proj = nn.Linear(d_model, d_state)
        self.b_q_proj = nn.Linear(d_model, d_state)
        self.b_p_proj = nn.Linear(d_model, d_state)
        self.readout = nn.Linear(2 * d_state, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dt_min = dt_min
        self.dt_max = dt_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        residual = x
        u, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[:, :, :L].transpose(1, 2))

        dt = self.dt_min + (self.dt_max - self.dt_min) * torch.sigmoid(self.dt_proj(u))
        mass = F.softplus(self.mass_proj(u)) + 1e-4
        stiffness = F.softplus(self.stiff_proj(u)) + 1e-4
        gamma = 1.0 * torch.sigmoid(self.gamma_proj(u))

        ones = torch.ones_like(dt)
        phi_qq = ones
        phi_qp = dt / mass
        phi_pq = -dt * stiffness
        phi_pp = ones - dt * gamma

        q_seq, p_seq = parallel_associative_scan_2x2(
            phi_qq, phi_qp, phi_pq, phi_pp, self.b_q_proj(u) * dt, self.b_p_proj(u) * dt
        )
        y = self.readout(torch.cat([q_seq, p_seq], dim=-1)) * F.silu(gate)
        return self.out_proj(y) + residual


class ForwardEulerSSM(nn.Module):
    """Non-symplectic Forward Euler State-Space Forecaster for discretization ablation."""

    def __init__(
        self,
        c_in: int,
        seq_len: int = 96,
        pred_len: int = 96,
        d_model: int = 64,
        d_state: int = 32,
        n_layers: int = 2,
        use_revin: bool = True,
        channel_independence: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.use_revin = use_revin
        self.channel_independence = channel_independence

        if use_revin:
            self.revin = RevIN(num_features=c_in, affine=True)

        backbone_c_in = 1 if channel_independence else c_in
        self.in_proj = nn.Linear(backbone_c_in, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            ForwardEulerBlock(d_model=d_model, d_state=d_state) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(seq_len, pred_len), nn.Dropout(dropout))
        self.out_proj = nn.Linear(d_model, backbone_c_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        if self.use_revin:
            x = self.revin(x, mode="norm")
        x_in = x.permute(0, 2, 1).reshape(B * C, L, 1) if self.channel_independence else x

        h = self.dropout(self.in_proj(x_in))
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        h_pred = self.head(h.transpose(1, 2)).transpose(1, 2)
        out = self.out_proj(h_pred)

        if self.channel_independence:
            out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        if self.use_revin:
            out = self.revin(out, mode="denorm")
        return out
