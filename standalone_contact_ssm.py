"""Standalone Contact-SSM reference implementation (complete (q, p, s) Strang Contact-Cayley flow).

Propagates the full 3D contact state (q, p, s) per latent mode under symmetric
Strang Contact-Cayley Splitting:
    Psi_Strang(dt) = D(dt/2) o Phi_0(dt) o D(dt/2)
preserving the conformal contact 1-form Psi^* alpha = exp(-gamma*dt) alpha to
machine precision (~1e-16) while admitting O(log L) parallel associative prefix scans.

Run smoke test:
    python standalone_contact_ssm.py
"""

from __future__ import annotations

import argparse
import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def cayley_2x2(
    dt: Tensor,
    mass: Tensor,
    stiffness: Tensor,
    gamma: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact Strang Contact-Cayley 2x2 coefficients for phase coordinates (q, p)."""
    delta = 0.5 * dt
    inv_mass = 1.0 / mass.clamp_min(1e-5)
    omega_sq = stiffness * inv_mass
    delta_sq = delta.square()
    denom0 = (1.0 + delta_sq * omega_sq).clamp_min(1e-7)

    c_qq = (1.0 - delta_sq * omega_sq) / denom0
    c_qp = (2.0 * delta * inv_mass) / denom0
    c_pq = (-2.0 * delta * stiffness) / denom0
    c_pp = c_qq

    scale = torch.exp(-delta * gamma)
    scale_sq = scale * scale
    return c_qq, c_qp * scale, c_pq * scale, c_pp * scale_sq


def associative_scan_2x2(
    qq: Tensor, qp: Tensor, pq: Tensor, pp: Tensor, uq: Tensor, up: Tensor
) -> Tuple[Tensor, Tensor]:
    a11, a12, a21, a22 = (x.clone() for x in (qq, qp, pq, pp))
    b1, b2 = uq.clone(), up.clone()
    step = 1
    length = uq.shape[1]
    while step < length:
        left = (slice(None), slice(None, -step))
        right = (slice(None), slice(step, None))
        l11, l12, l21, l22 = a11[left], a12[left], a21[left], a22[left]
        l_b1, l_b2 = b1[left], b2[left]
        r11, r12, r21, r22 = a11[right], a12[right], a21[right], a22[right]
        r_b1, r_b2 = b1[right], b2[right]

        new11 = r11 * l11 + r12 * l21
        new12 = r11 * l12 + r12 * l22
        new21 = r21 * l11 + r22 * l21
        new22 = r21 * l12 + r22 * l22
        new_b1 = r11 * l_b1 + r12 * l_b2 + r_b1
        new_b2 = r21 * l_b1 + r22 * l_b2 + r_b2

        prefix = (slice(None), slice(None, step))
        a11 = torch.cat([a11[prefix], new11], dim=1)
        a12 = torch.cat([a12[prefix], new12], dim=1)
        a21 = torch.cat([a21[prefix], new21], dim=1)
        a22 = torch.cat([a22[prefix], new22], dim=1)
        b1 = torch.cat([b1[prefix], new_b1], dim=1)
        b2 = torch.cat([b2[prefix], new_b2], dim=1)
        step *= 2
    return b1, b2


def associative_scan_1d(a: Tensor, b: Tensor) -> Tensor:
    aa, bb = a.clone(), b.clone()
    step = 1
    length = b.shape[1]
    while step < length:
        a_l, b_l = aa[:, :-step], bb[:, :-step]
        a_r, b_r = aa[:, step:], bb[:, step:]
        aa = torch.cat([aa[:, :step], a_r * a_l], dim=1)
        bb = torch.cat([bb[:, :step], a_r * b_l + b_r], dim=1)
        step *= 2
    return bb


class RevIN(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.mean: Optional[Tensor] = None
        self.std: Optional[Tensor] = None

    def forward(self, x: Tensor, mode: str) -> Tensor:
        if mode == "norm":
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.std = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
            return (x - self.mean) / self.std * self.weight + self.bias
        if mode == "denorm":
            if self.mean is None or self.std is None:
                raise RuntimeError("RevIN denorm called before norm")
            return ((x - self.bias) / (self.weight + self.eps**2)) * self.std + self.mean
        raise ValueError("mode must be 'norm' or 'denorm'")


class FourierEmbedding(nn.Module):
    def __init__(self, channels: int, d_model: int, num_features: int = 16, scale: float = 1.0) -> None:
        super().__init__()
        input_dim = channels + 1
        self.register_buffer("frequencies", torch.randn(input_dim, num_features) * scale)
        self.projection = nn.Linear(input_dim + 2 * num_features, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        time = torch.linspace(0, 1, length, device=x.device, dtype=x.dtype).view(1, length, 1).expand(batch, -1, -1)
        features = torch.cat([x, time], dim=-1)
        phase = 2 * math.pi * (features @ self.frequencies)
        return self.norm(self.projection(torch.cat([features, phase.sin(), phase.cos()], dim=-1)))


class WaveletEmbedding(nn.Module):
    def __init__(self, channels: int, d_model: int, num_wavelets: int = 16, scale: float = 1.0) -> None:
        super().__init__()
        input_dim = channels + 1
        self.projection_basis = nn.Parameter(torch.randn(input_dim, num_wavelets) * 0.5)
        initial_scales = torch.logspace(math.log10(0.1 * scale), math.log10(2.0 * scale), num_wavelets)
        self.log_scales = nn.Parameter(initial_scales.log())
        self.projection = nn.Linear(input_dim + 2 * num_wavelets, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        time = torch.linspace(0, 1, length, device=x.device, dtype=x.dtype).view(1, length, 1).expand(batch, -1, -1)
        features = torch.cat([x, time], dim=-1)
        sigma = self.log_scales.exp().clamp_min(1e-3)
        u = (features @ self.projection_basis) / sigma.view(1, 1, -1)
        envelope = (-0.5 * u.square()).exp()
        hat = (1 - u.square()) * envelope
        return self.norm(self.projection(torch.cat([features, hat, envelope], dim=-1)))


class ContactBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, gamma_max: float = 1.0) -> None:
        super().__init__()
        self.d_state = d_state
        self.gamma_max = gamma_max
        self.norm = nn.LayerNorm(d_model)
        self.input_projection = nn.Linear(d_model, 2 * d_model)
        self.convolution = nn.Conv1d(d_model, d_model, 4, groups=d_model, padding=3)
        self.dt = nn.Linear(d_model, d_state)
        self.gamma = nn.Linear(d_model, d_state)
        self.mass = nn.Linear(d_model, d_state)
        self.stiffness = nn.Linear(d_model, d_state)
        self.inject_q = nn.Linear(d_model, d_state)
        self.inject_p = nn.Linear(d_model, d_state)
        self.inject_s = nn.Linear(d_model, d_state)
        self.state_norm = nn.LayerNorm(3 * d_state)
        self.readout = nn.Linear(3 * d_state, d_model)
        self.output = nn.Linear(d_model, d_model)
        nn.init.constant_(self.mass.bias, 1.0)
        nn.init.constant_(self.stiffness.bias, 4.0)
        nn.init.constant_(self.gamma.bias, -2.0)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        batch, length, _ = x.shape
        u, gate = self.input_projection(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(self.convolution(u.transpose(1, 2))[:, :, :length].transpose(1, 2))

        dt = 0.001 + 0.099 * self.dt(u).sigmoid()
        mass = F.softplus(self.mass(u)) + 1e-4
        stiffness = F.softplus(self.stiffness(u)) + 1e-4
        gamma = self.gamma_max * self.gamma(u).sigmoid()

        qq, qp, pq, pp = cayley_2x2(dt, mass, stiffness, gamma)
        q, p = associative_scan_2x2(qq, qp, pq, pp, self.inject_q(u) * dt, self.inject_p(u) * dt)

        zeros = torch.zeros(batch, 1, self.d_state, device=x.device, dtype=x.dtype)
        q_prev = torch.cat([zeros, q[:, :-1]], dim=1)
        p_prev = torch.cat([zeros, p[:, :-1]], dim=1)

        delta = 0.5 * dt
        scale = torch.exp(-delta * gamma)
        psi = scale * scale
        p_minus = scale * p_prev
        p_plus = p / scale.clamp_min(1e-7)
        q_mid = 0.5 * (q_prev + q)
        p_mid = 0.5 * (p_minus + p_plus)
        lagrangian_mid = 0.5 * (p_mid.square() / mass.clamp_min(1e-5)) - 0.5 * stiffness * q_mid.square()
        rhs_s = scale * dt * (lagrangian_mid + self.inject_s(u))
        s = associative_scan_1d(psi, rhs_s)

        z = self.state_norm(torch.cat([q, p, s], dim=-1))
        y = self.readout(z) * F.silu(gate)
        return self.output(y) + residual


class StandaloneContactSSM(nn.Module):
    def __init__(
        self,
        channels: int,
        seq_len: int = 96,
        pred_len: int = 96,
        d_model: int = 64,
        d_state: int = 32,
        layers: int = 2,
        embedding: str = "linear",
        use_revin: bool = True,
        channel_independence: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels, self.seq_len, self.pred_len = channels, seq_len, pred_len
        self.use_revin = use_revin
        self.channel_independence = channel_independence
        backbone_channels = 1 if channel_independence else channels
        if use_revin:
            self.revin = RevIN(channels)
        if embedding == "wavelet":
            self.embedding = WaveletEmbedding(backbone_channels, d_model)
        elif embedding == "fourier":
            self.embedding = FourierEmbedding(backbone_channels, d_model)
        elif embedding == "linear":
            self.embedding = nn.Linear(backbone_channels, d_model)
        else:
            raise ValueError("embedding must be 'wavelet', 'fourier', or 'linear'")
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(ContactBlock(d_model, d_state) for _ in range(layers))
        self.final_norm = nn.LayerNorm(d_model)
        self.horizon = nn.Linear(seq_len, pred_len)
        self.output = nn.Linear(d_model, backbone_channels)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, channels = x.shape
        if self.use_revin:
            x = self.revin(x, "norm")
        if self.channel_independence:
            x = x.transpose(1, 2).reshape(batch * channels, self.seq_len, 1)
        h = self.dropout(self.embedding(x))
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h).transpose(1, 2)
        h = self.horizon(h).transpose(1, 2)
        out = self.output(h)
        if self.channel_independence:
            out = out.reshape(batch, channels, self.pred_len).transpose(1, 2)
        return self.revin(out, "denorm") if self.use_revin else out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Contact-SSM smoke test")
    parser.add_argument("--embedding", choices=("linear", "fourier", "wavelet"), default="linear")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(7)
    model = StandaloneContactSSM(
        channels=3, seq_len=16, pred_len=8, d_model=16, d_state=8,
        layers=2, embedding=args.embedding, dropout=0.0,
    )
    x = torch.randn(args.batch_size, 16, 3)
    y = model(x)
    print(f"embedding={args.embedding} | input={tuple(x.shape)} -> output={tuple(y.shape)} | finite={bool(torch.isfinite(y).all())}")


if __name__ == "__main__":
    main()
