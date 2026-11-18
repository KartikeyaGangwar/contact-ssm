"""Standalone Contact-SSM reference implementation.

This file intentionally keeps the complete readable path in one place:

    input -> normalization -> embedding -> contact blocks -> horizon head

The implemented neural state is the damped phase state (q, p).  The scalar
contact action coordinate s from the broader mathematical specification is
not propagated here.  Each latent mode uses

    dq/dt = p / m
    dp/dt = -k q - gamma p

and the implicit midpoint/Cayley discretization

    Phi = (I - dt A / 2)^(-1) (I + dt A / 2).

Run a small verified forward pass with:

    python standalone_contact_ssm.py

The file is deliberately dependency-light: PyTorch is the only required
runtime dependency.  It is suitable for reading, experimentation, and
copying into a notebook without importing this repository as a package.
"""

from __future__ import annotations

import argparse
import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Numerically stable geometry and scan primitives
# ---------------------------------------------------------------------------

def cayley_2x2(
    dt: Tensor,
    mass: Tensor,
    stiffness: Tensor,
    gamma: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return elementwise Cayley coefficients for independent 2x2 modes.

    Every input has shape (..., d), and the returned coefficients have the
    same shape.  The closed form avoids d-by-d matrix inversions.
    """
    delta = 0.5 * dt
    inv_mass = 1.0 / mass.clamp_min(1e-5)
    omega_sq = stiffness * inv_mass
    delta_sq = delta.square()
    denominator = 1.0 + delta * gamma + delta_sq * omega_sq
    denominator = denominator.clamp_min(1e-7)

    qq = (1.0 + delta * gamma - delta_sq * omega_sq) / denominator
    qp = (2.0 * delta * inv_mass) / denominator
    pq = (-2.0 * delta * stiffness) / denominator
    pp = (1.0 - delta * gamma - delta_sq * omega_sq) / denominator
    return qq, qp, pq, pp


def cayley_dense(
    dt: Tensor,
    mass: Tensor,
    stiffness: Tensor,
    gamma: Tensor,
) -> Tensor:
    """Dense reference Cayley transform for coupled phase coordinates.

    ``mass``, ``stiffness`` and ``gamma`` are square matrices.  ``dt`` may be
    scalar or have shape (..., 1); output shape is (..., 2d, 2d).
    """
    d = mass.shape[-1]
    inv_mass = torch.linalg.inv(mass)
    zeros = torch.zeros_like(inv_mass)
    generator = torch.cat(
        [
            torch.cat([zeros, inv_mass], dim=-1),
            torch.cat([-stiffness, -gamma], dim=-1),
        ],
        dim=-2,
    )
    delta = 0.5 * dt
    if delta.ndim == 0:
        delta = delta.reshape(1, 1)
    elif delta.shape[-1] == 1:
        delta = delta.unsqueeze(-1)
    else:
        delta = delta.unsqueeze(-1).unsqueeze(-1)
    identity = torch.eye(2 * d, dtype=mass.dtype, device=mass.device)
    return torch.linalg.solve(
        identity - delta * generator,
        identity + delta * generator,
    )


def sequential_scan(
    qq: Tensor,
    qp: Tensor,
    pq: Tensor,
    pp: Tensor,
    uq: Tensor,
    up: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Reference recurrence: w[t] = Phi[t] w[t-1] + u[t]."""
    batch, length, width = uq.shape
    q = torch.zeros(batch, width, device=uq.device, dtype=uq.dtype)
    p = torch.zeros_like(q)
    q_out, p_out = [], []
    for t in range(length):
        q_next = qq[:, t] * q + qp[:, t] * p + uq[:, t]
        p_next = pq[:, t] * q + pp[:, t] * p + up[:, t]
        q_out.append(q_next)
        p_out.append(p_next)
        q, p = q_next, p_next
    return torch.stack(q_out, dim=1), torch.stack(p_out, dim=1)


def associative_scan(
    qq: Tensor,
    qp: Tensor,
    pq: Tensor,
    pp: Tensor,
    uq: Tensor,
    up: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Vectorized Hillis-Steele prefix scan for affine 2x2 maps.

    Affine maps compose associatively:
    (A2, b2) o (A1, b1) = (A2 A1, A2 b1 + b2).
    """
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


# ---------------------------------------------------------------------------
# 2. Input normalization and embeddings
# ---------------------------------------------------------------------------

class RevIN(nn.Module):
    """Reversible instance normalization over the time dimension."""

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
    """Random Fourier features of values plus a normalized time coordinate."""

    def __init__(self, channels: int, d_model: int, num_features: int = 16, scale: float = 1.0) -> None:
        super().__init__()
        input_dim = channels + 1
        self.register_buffer("frequencies", torch.randn(input_dim, num_features) * scale)
        self.projection = nn.Linear(input_dim + 2 * num_features, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        time = torch.linspace(0, 1, length, device=x.device, dtype=x.dtype)
        time = time.view(1, length, 1).expand(batch, -1, -1)
        features = torch.cat([x, time], dim=-1)
        phase = 2 * math.pi * (features @ self.frequencies)
        features = torch.cat([features, phase.sin(), phase.cos()], dim=-1)
        return self.norm(self.projection(features))


class WaveletEmbedding(nn.Module):
    """Learnable Mexican-hat/Ricker features at multiple scales."""

    def __init__(self, channels: int, d_model: int, num_wavelets: int = 16, scale: float = 1.0) -> None:
        super().__init__()
        input_dim = channels + 1
        self.projection_basis = nn.Parameter(torch.randn(input_dim, num_wavelets) * 0.5)
        initial_scales = torch.logspace(
            math.log10(0.1 * scale), math.log10(2.0 * scale), num_wavelets
        )
        self.log_scales = nn.Parameter(initial_scales.log())
        self.projection = nn.Linear(input_dim + 2 * num_wavelets, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        time = torch.linspace(0, 1, length, device=x.device, dtype=x.dtype)
        time = time.view(1, length, 1).expand(batch, -1, -1)
        features = torch.cat([x, time], dim=-1)
        sigma = self.log_scales.exp().clamp_min(1e-3)
        u = (features @ self.projection_basis) / sigma.view(1, 1, -1)
        envelope = (-0.5 * u.square()).exp()
        hat = (1 - u.square()) * envelope
        return self.norm(self.projection(torch.cat([features, hat, envelope], dim=-1)))


# ---------------------------------------------------------------------------
# 3. Contact block and complete forecaster
# ---------------------------------------------------------------------------

class ContactBlock(nn.Module):
    """One selective damped Hamiltonian-like phase-space block."""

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
        self.readout = nn.Linear(2 * d_state, d_model)
        self.output = nn.Linear(d_model, d_model)
        nn.init.constant_(self.mass.bias, 1.0)
        nn.init.constant_(self.stiffness.bias, 4.0)
        nn.init.constant_(self.gamma.bias, -2.0)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        u, gate = self.input_projection(self.norm(x)).chunk(2, dim=-1)
        u = self.convolution(u.transpose(1, 2))[:, :, : x.shape[1]].transpose(1, 2)
        u = F.silu(u)

        dt = 0.001 + 0.099 * self.dt(u).sigmoid()
        mass = F.softplus(self.mass(u)) + 1e-4
        stiffness = F.softplus(self.stiffness(u)) + 1e-4
        gamma = self.gamma_max * self.gamma(u).sigmoid()
        qq, qp, pq, pp = cayley_2x2(dt, mass, stiffness, gamma)
        q, p = associative_scan(qq, qp, pq, pp, self.inject_q(u) * dt, self.inject_p(u) * dt)
        y = self.readout(torch.cat([q, p], dim=-1)) * F.silu(gate)
        return self.output(y) + residual


class StandaloneContactSSM(nn.Module):
    """End-to-end multivariate forecaster with direct horizon projection."""

    def __init__(
        self,
        channels: int,
        seq_len: int = 96,
        pred_len: int = 96,
        d_model: int = 64,
        d_state: int = 32,
        layers: int = 2,
        embedding: str = "wavelet",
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
        if x.ndim != 3 or x.shape[1] != self.seq_len or x.shape[2] != self.channels:
            raise ValueError(f"expected (batch, {self.seq_len}, {self.channels}), got {tuple(x.shape)}")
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


# ---------------------------------------------------------------------------
# 4. Small utilities and executable verification
# ---------------------------------------------------------------------------

def make_windows(data: Tensor, seq_len: int, pred_len: int) -> Tuple[Tensor, Tensor]:
    """Create all contiguous supervised windows from (time, channels) data."""
    if data.ndim != 2 or len(data) < seq_len + pred_len:
        raise ValueError("data must be (time, channels) and long enough for one window")
    inputs, targets = [], []
    for start in range(len(data) - seq_len - pred_len + 1):
        inputs.append(data[start : start + seq_len])
        targets.append(data[start + seq_len : start + seq_len + pred_len])
    return torch.stack(inputs), torch.stack(targets)


def wasserstein_1d(a: Tensor, b: Tensor) -> Tensor:
    """Exact empirical 1-Wasserstein distance, including unequal sample sizes."""
    if a.ndim != 1 or b.ndim != 1 or not a.numel() or not b.numel():
        raise ValueError("Wasserstein inputs must be non-empty 1D tensors")
    a, b = a.sort().values, b.sort().values
    support = torch.cat([a, b]).sort().values
    widths = support[1:] - support[:-1]
    cdf_a = torch.searchsorted(a, support[:-1], right=True) / a.numel()
    cdf_b = torch.searchsorted(b, support[:-1], right=True) / b.numel()
    return (torch.abs(cdf_a - cdf_b) * widths).sum()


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
    print(f"embedding={args.embedding}")
    print(f"input shape={tuple(x.shape)} -> forecast shape={tuple(y.shape)}")
    print(f"finite output={bool(torch.isfinite(y).all())}")

    dense = cayley_dense(
        torch.tensor(0.1), torch.eye(2), torch.eye(2), torch.zeros(2, 2)
    )
    print(f"conservative Cayley determinant={torch.linalg.det(dense).item():.7f}")
    print(f"unequal-sample W1={wasserstein_1d(torch.tensor([0.0, 2.0]), torch.tensor([1.0])).item():.3f}")


if __name__ == "__main__":
    main()
