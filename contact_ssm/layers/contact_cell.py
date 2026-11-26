import torch
import torch.nn as nn
import torch.nn.functional as F

from contact_ssm.ops.cayley import contact_cayley_transform_2x2, contact_action_step_params
from contact_ssm.ops.scan import (
    parallel_associative_scan_2x2,
    sequential_scan_2x2,
    parallel_associative_scan_1d,
    sequential_scan_1d,
)


class ContactSSMBlock(nn.Module):
    """Selective Geometric Contact State-Space Model Block on R^(2d + d_action).

    Propagates the full contact state (q, p, s):
    1. Input-dependent Hamiltonian & Contact parameters (dt, mass, stiffness, gamma)
    2. Exact Symplectic/Conformal Cayley discretization for phase (q, p)
    3. Midpoint Lagrangian-driven contact action coordinate s evolution
    4. Parallel Associative Prefix Scans in O(log L) depth for both (q, p) and s
    5. Gated readout over (q, p, s) with LayerNorm and residual connection
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        gamma_max: float = 1.0,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.gamma_max = gamma_max
        self.dt_min = dt_min
        self.dt_max = dt_max

        # Input expansion & 1D causal depthwise conv
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=d_conv,
            groups=d_model,
            padding=d_conv - 1,
        )

        # Selective Contact Hamiltonian parameter projections
        self.dt_proj = nn.Linear(d_model, d_state)
        self.gamma_proj = nn.Linear(d_model, d_state)
        self.mass_proj = nn.Linear(d_model, d_state)
        self.stiff_proj = nn.Linear(d_model, d_state)

        # Input injection operators (B_q, B_p, B_s)
        self.b_q_proj = nn.Linear(d_model, d_state)
        self.b_p_proj = nn.Linear(d_model, d_state)
        self.b_s_proj = nn.Linear(d_model, d_state)

        # Full contact state readout: (q, p, s) -> d_model
        self.state_norm = nn.LayerNorm(3 * d_state)
        self.out_readout = nn.Linear(3 * d_state, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

        # Physical parameter priors
        nn.init.constant_(self.mass_proj.bias, 1.0)
        nn.init.constant_(self.stiff_proj.bias, 4.0)
        nn.init.constant_(self.gamma_proj.bias, -2.0)
        nn.init.constant_(self.dt_proj.bias, 0.0)

    def forward(self, x: torch.Tensor, use_parallel: bool = True) -> torch.Tensor:
        B, L, D = x.shape
        residual = x

        x_norm = self.norm(x)
        u, gate = self.in_proj(x_norm).chunk(2, dim=-1)

        u_conv = self.conv1d(u.transpose(1, 2))[:, :, :L]
        u = F.silu(u_conv.transpose(1, 2))

        dt = self.dt_min + (self.dt_max - self.dt_min) * torch.sigmoid(self.dt_proj(u))
        mass = F.softplus(self.mass_proj(u)) + 1e-4
        stiffness = F.softplus(self.stiff_proj(u)) + 1e-4
        gamma = self.gamma_max * torch.sigmoid(self.gamma_proj(u))

        u_q = self.b_q_proj(u) * dt
        u_p = self.b_p_proj(u) * dt
        u_s = self.b_s_proj(u)

        # Stage 1: Symplectic/Conformal Cayley phase scan on (q, p)
        phi_qq, phi_qp, phi_pq, phi_pp = contact_cayley_transform_2x2(
            dt=dt, mass=mass, stiffness=stiffness, gamma=gamma
        )
        if use_parallel:
            q_seq, p_seq = parallel_associative_scan_2x2(
                phi_qq, phi_qp, phi_pq, phi_pp, u_q, u_p
            )
        else:
            q_seq, p_seq = sequential_scan_2x2(
                phi_qq, phi_qp, phi_pq, phi_pp, u_q, u_p
            )

        # Stage 2: Coupled midpoint Contact Action scan on s
        zeros_init = torch.zeros(B, 1, self.d_state, device=x.device, dtype=x.dtype)
        q_prev = torch.cat([zeros_init, q_seq[:, :-1, :]], dim=1)
        p_prev = torch.cat([zeros_init, p_seq[:, :-1, :]], dim=1)

        psi, rhs_s = contact_action_step_params(
            dt=dt,
            mass=mass,
            stiffness=stiffness,
            gamma=gamma,
            q_prev=q_prev,
            q_curr=q_seq,
            p_prev=p_prev,
            p_curr=p_seq,
            u_s=u_s,
        )
        if use_parallel:
            s_seq = parallel_associative_scan_1d(psi, rhs_s)
        else:
            s_seq = sequential_scan_1d(psi, rhs_s)

        # Readout over full contact state z = (q, p, s)
        z_seq = self.state_norm(torch.cat([q_seq, p_seq, s_seq], dim=-1))
        y = self.out_readout(z_seq) * F.silu(gate)
        return self.out_proj(y) + residual
