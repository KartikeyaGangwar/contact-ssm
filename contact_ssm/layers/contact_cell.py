import torch
import torch.nn as nn
import torch.nn.functional as F

from contact_ssm.ops.cayley import contact_cayley_transform_2x2
from contact_ssm.ops.scan import parallel_associative_scan_2x2, sequential_scan_2x2


class ContactSSMBlock(nn.Module):
    """Selective Geometric Contact State-Space Model Block.

    Combines:
    1. Input-dependent Hamiltonian & Contact parameters (dt, mass, stiffness, gamma)
    2. Exact Cayley Symplectic/Contractive discretization
    3. Parallel Associative Prefix Scan O(L) on GPU
    4. Gated readout with residual connection

    Args:
        d_model: Input/output channel dimension
        d_state: Number of latent contact modes (2 * d_state latent phase space)
        d_conv: 1D temporal convolution kernel width
        gamma_max: Upper bound on dissipation coefficient
        dt_min: Minimum time-step discretization scale
        dt_max: Maximum time-step discretization scale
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

        # Input expansion & 1D causal depthwise conv (like Mamba)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=d_conv,
            groups=d_model,
            padding=d_conv - 1,
        )

        # Selective parameter projections
        # Projects feature space to Contact Dynamical parameters
        self.dt_proj = nn.Linear(d_model, d_state)
        self.gamma_proj = nn.Linear(d_model, d_state)
        self.mass_proj = nn.Linear(d_model, d_state)
        self.stiff_proj = nn.Linear(d_model, d_state)

        # Input injection matrices (B_q, B_p)
        self.b_q_proj = nn.Linear(d_model, d_state)
        self.b_p_proj = nn.Linear(d_model, d_state)

        # State readout: maps (q, p) back to d_model
        self.out_readout = nn.Linear(2 * d_state, d_model)

        # Gated output projection
        self.out_proj = nn.Linear(d_model, d_model)

        # Layer normalization
        self.norm = nn.LayerNorm(d_model)

        # Initialize physical parameter priors
        nn.init.constant_(self.mass_proj.bias, 1.0)
        nn.init.constant_(self.stiff_proj.bias, 4.0)
        nn.init.constant_(self.gamma_proj.bias, -2.0)  # Start with low dissipation (mostly conservative)
        nn.init.constant_(self.dt_proj.bias, 0.0)

    def forward(self, x: torch.Tensor, use_parallel: bool = True) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (Batch, Seq_Len, d_model)
            use_parallel: Whether to use parallel associative scan (True for training)

        Returns:
            Output tensor of shape (Batch, Seq_Len, d_model)
        """
        B, L, D = x.shape
        residual = x

        # LayerNorm
        x_norm = self.norm(x)

        # In-projection to branch and gate
        x_proj = self.in_proj(x_norm)  # (B, L, 2 * D)
        u, gate = x_proj.chunk(2, dim=-1)  # each (B, L, D)

        # 1D Causal temporal convolution on branch u
        u_conv = u.transpose(1, 2)  # (B, D, L)
        u_conv = self.conv1d(u_conv)[:, :, :L]  # Causal crop
        u = F.silu(u_conv.transpose(1, 2))  # (B, L, D)

        # Compute Selective Physical / Contact Parameters
        dt = self.dt_min + (self.dt_max - self.dt_min) * torch.sigmoid(self.dt_proj(u))
        mass = F.softplus(self.mass_proj(u)) + 1e-4
        stiffness = F.softplus(self.stiff_proj(u)) + 1e-4
        gamma = self.gamma_max * torch.sigmoid(self.gamma_proj(u))

        # Input injection to phase space (u_q, u_p)
        u_q = self.b_q_proj(u) * dt
        u_p = self.b_p_proj(u) * dt

        # Discretize via O(d) Cayley Transform
        phi_qq, phi_qp, phi_pq, phi_pp = contact_cayley_transform_2x2(
            dt=dt,
            mass=mass,
            stiffness=stiffness,
            gamma=gamma,
        )

        # Parallel Associative Prefix Scan or Sequential Recurrence
        if use_parallel:
            q_seq, p_seq = parallel_associative_scan_2x2(
                phi_qq, phi_qp, phi_pq, phi_pp, u_q, u_p
            )
        else:
            q_seq, p_seq = sequential_scan_2x2(
                phi_qq, phi_qp, phi_pq, phi_pp, u_q, u_p
            )

        # Concatenate phase space (q, p) -> (B, L, 2 * d_state)
        w_seq = torch.cat([q_seq, p_seq], dim=-1)

        # Readout from phase space to feature space
        y = self.out_readout(w_seq)  # (B, L, D)

        # Gated modulation (GLU style)
        y = y * F.silu(gate)

        # Out projection + Residual
        out = self.out_proj(y) + residual
        return out
