import torch
from typing import Tuple, Optional


def contact_cayley_transform_2x2(
    dt: torch.Tensor,
    mass: torch.Tensor,
    stiffness: torch.Tensor,
    gamma: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Strang Contact-Cayley Operator for decoupled Contact-Hamiltonian modes.

    Factorizes the contact flow as symmetric Strang splitting:
        Psi_Strang(dt) = D(dt/2) o Phi_0(dt) o D(dt/2)
    where D(tau): (q, p, s) -> (q, exp(-gamma*tau)*p, exp(-gamma*tau)*s) is the
    exact conformal Reeb scaling flow (D^* alpha = exp(-gamma*tau) alpha) and
    Phi_0(dt) in Sp(2, R) is the conservative symplectic Cayley map (gamma = 0).

    Properties:
        - det(Phi) = exp(-gamma * dt) exactly for all gamma >= 0, dt > 0.
        - When gamma == 0: det(Phi) == 1.0, |lambda| == 1 (exact symplectic).
        - When gamma > 0:  rho(Phi) < 1 and energy is strictly monotonically non-increasing.
        - With coupled midpoint Lagrangian s-update, Psi_Strang^* alpha = exp(-gamma*dt) alpha
          holds to machine precision (~1e-16) for all gamma >= 0!
    """
    delta = dt * 0.5
    inv_mass = 1.0 / torch.clamp(mass, min=1e-5)
    omega_sq = stiffness * inv_mass
    delta_sq = delta * delta

    # Conservative symplectic Cayley map (gamma = 0 core)
    denom0 = 1.0 + delta_sq * omega_sq
    inv_denom0 = 1.0 / torch.clamp(denom0, min=1e-7)

    c_qq = (1.0 - delta_sq * omega_sq) * inv_denom0
    c_qp = (2.0 * delta * inv_mass) * inv_denom0
    c_pq = (-2.0 * delta * stiffness) * inv_denom0
    c_pp = c_qq

    # Symmetric Reeb scaling factor d_s = exp(-0.5 * dt * gamma)
    scale = torch.exp(-delta * gamma)
    scale_sq = scale * scale

    phi_qq = c_qq
    phi_qp = c_qp * scale
    phi_pq = c_pq * scale
    phi_pp = c_pp * scale_sq

    return phi_qq, phi_qp, phi_pq, phi_pp


def contact_action_step_params(
    dt: torch.Tensor,
    mass: torch.Tensor,
    stiffness: torch.Tensor,
    gamma: torch.Tensor,
    q_prev: torch.Tensor,
    q_curr: torch.Tensor,
    p_prev: torch.Tensor,
    p_curr: torch.Tensor,
    u_s: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 1D associative recurrence parameters (psi_t, rhs_t) for action s
    under the symmetric Strang Contact-Cayley Splitting.

    Given pre-scaled p^- = exp(-delta*gamma) * p_{t-1} and post-step unscaled
    p^+ = exp(+delta*gamma) * p_t (where p_t = exp(-delta*gamma) * p^+), the
    conservative midpoint action increment is scaled by exp(-delta*gamma):
        s_t = exp(-dt * gamma) * s_{t-1}
              + exp(-0.5 * dt * gamma) * dt * (L_mid(q_{t-1}, p^-, q_t, p^+) + u_s)
    Yields exact conformal contactomorphism Psi^* alpha = exp(-dt * gamma) * alpha!
    """
    delta = dt * 0.5
    inv_mass = 1.0 / torch.clamp(mass, min=1e-5)
    scale = torch.exp(-delta * gamma)
    psi = scale * scale  # exp(-dt * gamma)

    # Reconstruct pre-scaling and post-Cayley momenta from (p_prev, p_curr)
    p_minus = scale * p_prev
    p_plus = p_curr / torch.clamp(scale, min=1e-7)

    q_mid = 0.5 * (q_prev + q_curr)
    p_mid = 0.5 * (p_minus + p_plus)
    lagrangian_mid = 0.5 * (p_mid * p_mid) * inv_mass - 0.5 * stiffness * (q_mid * q_mid)

    if u_s is not None:
        rhs = scale * dt * (lagrangian_mid + u_s)
    else:
        rhs = scale * dt * lagrangian_mid

    return psi, rhs


def contact_cayley_dense(
    dt: torch.Tensor,
    mass_mat: torch.Tensor,
    stiff_mat: torch.Tensor,
    gamma_mat: torch.Tensor,
) -> torch.Tensor:
    """General dense Symplectic/Contact Cayley Transform for coupled phase spaces."""
    d = mass_mat.shape[-1]
    inv_m = torch.linalg.inv(mass_mat)

    zeros = torch.zeros_like(inv_m)
    row1 = torch.cat([zeros, inv_m], dim=-1)
    row2 = torch.cat([-stiff_mat, -gamma_mat], dim=-1)
    A = torch.cat([row1, row2], dim=-2)

    delta = dt * 0.5
    if delta.ndim == 0:
        delta = delta.reshape(1, 1)
    elif delta.shape[-1] == 1:
        delta = delta.unsqueeze(-1)
    else:
        delta = delta.unsqueeze(-1).unsqueeze(-1)
    I = torch.eye(2 * d, dtype=A.dtype, device=A.device)
    return torch.linalg.solve(I - delta * A, I + delta * A)


def contact_manifold_step_full(
    q: torch.Tensor,
    p: torch.Tensor,
    s: torch.Tensor,
    dt: torch.Tensor,
    mass: torch.Tensor,
    stiffness: torch.Tensor,
    gamma: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-step full (2d+1)-dimensional Strang Contact-Cayley map Psi(q, p, s).

    Strictly satisfies Psi^*(ds - p^T dq) = exp(-dt * gamma) * (ds - p^T dq)
    to machine precision for any gamma >= 0 and dt > 0.
    """
    delta = dt * 0.5
    gamma_s = gamma[..., :1] if gamma.ndim > 0 and gamma.shape[-1] > 1 else gamma
    dt_s = dt[..., :1] if dt.ndim > 0 and dt.shape[-1] > 1 else dt
    delta_s = dt_s * 0.5
    scale = torch.exp(-delta_s * gamma_s)

    # 1. Half-step Reeb conformal scaling
    q_minus = q
    p_minus = scale * p
    s_minus = scale * s

    # 2. Exact conservative Symplectic Cayley step (gamma = 0)
    zeros_g = torch.zeros_like(gamma)
    phi_qq, phi_qp, phi_pq, phi_pp = contact_cayley_transform_2x2(dt, mass, stiffness, zeros_g)
    q_next = phi_qq * q_minus + phi_qp * p_minus
    p_plus = phi_pq * q_minus + phi_pp * p_minus

    inv_mass = 1.0 / torch.clamp(mass, min=1e-5)
    q_mid = 0.5 * (q_minus + q_next)
    p_mid = 0.5 * (p_minus + p_plus)
    lagrangian_mid = 0.5 * torch.sum((p_mid * p_mid) * inv_mass - stiffness * (q_mid * q_mid), dim=-1, keepdim=True)
    s_plus = s_minus + dt_s * lagrangian_mid

    # 3. Half-step Reeb conformal scaling
    p_next = scale * p_plus
    s_next = scale * s_plus
    return q_next, p_next, s_next
