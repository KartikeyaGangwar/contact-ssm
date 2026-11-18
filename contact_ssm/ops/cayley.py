import torch
from typing import Tuple


def contact_cayley_transform_2x2(
    dt: torch.Tensor,
    mass: torch.Tensor,
    stiffness: torch.Tensor,
    gamma: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytical O(d) Cayley Transform for decoupled Contact-Hamiltonian modes.

    For each mode i:
        w_i = [q_i, p_i]^T
        dw_i/dt = A_i w_i
        A_i = [[0, 1/m_i], [-k_i, -gamma_i]]

    The exact Cayley transform Phi_i = (I - (dt/2) A_i)^(-1) (I + (dt/2) A_i)
    has closed form:
        Phi_i = (1 / Delta_i) * [[ phi_qq, phi_qp ],
                                 [ phi_pq, phi_pp ]]

    where:
        delta = dt / 2
        omega^2 = stiffness / mass
        Delta = 1 + delta * gamma + delta^2 * omega^2
        phi_qq = 1 + delta * gamma - delta^2 * omega^2
        phi_qp = 2 * delta / mass
        phi_pq = -2 * delta * stiffness
        phi_pp = 1 - delta * gamma - delta^2 * omega^2

    Properties:
        - When gamma == 0: det(Phi_i) == 1.0 (exact symplectic map, |lambda| = 1).
        - When gamma > 0:  det(Phi_i) < 1.0 (strictly contractive dissipative map).
        - Computational Complexity: O(d) elementwise, zero matrix inversions.

    Args:
        dt: Time-step tensor (... , d)
        mass: Latent mass tensor (... , d), positive
        stiffness: Latent stiffness tensor (... , d), positive
        gamma: Dissipation coefficient (... , d), non-negative

    Returns:
        (phi_qq, phi_qp, phi_pq, phi_pp) each of shape (... , d)
    """
    delta = dt * 0.5
    inv_mass = 1.0 / torch.clamp(mass, min=1e-5)
    omega_sq = stiffness * inv_mass
    delta_sq = delta * delta

    denom = 1.0 + delta * gamma + delta_sq * omega_sq
    inv_denom = 1.0 / torch.clamp(denom, min=1e-7)

    phi_qq = (1.0 + delta * gamma - delta_sq * omega_sq) * inv_denom
    phi_qp = (2.0 * delta * inv_mass) * inv_denom
    phi_pq = (-2.0 * delta * stiffness) * inv_denom
    phi_pp = (1.0 - delta * gamma - delta_sq * omega_sq) * inv_denom

    return phi_qq, phi_qp, phi_pq, phi_pp


def contact_cayley_dense(
    dt: torch.Tensor,
    mass_mat: torch.Tensor,
    stiff_mat: torch.Tensor,
    gamma_mat: torch.Tensor,
) -> torch.Tensor:
    """General dense Symplectic/Contact Cayley Transform for coupled phase spaces.

    Phase state w = [q; p] in R^(2d).
    Continuous generator:
        A = [[ 0,       M^(-1) ],
             [ -K,      -Gamma ]]

    Discretization:
        Phi = (I - delta A)^(-1) (I + delta A)

    Args:
        dt: Scalar or tensor (... , 1)
        mass_mat: (d, d) positive definite matrix
        stiff_mat: (d, d) symmetric positive semidefinite matrix
        gamma_mat: (d, d) non-negative dissipation matrix

    Returns:
        Phi: (... , 2d, 2d) transition operator
    """
    d = mass_mat.shape[-1]
    inv_m = torch.linalg.inv(mass_mat)

    # Construct block generator A: (2d, 2d)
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

    left = I - delta * A
    right = I + delta * A

    Phi = torch.linalg.solve(left, right)
    return Phi
