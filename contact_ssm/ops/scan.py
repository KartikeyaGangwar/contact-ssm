import torch
from typing import Tuple


def sequential_scan_2x2(
    phi_qq: torch.Tensor,
    phi_qp: torch.Tensor,
    phi_pq: torch.Tensor,
    phi_pp: torch.Tensor,
    u_q: torch.Tensor,
    u_p: torch.Tensor,
    init_q: torch.Tensor = None,
    init_p: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequential recurrence baseline for 2x2 Contact-SSM.

    w_{t+1} = Phi_t w_t + u_t
    where w_t = [q_t, p_t]^T

    Shapes:
        phi_*: (B, L, D)
        u_*:   (B, L, D)
        init_*: (B, D) or None

    Returns:
        (q_seq, p_seq) each of shape (B, L, D)
    """
    B, L, D = u_q.shape
    device = u_q.device
    dtype = u_q.dtype

    if init_q is None:
        q_curr = torch.zeros(B, D, device=device, dtype=dtype)
    else:
        q_curr = init_q

    if init_p is None:
        p_curr = torch.zeros(B, D, device=device, dtype=dtype)
    else:
        p_curr = init_p

    q_outs = []
    p_outs = []

    for t in range(L):
        # State transition + input injection
        q_next = phi_qq[:, t] * q_curr + phi_qp[:, t] * p_curr + u_q[:, t]
        p_next = phi_pq[:, t] * q_curr + phi_pp[:, t] * p_curr + u_p[:, t]

        q_outs.append(q_next)
        p_outs.append(p_next)

        q_curr = q_next
        p_curr = p_next

    return torch.stack(q_outs, dim=1), torch.stack(p_outs, dim=1)


def parallel_associative_scan_2x2(
    phi_qq: torch.Tensor,
    phi_qp: torch.Tensor,
    phi_pq: torch.Tensor,
    phi_pp: torch.Tensor,
    u_q: torch.Tensor,
    u_p: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parallel Associative Prefix Scan for 2x2 Contact-SSM in O(log L) parallel depth.

    Uses Hillis-Steele / recursive doubling scan in pure vectorized PyTorch tensors.

    Operator:
        (A_2, b_2) o (A_1, b_1) = (A_2 A_1, A_2 b_1 + b_2)

    For 2x2 matrix A = [[a11, a12], [a21, a22]]:
        (A_2 A_1)_11 = A_2_11 * A_1_11 + A_2_12 * A_1_21
        (A_2 A_1)_12 = A_2_11 * A_1_12 + A_2_12 * A_1_22
        (A_2 A_1)_21 = A_2_21 * A_1_11 + A_2_22 * A_1_21
        (A_2 A_1)_22 = A_2_21 * A_1_12 + A_2_22 * A_1_22

    Input shapes:
        phi_*: (B, L, D)
        u_*:   (B, L, D)

    Returns:
        (q_seq, p_seq) each of shape (B, L, D)
    """
    B, L, D = u_q.shape

    a11 = phi_qq.clone()
    a12 = phi_qp.clone()
    a21 = phi_pq.clone()
    a22 = phi_pp.clone()

    b1 = u_q.clone()
    b2 = u_p.clone()

    step = 1
    while step < L:
        # Source (left operand): slice from 0 to L - step
        # Target (right operand): slice from step to L
        # Operation: right = right o left = (A_right A_left, A_right b_left + b_right)

        a11_left = a11[:, :-step]
        a12_left = a12[:, :-step]
        a21_left = a21[:, :-step]
        a22_left = a22[:, :-step]
        b1_left = b1[:, :-step]
        b2_left = b2[:, :-step]

        a11_right = a11[:, step:]
        a12_right = a12[:, step:]
        a21_right = a21[:, step:]
        a22_right = a22[:, step:]
        b1_right = b1[:, step:]
        b2_right = b2[:, step:]

        # Multiply matrices: A_new = A_right * A_left
        new_a11 = a11_right * a11_left + a12_right * a21_left
        new_a12 = a11_right * a12_left + a12_right * a22_left
        new_a21 = a21_right * a11_left + a22_right * a21_left
        new_a22 = a21_right * a12_left + a22_right * a22_left

        # Transform vector: b_new = A_right * b_left + b_right
        new_b1 = a11_right * b1_left + a12_right * b2_left + b1_right
        new_b2 = a21_right * b1_left + a22_right * b2_left + b2_right

        # Update slices
        a11 = torch.cat([a11[:, :step], new_a11], dim=1)
        a12 = torch.cat([a12[:, :step], new_a12], dim=1)
        a21 = torch.cat([a21[:, :step], new_a21], dim=1)
        a22 = torch.cat([a22[:, :step], new_a22], dim=1)

        b1 = torch.cat([b1[:, :step], new_b1], dim=1)
        b2 = torch.cat([b2[:, :step], new_b2], dim=1)

        step *= 2

    return b1, b2
