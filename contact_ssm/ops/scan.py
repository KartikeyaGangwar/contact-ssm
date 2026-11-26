import math
import torch
import torch.nn.functional as F
from typing import Tuple, Optional


def sequential_scan_2x2(
    phi_qq: torch.Tensor,
    phi_qp: torch.Tensor,
    phi_pq: torch.Tensor,
    phi_pp: torch.Tensor,
    u_q: torch.Tensor,
    u_p: torch.Tensor,
    init_q: Optional[torch.Tensor] = None,
    init_p: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequential recurrence baseline for 2x2 phase state (q, p)."""
    B, L, D = u_q.shape
    device, dtype = u_q.device, u_q.dtype

    q_curr = torch.zeros(B, D, device=device, dtype=dtype) if init_q is None else init_q
    p_curr = torch.zeros(B, D, device=device, dtype=dtype) if init_p is None else init_p

    q_outs, p_outs = [], []
    for t in range(L):
        q_next = phi_qq[:, t] * q_curr + phi_qp[:, t] * p_curr + u_q[:, t]
        p_next = phi_pq[:, t] * q_curr + phi_pp[:, t] * p_curr + u_p[:, t]
        q_outs.append(q_next)
        p_outs.append(p_next)
        q_curr, p_curr = q_next, p_next

    return torch.stack(q_outs, dim=1), torch.stack(p_outs, dim=1)


def _doubling_scan_2x2(
    a11: torch.Tensor,
    a12: torch.Tensor,
    a21: torch.Tensor,
    a22: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure Hillis-Steele doubling scan on (B, L, D) sequences."""
    _, L, _ = b1.shape
    step = 1
    while step < L:
        a11_l, a12_l = a11[:, :-step], a12[:, :-step]
        a21_l, a22_l = a21[:, :-step], a22[:, :-step]
        b1_l, b2_l = b1[:, :-step], b2[:, :-step]

        a11_r, a12_r = a11[:, step:], a12[:, step:]
        a21_r, a22_r = a21[:, step:], a22[:, step:]
        b1_r, b2_r = b1[:, step:], b2[:, step:]

        new_a11 = a11_r * a11_l + a12_r * a21_l
        new_a12 = a11_r * a12_l + a12_r * a22_l
        new_a21 = a21_r * a11_l + a22_r * a21_l
        new_a22 = a21_r * a12_l + a22_r * a22_l

        new_b1 = a11_r * b1_l + a12_r * b2_l + b1_r
        new_b2 = a21_r * b1_l + a22_r * b2_l + b2_r

        a11 = torch.cat([a11[:, :step], new_a11], dim=1)
        a12 = torch.cat([a12[:, :step], new_a12], dim=1)
        a21 = torch.cat([a21[:, :step], new_a21], dim=1)
        a22 = torch.cat([a22[:, :step], new_a22], dim=1)
        b1 = torch.cat([b1[:, :step], new_b1], dim=1)
        b2 = torch.cat([b2[:, :step], new_b2], dim=1)
        step *= 2
    return b1, b2


def parallel_associative_scan_2x2(
    phi_qq: torch.Tensor,
    phi_qp: torch.Tensor,
    phi_pq: torch.Tensor,
    phi_pp: torch.Tensor,
    u_q: torch.Tensor,
    u_p: torch.Tensor,
    chunk_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two-level block-parallel associative prefix scan for 2x2 affine maps.

    1. Intra-chunk scan computes cumulative transition products M_{k,t} and
       zero-init local states w^loc_{k,t} simultaneously across all K chunks.
    2. Inter-chunk doubling scan propagates net chunk carries across K chunks
       in O(log K) depth.
    3. Broadcasts chunk carries to every element in O(1) depth.
    """
    B, L, D = u_q.shape
    if L <= chunk_size:
        return _doubling_scan_2x2(
            phi_qq.clone(), phi_qp.clone(), phi_pq.clone(), phi_pp.clone(), u_q.clone(), u_p.clone()
        )

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        phi_qq = F.pad(phi_qq, (0, 0, 0, pad), value=1.0)
        phi_pp = F.pad(phi_pp, (0, 0, 0, pad), value=1.0)
        phi_qp = F.pad(phi_qp, (0, 0, 0, pad), value=0.0)
        phi_pq = F.pad(phi_pq, (0, 0, 0, pad), value=0.0)
        u_q = F.pad(u_q, (0, 0, 0, pad), value=0.0)
        u_p = F.pad(u_p, (0, 0, 0, pad), value=0.0)

    L_pad = L + pad
    K = L_pad // chunk_size

    a11 = phi_qq.view(B, K, chunk_size, D)
    a12 = phi_qp.view(B, K, chunk_size, D)
    a21 = phi_pq.view(B, K, chunk_size, D)
    a22 = phi_pp.view(B, K, chunk_size, D)
    b1 = u_q.view(B, K, chunk_size, D)
    b2 = u_p.view(B, K, chunk_size, D)

    # Stage 1: Parallel intra-chunk cumulative operators (c11..c22) and local states (cb1, cb2)
    c11, c12, c21, c22 = a11[:, :, 0], a12[:, :, 0], a21[:, :, 0], a22[:, :, 0]
    cb1, cb2 = b1[:, :, 0], b2[:, :, 0]
    m11_list, m12_list, m21_list, m22_list = [c11], [c12], [c21], [c22]
    loc1_list, loc2_list = [cb1], [cb2]

    for t in range(1, chunk_size):
        t11, t12, t21, t22 = a11[:, :, t], a12[:, :, t], a21[:, :, t], a22[:, :, t]
        tb1, tb2 = b1[:, :, t], b2[:, :, t]
        nb1 = t11 * cb1 + t12 * cb2 + tb1
        nb2 = t21 * cb1 + t22 * cb2 + tb2
        n11 = t11 * c11 + t12 * c21
        n12 = t11 * c12 + t12 * c22
        n21 = t21 * c11 + t22 * c21
        n22 = t21 * c12 + t22 * c22
        c11, c12, c21, c22, cb1, cb2 = n11, n12, n21, n22, nb1, nb2
        m11_list.append(c11); m12_list.append(c12)
        m21_list.append(c21); m22_list.append(c22)
        loc1_list.append(cb1); loc2_list.append(cb2)

    m11 = torch.stack(m11_list, dim=2)
    m12 = torch.stack(m12_list, dim=2)
    m21 = torch.stack(m21_list, dim=2)
    m22 = torch.stack(m22_list, dim=2)
    loc1 = torch.stack(loc1_list, dim=2)
    loc2 = torch.stack(loc2_list, dim=2)

    # Stage 2: Inter-chunk doubling scan across K chunk summaries
    end_q, end_p = _doubling_scan_2x2(
        c11.clone(), c12.clone(), c21.clone(), c22.clone(), cb1.clone(), cb2.clone()
    )

    zeros = torch.zeros(B, 1, D, device=u_q.device, dtype=u_q.dtype)
    carry_q = torch.cat([zeros, end_q[:, :-1, :]], dim=1).unsqueeze(2)
    carry_p = torch.cat([zeros, end_p[:, :-1, :]], dim=1).unsqueeze(2)

    # Stage 3: O(1) parallel broadcast of chunk carries
    q_full = (m11 * carry_q + m12 * carry_p + loc1).reshape(B, L_pad, D)
    p_full = (m21 * carry_q + m22 * carry_p + loc2).reshape(B, L_pad, D)

    return q_full[:, :L, :], p_full[:, :L, :]


def sequential_scan_1d(
    a: torch.Tensor,
    b: torch.Tensor,
    init_s: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sequential scalar/diagonal affine recurrence: s_t = a_t * s_{t-1} + b_t."""
    B, L, D = b.shape
    s_curr = torch.zeros(B, D, device=b.device, dtype=b.dtype) if init_s is None else init_s
    outs = []
    for t in range(L):
        s_curr = a[:, t] * s_curr + b[:, t]
        outs.append(s_curr)
    return torch.stack(outs, dim=1)


def _doubling_scan_1d(aa: torch.Tensor, bb: torch.Tensor) -> torch.Tensor:
    _, L, _ = bb.shape
    step = 1
    while step < L:
        a_l, b_l = aa[:, :-step], bb[:, :-step]
        a_r, b_r = aa[:, step:], bb[:, step:]
        aa = torch.cat([aa[:, :step], a_r * a_l], dim=1)
        bb = torch.cat([bb[:, :step], a_r * b_l + b_r], dim=1)
        step *= 2
    return bb


def parallel_associative_scan_1d(
    a: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Two-level block-parallel associative prefix scan for 1D affine maps."""
    B, L, D = b.shape
    if L <= chunk_size:
        return _doubling_scan_1d(a.clone(), b.clone())

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        a = F.pad(a, (0, 0, 0, pad), value=1.0)
        b = F.pad(b, (0, 0, 0, pad), value=0.0)

    L_pad = L + pad
    K = L_pad // chunk_size
    aa = a.view(B, K, chunk_size, D)
    bb = b.view(B, K, chunk_size, D)

    ca, cb = aa[:, :, 0], bb[:, :, 0]
    ma_list, loc_list = [ca], [cb]
    for t in range(1, chunk_size):
        ta, tb = aa[:, :, t], bb[:, :, t]
        cb = ta * cb + tb
        ca = ta * ca
        ma_list.append(ca)
        loc_list.append(cb)

    ma = torch.stack(ma_list, dim=2)
    loc = torch.stack(loc_list, dim=2)

    end_s = _doubling_scan_1d(ca.clone(), cb.clone())
    zeros = torch.zeros(B, 1, D, device=b.device, dtype=b.dtype)
    carry_s = torch.cat([zeros, end_s[:, :-1, :]], dim=1).unsqueeze(2)
    s_full = (ma * carry_s + loc).reshape(B, L_pad, D)
    return s_full[:, :L, :]
