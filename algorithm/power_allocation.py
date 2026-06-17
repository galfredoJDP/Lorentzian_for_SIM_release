"""Power allocation for SIM downlink.

    waterfill_for_SIM(...)   — An et al. effective-gains waterfilling.
    wmmse_power(H, ...)      — Shi 2011 / Christensen 2008 WMMSE method
                                for the diagonal-precoder MISO BC, used as
                                the power-update step in the AO loop of
                                Bahingayi et al. (IEEE WCL 2025) Algorithm 1.
"""

from __future__ import annotations

import numpy as np
import torch

from core.channel_cascade import ChannelCascade
from core.util import compute_effective_gains, waterfill


def waterfill_for_SIM(r: torch.Tensor,
                      channel: ChannelCascade,
                      power_allocation: np.ndarray,
                      noise_power: float,
                      total_power: float,
                      K: int,
                      alpha: float = 1.0) -> np.ndarray:
    """Update power allocation given the current SIM state.

    Args:
        r: (L, N) electric tuning ratios r_ee.
        channel: ChannelCascade composing geometry, meta-atom, and channels.
        power_allocation: (K,) previous power allocation in watts.
        noise_power: noise power in watts.
        total_power: total transmit power budget in watts.
        K: number of users.
        alpha: Huygens coupling, r_mm = 1 + alpha * (r_ee - 1). Default 1.0.

    Returns:
        Updated (K,) power allocation in watts.
    """
    r_mm = 1.0 + alpha * (r - 1.0)
    with torch.no_grad():
        H_eff = channel.H_eff_coupled(r, r_mm)
    gains = compute_effective_gains(H_eff, power_allocation, noise_power, K)
    return waterfill(gains, total_power, K)


def wmmse_power(H: torch.Tensor,
                noise_power: float,
                total_power: float,
                num_iter: int = 50,
                tol: float = 1e-9) -> torch.Tensor:
    """Iterative WMMSE power allocation for the diagonal-precoder MISO BC.

    For an end-to-end channel H ∈ ℂ^{K×K} where stream k carries user-k's
    symbol with power p_k ≥ 0, this maximizes the sum rate
        Σ_k log₂(1 + p_k|H_kk|² / (Σ_{j≠k} p_j|H_kj|² + σ²))
    subject to Σ_k p_k = P_total.

    Implements the WMMSE recursion of Shi 2011 / Christensen 2008. Each
    outer iteration:
        1. Compute MMSE filter u_k and weight w_k from current p.
        2. Closed-form: β_k = w_k Re(u_k^* H_kk) / (μ + Σ_j w_j |u_j H_jk|²),
           p_k = β_k².  Find μ ≥ 0 by bisection so Σ p_k = P_total.
    Monotone in sum rate; converges to a stationary point.

    Args:
        H: (K, K) complex effective channel.
        noise_power: σ², watts.
        total_power: P_total, watts.
        num_iter: max outer iterations.
        tol: stop when ||p_new - p|| / P_total < tol.

    Returns:
        p: (K,) real, sums to total_power, all entries ≥ 0.
    """
    H = H.to(torch.complex128)
    K = H.shape[0]
    device = H.device

    H_abs2 = H.abs() ** 2                       # (K, K) — |H_kj|²
    diag_H_abs2 = torch.diagonal(H_abs2)        # (K,)

    p = torch.full((K,), total_power / K, dtype=torch.float64, device=device)

    for _ in range(num_iter):
        # Total received power per user, and interference + noise.
        a = H_abs2 @ p + noise_power            # Σ_j p_j|H_kj|² + σ²
        interf = a - p * diag_H_abs2 + 1e-30    # excludes own signal

        # MMSE filter magnitudes squared and MSE weights.
        u_abs2 = p * diag_H_abs2 / (a ** 2 + 1e-30)
        w = a / interf                          # = 1 + γ_k

        # Closed-form coefficients for β = sqrt(p):
        #     β_k(μ) = num_k / (μ + denom_k)
        # with num_k = √p_k · |H_kk|² / (Σ_{j≠k} p_j|H_kj|² + σ²)
        # and  denom_k = Σ_j w_j |u_j|² |H_jk|².
        beta = torch.sqrt(p)
        num   = beta * diag_H_abs2 / interf
        denom = (w * u_abs2) @ H_abs2           # (K,)

        # Bisect μ ≥ 0 such that Σ p_k(μ) = total_power.
        def total_p(mu: float) -> float:
            return float(((num / (mu + denom)) ** 2).sum())

        if total_p(0.0) <= total_power:
            mu = 0.0
        else:
            lo, hi = 0.0, 1.0
            while total_p(hi) > total_power:
                hi *= 2.0
                if hi > 1e30:
                    break
            for _bi in range(80):
                mid = 0.5 * (lo + hi)
                if total_p(mid) > total_power:
                    lo = mid
                else:
                    hi = mid
            mu = hi

        p_new = (num / (mu + denom)) ** 2
        p_new = p_new.clamp(min=0.0)
        # Renormalize for any drift from the bisection tolerance.
        p_new = p_new * (total_power / p_new.sum().clamp(min=1e-30))

        if (p_new - p).abs().max().item() < tol * total_power:
            p = p_new
            break
        p = p_new

    return p