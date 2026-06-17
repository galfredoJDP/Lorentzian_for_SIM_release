"""Closed-form gradient of sum rate w.r.t. ideal-phase SIM (An et al.).

The ideal SIM is the phase-only baseline: Ψ = Θ_L W_{L-1} ... W_1 Θ_1
with Θ_ℓ = diag(exp(j·phase_ℓ)). Per-element gradient computed via
upstream/downstream factorizations U[ℓ], V[ℓ] s.t. G = V[ℓ] · Θ_ℓ · U[ℓ].

Decoupled from the deleted PhysicalBeamformer wrapper; takes channels
directly so callers can plug it into any optimizer.
"""

from __future__ import annotations

import numpy as np
import torch


def explicit_gradient_SS(sim, H_RI: torch.Tensor, H_IT: torch.Tensor,
                         noise_power: float,
                         power_allocation: torch.Tensor):
    """Return grad_fn(phases) -> (sum_rate, gradient).

    Args:
        sim: object exposing `.layers` (L), `.metaAtoms` (N), `.W` (L-1
            propagation matrices, each (N, N) complex), `.device`.
        H_RI: (K, N) SIM-to-receiver channel.
        H_IT: (N, M) antenna-to-SIM channel.
        noise_power: scalar.
        power_allocation: (K,) per-user power.

    Returns:
        grad_fn(phases) -> (sum_rate_value: float, gradient: (L, N) tensor).
    """
    K = H_RI.shape[0]
    N = sim.metaAtoms
    L = sim.layers
    W_list = sim.W
    device = sim.device
    pa = power_allocation.to(device)

    def grad_fn(phases: torch.Tensor):
        phases = phases.detach()
        Theta = [torch.exp(1j * phases[l]) for l in range(L)]

        G = W_list[0] * Theta[0][None, :]
        for layer in range(1, L):
            G = Theta[layer][:, None] * G
            if layer < L - 1:
                G = W_list[layer] @ G

        U = [None] * L
        U[0] = torch.eye(N, dtype=torch.complex128, device=device)
        for l in range(1, L):
            U[l] = W_list[l - 1] @ (Theta[l - 1][:, None] * U[l - 1])

        V = [None] * L
        V[L - 1] = torch.eye(N, dtype=torch.complex128, device=device)
        for l in range(L - 2, -1, -1):
            V[l] = (V[l + 1] * Theta[l + 1][None, :]) @ W_list[l]

        H_eff = H_RI @ G @ H_IT

        H_abs2 = torch.abs(H_eff) ** 2
        signal = pa * torch.abs(torch.diagonal(H_eff)) ** 2
        total_rx = H_abs2 @ pa
        interference = total_rx - signal
        T_k = total_rx + noise_power
        D_k = interference + noise_power
        sinr = signal / D_k
        delta = 1.0 / T_k
        gamma = sinr
        log2e = 1.0 / np.log(2.0)

        sum_rate = torch.sum(torch.log2(1 + sinr)).item()

        gradient = torch.zeros(L, N, device=device)
        k_idx = torch.arange(K, device=device)

        for l in range(L):
            HRI_V = H_RI @ V[l]
            U_HIT = U[l] @ H_IT
            theta_l = Theta[l]

            for n in range(N):
                theta_conj = theta_l[n].conj()
                f_vec = HRI_V[:, n]
                g_vec = U_HIT[n, :]

                product = (theta_conj * H_eff
                           * f_vec.conj()[:, None]
                           * g_vec.conj()[None, :])
                eta = product.imag
                eta_pa = eta * pa[None, :]
                sum_eta_pa = eta_pa.sum(dim=1)
                diag_eta = eta[k_idx, k_idx]

                term = pa * diag_eta - gamma * (sum_eta_pa - pa * diag_eta)
                gradient[l, n] = (2.0 * log2e * (delta * term).sum()).real

        return sum_rate, gradient

    return grad_fn