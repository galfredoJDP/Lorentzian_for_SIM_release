"""End-to-end channel composers.

Two composers, both pure functions of their inputs:

  ChannelCascade(sim, meta_atom, H_RI, H_IT)
      H_eff(r)            — Lorentzian SIM, T-only diagonal cascade, k_z = k_0
      H_eff_coupled(r_ee, r_mm)

  IdealChannel(sim, H_RI, H_IT)
      H_eff(phases)       — phase-only SIM (|T| = 1, no cascade)

Plus free receiver-side functions compute_sinr, compute_sum_rate.

For the matched-Huygens design (χ_ee = χ_mm), R = 0 identically and the
T-only diagonal cascade is exactly equivalent to the full T-parameter
cascade — but numerically stable at any L. We use it directly:

    Ψ = diag(T_L) · W_{L-1} · diag(T_{L-1}) · ... · W_1 · diag(T_1)

The chain rule in algorithm.chain_rule_gradient differentiates through
this same cascade, so the composer's output and the chain rule's
gradient are consistent by construction.
"""

from __future__ import annotations

import torch

from .sim import Sim
from .meta_atom import LorentzianMetaAtom


def _diagonal_cascade(T_list, W_list):
    """Build Ψ = diag(T_L) · W_{L-1} · ... · W_1 · diag(T_1).

    Numerically stable at any depth L (no W^{-1} factors anywhere).
    """
    L = len(T_list)
    Psi = W_list[0] * T_list[0][None, :]            # right edge: scale columns
    for ell in range(1, L):
        Psi = T_list[ell][:, None] * Psi             # scale rows by current T
        if ell < L - 1:
            Psi = W_list[ell] @ Psi                  # propagate to next layer
    return Psi


class ChannelCascade:
    """End-to-end channel H_eff = H_RI · Ψ · H_IT through a Lorentzian SIM.

    For the matched-Huygens design R = 0 identically; we use the T-only
    diagonal cascade, which is mathematically equivalent to the full
    T-parameter cascade for that case and numerically stable at any L.
    """

    def __init__(self, sim: Sim, meta_atom: LorentzianMetaAtom,
                 H_RI: torch.Tensor, H_IT: torch.Tensor):
        self.sim = sim
        self.meta_atom = meta_atom
        self.H_RI = H_RI
        self.H_IT = H_IT
        self._k_z = torch.tensor(sim.k_0, dtype=torch.float64, device=sim.device)

    def H_eff(self, r: torch.Tensor) -> torch.Tensor:
        """End-to-end channel (K, M) for tuning ratios r ∈ ℝ^{L×N}."""
        T_list = [self.meta_atom.transmission_coefficient(r[ell], self._k_z)
                  for ell in range(self.sim.layers)]
        Psi = _diagonal_cascade(T_list, self.sim.W)
        return self.H_RI @ Psi @ self.H_IT

    def H_eff_coupled(self, r_ee: torch.Tensor,
                      r_mm: torch.Tensor) -> torch.Tensor:
        """End-to-end channel with independent electric/magnetic tuning."""
        T_list = [self.meta_atom.transmission_coefficient_coupled(
                      r_ee[ell], r_mm[ell], self._k_z)
                  for ell in range(self.sim.layers)]
        Psi = _diagonal_cascade(T_list, self.sim.W)
        return self.H_RI @ Psi @ self.H_IT


class ChannelCascadeVector:
    """Vector RS cascade with per-hop U_z leakage accounting.

    The U_x cascade is identical to scalar (W_xx ≡ scalar W under our
    sign convention). The vector addition is U_z generated at each layer
    plane by the previous-layer transverse current source. Because
    transverse-only meta-atoms don't reabsorb U_z, it represents power
    that left the source but doesn't drive the next stage — effectively
    leaked from the forward cascade.

    Per-hop leakage:
        eta_leak_ℓ = ||U_z_at_ℓ+1||^2 / (||U_x_at_ℓ+1||^2 + ||U_z_at_ℓ+1||^2)

    Cumulative forward transmission efficiency:
        T_eff(r) = ∏_{ℓ=0..L-1} (1 - eta_leak_ℓ(r))

    The effective channel applied to the U_x signal is:
        H_eff_vec(r) = sqrt(T_eff(r)) · H_eff_scalar(r)

    Phase gradients across the meta-atom layer increase eta_leak, which
    increases the gap between scalar (T_eff = 1, lossless cascade
    assumption) and vector models.
    """

    def __init__(self, sim: Sim, meta_atom: LorentzianMetaAtom,
                 H_RI: torch.Tensor, H_IT: torch.Tensor):
        self.sim = sim
        self.meta_atom = meta_atom
        self.H_RI = H_RI
        self.H_IT = H_IT           # = H_IT_xx (transverse coupling, antennas→layer 1)
        self._k_z = torch.tensor(sim.k_0, dtype=torch.float64, device=sim.device)

    def cascade_state(self, r: torch.Tensor, antenna_weights: torch.Tensor):
        """Walk the cascade once, returning per-hop U_x, U_z, and eta_leak.

        antenna_weights: complex (M,) — equivalent transmit signal per antenna
                         (after MISO precoding, before SIM).

        Returns dict with:
          U_x_list:    L+1 tensors of length N (or M for antennas)
                        U_x[0] = H_IT @ antenna_weights, then post-meta-atom
                        sources at each subsequent layer
          U_z_list:    L tensors of length N — longitudinal field per
                        intra-SIM hop and the antenna→layer-1 hop
          eta_leak:    L floats — U_z energy share per hop (in [0, 1))
        """
        L = self.sim.layers
        T_list = [self.meta_atom.transmission_coefficient(r[ell], self._k_z)
                  for ell in range(L)]

        # Hop 0: antennas → layer 1 (vector kernel).
        U_x = self.sim.H_IT_xx @ antenna_weights      # (N,)
        U_z = self.sim.H_IT_zx @ antenna_weights      # (N,)
        U_x_list = [U_x]
        U_z_list = [U_z]
        eta_leak = []
        eta_leak.append(self._eta(U_x, U_z))

        # Walk through SIM layers.
        for ell in range(L - 1):
            J_source = T_list[ell] * U_x_list[-1]     # transverse source on layer ell
            U_x = self.sim.W_xx[ell] @ J_source       # (N,)
            U_z = self.sim.W_zx[ell] @ J_source       # (N,)
            U_x_list.append(U_x)
            U_z_list.append(U_z)
            eta_leak.append(self._eta(U_x, U_z))

        # Final meta-atom transformation on last layer (no more inter-SIM
        # hops after this — H_RI carries the signal to users).
        J_last = T_list[-1] * U_x_list[-1]
        U_x_list.append(J_last)

        return dict(U_x_list=U_x_list, U_z_list=U_z_list,
                    eta_leak=eta_leak, J_last=J_last)

    @staticmethod
    def _eta(U_x: torch.Tensor, U_z: torch.Tensor) -> torch.Tensor:
        pwr_x = (U_x.abs() ** 2).sum()
        pwr_z = (U_z.abs() ** 2).sum()
        return pwr_z / (pwr_x + pwr_z + 1e-30)

    def H_eff(self, r: torch.Tensor) -> torch.Tensor:
        """Scalar U_x channel — identical to ChannelCascade.H_eff."""
        T_list = [self.meta_atom.transmission_coefficient(r[ell], self._k_z)
                  for ell in range(self.sim.layers)]
        Psi = _diagonal_cascade(T_list, self.sim.W)
        return self.H_RI @ Psi @ self.H_IT

    def H_eff_with_leakage(self, r: torch.Tensor) -> tuple:
        """Vector-corrected channel and per-hop diagnostics.

        Probes the cascade with the identity excitation (no precoding) to
        get a source-independent leakage estimate per hop. Returns:
          H_eff_vec  — sqrt(T_eff) · H_eff_scalar  (effective channel)
          T_eff      — scalar in [0, 1], cumulative forward efficiency
          eta_leak   — list of L per-hop U_z energy shares
        """
        H_eff_scalar = self.H_eff(r)
        # Probe: identity antenna excitation, equal-power per antenna.
        M = self.H_IT.shape[1]
        probe = torch.ones(M, dtype=torch.complex128, device=self.sim.device)
        state = self.cascade_state(r, probe)
        eta = torch.stack(state['eta_leak'])
        T_eff = torch.prod(1.0 - eta)
        H_eff_vec = torch.sqrt(T_eff) * H_eff_scalar
        return H_eff_vec, T_eff, eta


class IdealChannel:
    """Phase-only SIM: H_eff = H_RI · Ψ · H_IT with Ψ from unit-modulus phases.

        Ψ = Θ_L W_{L-1} ... W_1 Θ_1,   Θ_ℓ = diag(exp(j·phase_ℓ))
    """

    def __init__(self, sim: Sim, H_RI: torch.Tensor, H_IT: torch.Tensor):
        self.sim = sim
        self.H_RI = H_RI
        self.H_IT = H_IT

    def H_eff(self, phases: torch.Tensor) -> torch.Tensor:
        """End-to-end channel (K, M) for phases ∈ ℝ^{L×N}."""
        L = self.sim.layers
        Psi = self.sim.W[0] * torch.exp(1j * phases[0])[None, :]
        for ell in range(1, L):
            Psi = torch.exp(1j * phases[ell])[:, None] * Psi
            if ell < L - 1:
                Psi = self.sim.W[ell] @ Psi
        return self.H_RI @ Psi @ self.H_IT


def compute_sinr(H_eff: torch.Tensor,
                 power_allocation: torch.Tensor,
                 noise_power: float) -> torch.Tensor:
    """Per-user SINR for a square (K=M) multi-user MISO channel.

    H_eff: (K, K), power_allocation: (K,). Returns (K,) SINR.
    Treats antenna k as the stream for user k — no precoding.
    """
    H_abs2 = torch.abs(H_eff) ** 2
    diag = torch.diagonal(H_eff)
    signal = power_allocation * torch.abs(diag) ** 2
    interference = H_abs2 @ power_allocation - signal
    return signal / (interference + noise_power)


def compute_sinr_zf(H_eff: torch.Tensor,
                    power_allocation: torch.Tensor,
                    noise_power: float) -> torch.Tensor:
    """Per-user SINR for the M > K case using regularized ZF precoding
    with sum-power normalization (TWC/TCOM convention).

      W̃ = H^H (H H^H + α I)^{-1},     α = K σ² / P_total        (Peel 2005)
      β  = √(P_total / Σ_k p_k ||w̃_k||²)                          (sum-power)
      W  = β · W̃,   G = H W

    By construction Σ_k p_k ||w_k||² = P_total, so the configured per-user
    allocation `power_allocation` corresponds to actual TX power on each
    stream. The α regularization keeps the inverse well-conditioned for
    path-loss-scaled channels.

    H_eff: (K, M), power_allocation: (K,). Returns (K,) SINR via the
    effective K×K channel G = H W and the existing compute_sinr formula.
    """
    K = H_eff.shape[0]
    P_total = power_allocation.sum()
    alpha = K * noise_power / P_total
    eye = torch.eye(K, dtype=H_eff.dtype, device=H_eff.device)
    HHt = H_eff @ H_eff.conj().T                                # (K, K)
    W_tilde = H_eff.conj().T @ torch.linalg.solve(
        HHt + alpha * eye, eye)                                  # (M, K)
    col_norm_sq = torch.linalg.vector_norm(W_tilde, dim=0) ** 2  # (K,)
    beta = torch.sqrt(P_total / (power_allocation * col_norm_sq).sum())
    W = beta * W_tilde                                           # (M, K)
    G = H_eff @ W                                                # (K, K)
    return compute_sinr(G, power_allocation, noise_power)


def compute_sum_rate(H_eff: torch.Tensor,
                     power_allocation: torch.Tensor,
                     noise_power: float) -> torch.Tensor:
    """Achievable sum rate (bits/s/Hz). Dispatches on H_eff shape:
      M = K  → per-element SINR (no precoding, legacy path)
      M > K  → regularized ZF precoding
      M < K  → infeasible.
    """
    K, M = H_eff.shape
    if M < K:
        raise ValueError(f"underdetermined channel: M={M} < K={K}")
    if M == K:
        sinr = compute_sinr(H_eff, power_allocation, noise_power)
    else:
        sinr = compute_sinr_zf(H_eff, power_allocation, noise_power)
    return torch.sum(torch.log2(1 + sinr))