"""Explicit chain-rule gradient of sum rate w.r.t. tuning ratios r.

Forward model — paper TWC_redo §III with k_z = k_0 (normal incidence)
and matched-Huygens (R = 0). The cascade is the T-only diagonal product:

    r → χ_ee, χ_mm  →  T  →  Ψ = diag(T_L) · W_{L-1} · ... · W_1 · diag(T_1)
       →  H_eff = H_RI · Ψ · H_IT  →  R(r)

Each polarization's susceptibility is the *sum* across all Lorentzian
poles (multi-pole supported natively); the same r tunes every pole's
resonance ω_res = r · ω_0.

Backward (Wirtinger / PyTorch convention, where .grad = 2·∂L/∂z̄):

    S5+S6+S7  Targeted autograd through Ψ → H_eff → R produces Ψ̄.
    S4        T̄_ℓ = diag(left_ℓ^H · Ψ̄ · right_ℓ^H), where
                  left_ℓ  = diag(T_L) · W_{L-1} · ... · W_ℓ
                  right_ℓ = W_{ℓ-1} · diag(T_{ℓ-1}) · ... · diag(T_1)
              All factors are N×N (vs the old 2N×2N T-parameter formulation).
    S2        χ̄_q = T̄ · conj(∂T/∂χ_q) for q ∈ {ee, mm}.
    S1-S0     ∂R/∂r = Re(χ̄_ee·conj(dχ_ee/dr) + χ̄_mm·conj(dχ_mm/dr))
              with dχ/dr summed across poles.

Compatible with algorithm.pga.PGA in explicit mode:
    gradient_fn = lambda r: cr.compute_gradient(r, power_allocation)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from core.sim import Sim
from core.meta_atom import LorentzianMetaAtom
from core.equations.eq5_birefringent import eq5b_T
from core.channel_cascade import compute_sum_rate, _diagonal_cascade


class ExplicitChainRuleGradient:
    """Analytic gradient of sum rate w.r.t. r ∈ ℝ^{L×N}.

    The same r tunes both polarizations and (if multi-pole) every pole
    in each polarization. Element-level physics goes through the meta
    atom's pole table (`meta_atom._ee_poles`, `meta_atom._mm_poles`).
    """

    def __init__(self,
                 sim: Sim,
                 meta_atom: LorentzianMetaAtom,
                 H_RI: torch.Tensor,
                 H_IT: torch.Tensor,
                 noise_power: float) -> None:
        self.sim = sim
        self.meta_atom = meta_atom
        self.H_RI = H_RI
        self.H_IT = H_IT
        self.noise_power = noise_power
        self.device = sim.device

        self.N = sim.metaAtoms
        self.L = sim.layers
        self.k_0 = sim.k_0
        self.omega_c = 2 * np.pi * sim.frequency

    # ------------------------------------------------------------------
    # Public API — matches PGA's gradient_fn(x) -> (value, gradient).
    # ------------------------------------------------------------------

    def compute_gradient(self, r: torch.Tensor,
                         power_allocation: torch.Tensor
                         ) -> Tuple[float, torch.Tensor]:
        """Return (sum_rate, ∇_r R) at tuning ratios r."""
        fwd = self._forward_and_store(r)
        (T_list, chi_ee_list, chi_mm_list,
         dchi_ee_dr_list, dchi_mm_dr_list,
         left_products, right_products, Psi) = fwd

        sum_rate, Psi_bar = self._psi_bar(Psi, power_allocation)

        T_bars = self._stage_S4(Psi_bar, left_products, right_products)
        chi_bars = self._stage_S2(T_bars, T_list, chi_ee_list, chi_mm_list)
        gradient = self._stage_S1_S0(chi_bars,
                                     dchi_ee_dr_list, dchi_mm_dr_list, r)
        return sum_rate, gradient.detach()

    # ------------------------------------------------------------------
    # Forward pass with intermediate storage (S0 → Ψ).
    # ------------------------------------------------------------------

    def _forward_and_store(self, r: torch.Tensor):
        ee_poles = self.meta_atom._ee_poles
        mm_poles = self.meta_atom._mm_poles

        T_list = []
        chi_ee_list, chi_mm_list = [], []
        dchi_ee_dr_list, dchi_mm_dr_list = [], []

        for ell in range(self.L):
            chi_ee, dchi_ee_dr = self._sum_pole_chi_dchi(r[ell], ee_poles)
            chi_mm, dchi_mm_dr = self._sum_pole_chi_dchi(r[ell], mm_poles)

            chi_ee_list.append(chi_ee)
            chi_mm_list.append(chi_mm)
            dchi_ee_dr_list.append(dchi_ee_dr)
            dchi_mm_dr_list.append(dchi_mm_dr)

            T = eq5b_T(self.k_0, self.k_0, chi_ee, chi_mm)
            T_list.append(T)

        # Pre-compute left and right partial products of the diagonal
        # cascade.   Ψ = left_1 · diag(T_1) · I  (when right_0 := I), and
        # for each layer ℓ:
        #    left_ℓ  = diag(T_L) · W_{L-1} · diag(T_{L-1}) · ... · W_ℓ
        #    right_ℓ = W_{ℓ-1} · diag(T_{ℓ-1}) · W_{ℓ-2} · ... · W_1 · diag(T_1)
        # so that Ψ = left_ℓ · diag(T_ℓ) · right_ℓ for every ℓ.
        left_products, right_products = self._cascade_products(T_list)
        Psi = left_products[0] * T_list[0][None, :]      # = left_1 · diag(T_1)

        return (T_list, chi_ee_list, chi_mm_list,
                dchi_ee_dr_list, dchi_mm_dr_list,
                left_products, right_products, Psi)

    def _sum_pole_chi_dchi(self, r_layer: torch.Tensor, poles: list):
        """Sum χ and dχ/dr across all poles for a single layer.

        Each pole p = (f_p, Q, f_0) contributes
            χ_p     = ω_p^2 / D_p
            D_p     = ω_res^2 - ω_c^2 + j·(ω_res/Q)·ω_c
            dχ_p/dr = -χ_p · (dD_p/dr) / D_p
            dD_p/dr = 2 r ω_0^2 + j (ω_0/Q) ω_c
        with ω_res = r·ω_0, ω_p = 2π f_p, ω_0 = 2π f_0.
        """
        omega_c = self.omega_c
        chi_total = None
        dchi_dr_total = None
        for f_p, Q, f0 in poles:
            omega_p = 2 * np.pi * f_p
            omega_0 = 2 * np.pi * f0
            omega_res = r_layer * omega_0
            gamma_res = omega_res / Q
            D = omega_res ** 2 - omega_c ** 2 + 1j * gamma_res * omega_c
            chi = omega_p ** 2 / D
            dD_dr = 2 * r_layer * omega_0 ** 2 + 1j * (omega_0 / Q) * omega_c
            dchi_dr = -chi * dD_dr / D
            if chi_total is None:
                chi_total, dchi_dr_total = chi, dchi_dr
            else:
                chi_total = chi_total + chi
                dchi_dr_total = dchi_dr_total + dchi_dr
        return chi_total, dchi_dr_total

    def _cascade_products(self, T_list: List[torch.Tensor]):
        """Build left_ℓ and right_ℓ such that Ψ = left_ℓ · diag(T_ℓ) · right_ℓ.

            left_ℓ  = diag(T_L) · W_{L-1} · diag(T_{L-1}) · ... · W_ℓ
                      (with left_L  = I)
            right_ℓ = W_{ℓ-1} · diag(T_{ℓ-1}) · ... · W_1 · diag(T_1)
                      (with right_1 = I)
        """
        L = self.L
        N = self.N
        W = self.sim.W
        I = torch.eye(N, dtype=W[0].dtype, device=self.device)

        # right[ℓ] = W_{ℓ-1} · diag(T_{ℓ-1}) · ... · W_1 · diag(T_1)
        right = [None] * L
        right[0] = I.clone()                              # ell = 1 in 1-indexed
        for ell in range(1, L):
            # right[ell] (0-indexed for layer ell+1 in 1-indexed)
            # = W_ell · diag(T_ell) · right[ell-1]
            right[ell] = W[ell - 1] @ (T_list[ell - 1][:, None] * right[ell - 1])

        # left[ℓ] = diag(T_L) · W_{L-1} · ... · diag(T_{ℓ+1}) · W_ℓ
        # Recursion (0-indexed): left[ℓ] = left[ℓ+1] · diag(T[ℓ+1]) · W[ℓ]
        # Right-multiply by diag(T[ℓ+1]) means scaling columns by T[ℓ+1],
        # i.e.   left[ℓ+1] * T_list[ℓ+1][None, :].
        left = [None] * L
        left[L - 1] = I.clone()
        for ell in range(L - 2, -1, -1):
            left[ell] = (left[ell + 1] * T_list[ell + 1][None, :]) @ W[ell]

        return left, right

    # ------------------------------------------------------------------
    # Backward stages.
    # ------------------------------------------------------------------

    def _psi_bar(self, Psi: torch.Tensor, power_allocation: torch.Tensor):
        """Targeted autograd: Ψ̄ = ∂R/∂Ψ̄ via H_eff = H_RI · Ψ · H_IT."""
        Psi_ag = Psi.detach().clone().requires_grad_(True)
        H_eff = self.H_RI @ Psi_ag @ self.H_IT
        sr = compute_sum_rate(H_eff, power_allocation, self.noise_power)
        sr.backward()
        return sr.item(), Psi_ag.grad.detach()

    def _stage_S4(self, Psi_bar: torch.Tensor, left_products, right_products):
        """T̄_ℓ = diag(left_ℓ^H · Ψ̄ · right_ℓ^H), one vector per layer."""
        T_bars = []
        for ell in range(self.L):
            LH = left_products[ell].conj().T
            RH = right_products[ell].conj().T
            T_bars.append(torch.diagonal(LH @ Psi_bar @ RH))
        return T_bars

    def _stage_S2(self, T_bars, T_list, chi_ee_list, chi_mm_list):
        """χ̄_ee, χ̄_mm from T̄ via ∂T/∂χ_q (Achouri eq. 5b at k_z = k_0).

        F_1 = 2 + j k_0 χ_ee,  F_2 = 2 k_0 + j k_0² χ_mm
        ∂T/∂χ_ee = k_0³ χ_mm / (F_1 F_2) − j k_0 T / F_1
        ∂T/∂χ_mm = k_0³ χ_ee / (F_1 F_2) − j k_0² T / F_2

        Since R is not part of the forward (matched Huygens), we only
        propagate gradient through T.
        """
        chi_bars = []
        k0 = self.k_0
        k0_sq = k0 ** 2
        k_z = k0

        for ell in range(self.L):
            T_bar = T_bars[ell]
            T_n = T_list[ell]
            chi_ee = chi_ee_list[ell]
            chi_mm = chi_mm_list[ell]

            F1 = 2 + 1j * k_z * chi_ee
            F2 = 2 * k_z + 1j * k0_sq * chi_mm
            inv_F1F2 = 1.0 / (F1 * F2 + 1e-30)

            dT_dchi_ee = k_z * k0_sq * chi_mm * inv_F1F2 - 1j * k_z * T_n / F1
            dT_dchi_mm = k_z * k0_sq * chi_ee * inv_F1F2 - 1j * k0_sq * T_n / F2

            chi_ee_bar = T_bar * torch.conj(dT_dchi_ee)
            chi_mm_bar = T_bar * torch.conj(dT_dchi_mm)
            chi_bars.append((chi_ee_bar, chi_mm_bar))
        return chi_bars

    def _stage_S1_S0(self, chi_bars,
                     dchi_ee_dr_list, dchi_mm_dr_list, r: torch.Tensor):
        """∂R/∂r = Re(χ̄ · conj(dχ/dr)). dχ/dr already includes pole sum."""
        gradient = torch.zeros_like(r)
        for ell in range(self.L):
            chi_ee_bar, chi_mm_bar = chi_bars[ell]
            grad_complex = (chi_ee_bar * torch.conj(dchi_ee_dr_list[ell])
                            + chi_mm_bar * torch.conj(dchi_mm_dr_list[ell]))
            gradient[ell] = grad_complex.real
        return gradient
