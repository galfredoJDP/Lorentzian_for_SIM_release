"""
T-Parameter Cascade Framework for Stacked Intelligent Metasurfaces

Implements the transfer scattering parameter (T-parameter) formulation from
Yahya et al. that captures interlayer reflections and Fabry-Perot resonances.

References:
    - Yahya et al. (2025): T-parameter formulation for SIM
    - Nerini & Clerckx (2024): S-parameter cascade framework
"""

import torch
import numpy as np
from typing import List, Tuple


def regularized_inv(M: torch.Tensor, rcond: float = 1e-6) -> torch.Tensor:
    """Compute matrix inverse via LU solve in float64.

    The T-parameter sub-blocks are always full-rank (all spatial modes
    propagate through physical metasurface layers), so a direct solve is
    both faster (~4x vs SVD) and more accurate than SVD with rcond clipping.
    """
    orig_dtype = M.dtype
    M64 = M.to(torch.complex128)
    I = torch.eye(M64.shape[0], dtype=torch.complex128, device=M.device)
    result = torch.linalg.solve(M64, I)
    return result.to(orig_dtype)


class TParameterCascade:
    """
    T-Parameter cascade for physically consistent SIM modeling.

    Assembles the end-to-end channel via:
        T_I = G^[1] P^[1] G^[2] P^[2] ... P^[L-1] G^[L]

    where:
        G^[ℓ] ∈ C^{2N×2N}: Layer T-parameter matrix (from per-element T, R)
        P^[ℓ] ∈ C^{2N×2N}: Medium T-parameter matrix (from RS kernel W)

    The end-to-end channel is:
        H = H_RI · (T_{I,22})^{-1} · H_IT

    where T_{I,22} is the (2,2) block of T_I.
    """

    def __init__(self, N: int, L: int, device: str = 'cpu'):
        """
        Initialize T-parameter cascade.

        Args:
            N: Number of meta-atoms per layer
            L: Number of layers
            device: Computation device
        """
        self.N = N
        self.L = L
        self.device = device

    def build_layer_tparam(self, T: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """
        Build layer T-parameter matrix G^[ℓ] from per-element T, R.

        Standard S-to-T conversion for symmetric reciprocal 2-port:
            G_11 = (T² - R²) / T
            G_12 = R / T
            G_21 = -R / T
            G_22 = 1 / T

        Args:
            T: Per-element transmission coefficients, shape (N,) complex
            R: Per-element reflection coefficients, shape (N,) complex

        Returns:
            G: Layer T-parameter matrix, shape (2N, 2N) complex
        """
        N = T.shape[0]

        G_11_diag = (T**2 - R**2) / T
        G_12_diag = R / T
        G_21_diag = -R / T
        G_22_diag = 1 / T

        G = torch.zeros((2*N, 2*N), dtype=torch.complex128, device=self.device)

        G[:N, :N] = torch.diag(G_11_diag)
        G[:N, N:] = torch.diag(G_12_diag)
        G[N:, :N] = torch.diag(G_21_diag)
        G[N:, N:] = torch.diag(G_22_diag)

        return G

    def build_medium_tparam(self, W: torch.Tensor) -> torch.Tensor:
        """
        Build medium T-parameter matrix P^[ℓ] from RS propagation kernel.

        P^[ℓ] = blkdiag((W^[ℓ+1])^T, (W^[ℓ+1])^{-1})

        Args:
            W: Rayleigh-Sommerfeld propagation matrix, shape (N, N) complex

        Returns:
            P: Medium T-parameter matrix, shape (2N, 2N) complex
        """
        N = W.shape[0]

        W_T = W.T
        W_inv = regularized_inv(W)

        P = torch.zeros((2*N, 2*N), dtype=torch.complex128, device=self.device)
        P[:N, :N] = W_T
        P[N:, N:] = W_inv

        return P

    def cascade(self, G_list: List[torch.Tensor],
                P_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute the full T-parameter cascade.

        T_I = G^[1] P^[1] G^[2] P^[2] ... P^[L-1] G^[L]

        Args:
            G_list: List of L layer T-parameter matrices, each (2N, 2N)
            P_list: List of L-1 medium T-parameter matrices, each (2N, 2N)

        Returns:
            T_I: Full cascade T-parameter matrix, shape (2N, 2N)
        """
        L = len(G_list)
        assert len(P_list) == L - 1, f"Need L-1={L-1} P matrices, got {len(P_list)}"

        T_I = G_list[0]

        for ell in range(1, L):
            T_I = T_I @ P_list[ell - 1] @ G_list[ell]

        return T_I

    def extract_sim_response(self, T_I: torch.Tensor) -> torch.Tensor:
        """
        Extract SIM response Ψ from cascade T-parameter.

        Ψ = (T_{I,22})^{-1}

        Args:
            T_I: Full cascade T-parameter matrix, shape (2N, 2N)

        Returns:
            Psi: SIM response matrix, shape (N, N)
        """
        N = self.N
        T_I_22 = T_I[N:, N:]
        Psi = regularized_inv(T_I_22)
        return Psi

    def compute_channel(self, T_I: torch.Tensor,
                        H_RI: torch.Tensor,
                        H_IT: torch.Tensor) -> torch.Tensor:
        """
        Compute end-to-end channel from T-parameter cascade.

        H = H_RI · (T_{I,22})^{-1} · H_IT

        Args:
            T_I: Full cascade T-parameter matrix, shape (2N, 2N)
            H_RI: Channel from SIM last layer to receivers, shape (K, N)
            H_IT: Channel from transmitters to SIM first layer, shape (N, M)

        Returns:
            H: End-to-end channel, shape (K, M)
        """
        Psi = self.extract_sim_response(T_I)
        H = H_RI @ Psi @ H_IT
        return H

    def cascade_to_Psi(self, T_list: List[torch.Tensor],
                       R_list: List[torch.Tensor],
                       W_list: List[torch.Tensor]) -> torch.Tensor:
        """Build the full T-parameter cascade and extract Ψ = (T_{I,22})^{-1}.

        Args:
            T_list: L per-layer transmission tensors, each (N,)
            R_list: L per-layer reflection tensors, each (N,)
            W_list: L-1 Rayleigh-Sommerfeld propagation matrices, each (N, N)

        Returns:
            Psi: SIM response matrix, shape (N, N)
        """
        G_list = [self.build_layer_tparam(T, R) for T, R in zip(T_list, R_list)]
        P_list = [self.build_medium_tparam(W) for W in W_list]
        T_I = self.cascade(G_list, P_list)
        return self.extract_sim_response(T_I)

    def forward(self, T_list: List[torch.Tensor],
                R_list: List[torch.Tensor],
                W_list: List[torch.Tensor],
                H_RI: torch.Tensor,
                H_IT: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: build cascade and compute channel.

        Args:
            T_list: List of L per-element transmission tensors, each (N,)
            R_list: List of L per-element reflection tensors, each (N,)
            W_list: List of L-1 RS propagation matrices, each (N, N)
            H_RI: Channel from SIM last layer to receivers, shape (K, N)
            H_IT: Channel from transmitters to SIM first layer, shape (N, M)

        Returns:
            Tuple of (H, Psi):
                H: End-to-end channel, shape (K, M)
                Psi: SIM response matrix, shape (N, N)
        """
        L = len(T_list)

        G_list = [self.build_layer_tparam(T_list[ell], R_list[ell]) for ell in range(L)]
        P_list = [self.build_medium_tparam(W_list[ell]) for ell in range(L - 1)]

        T_I = self.cascade(G_list, P_list)
        Psi = self.extract_sim_response(T_I)
        H = H_RI @ Psi @ H_IT

        return H, Psi


def verify_t_r_properties(T: torch.Tensor, R: torch.Tensor,
                          tolerance: float = 1e-6) -> dict:
    """
    Verify physical properties of T, R coefficients.

    Checks:
        1. |T|² + |R|² ≤ 1 (power conservation with absorption)
        2. No NaN or Inf values
    """
    results = {}

    power_sum = torch.abs(T)**2 + torch.abs(R)**2
    results['power_conservation'] = torch.all(power_sum <= 1 + tolerance).item()
    results['max_power_sum'] = torch.max(power_sum).item()
    results['absorption'] = (1 - power_sum).mean().item()

    results['no_nan'] = not (torch.isnan(T).any() or torch.isnan(R).any())
    results['no_inf'] = not (torch.isinf(T).any() or torch.isinf(R).any())

    return results