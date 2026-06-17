"""
Utility functions for SIM simulation.

Contains:
    - findDistance: Pairwise Euclidean distances
    - rayleighSommerfeld: RS diffraction kernel
    - complex_matmul: MPS-compatible complex matrix multiplication
    - compute_effective_gains: SINR-based effective gains for waterfilling
    - waterfill: Iterative water-filling power allocation
"""

import numpy as np
import torch
from typing import Union


def findDistance(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """
    Calculate pairwise Euclidean distances between all points in d1 and d2.

    Args:
        d1: array of shape (M, 3) - source coordinates
        d2: array of shape (N, 3) - target coordinates

    Returns:
        Array of shape (M, N) containing all pairwise distances
    """
    d1 = np.atleast_2d(d1)
    d2 = np.atleast_2d(d2)

    # Reshape for broadcasting: d1 -> (M, 1, 3), d2 -> (1, N, 3)
    d1_expanded = d1[:, np.newaxis, :]
    d2_expanded = d2[np.newaxis, :, :]

    # Compute pairwise distances: (M, N)
    distances = np.sqrt(np.sum((d1_expanded - d2_expanded)**2, axis=2))

    return distances


def rayleighSommerfeld(source_positions: Union[torch.Tensor, np.ndarray],
                       target_positions: Union[torch.Tensor, np.ndarray],
                       wavelength: float,
                       aperture_area: float,
                       device: str) -> torch.Tensor:
    """
    Compute Rayleigh-Sommerfeld diffraction between source and target points.

    W[n,m] = (A · cos(ξ) / d) · (1/(2πd) - j/λ) · exp(j·k·d)

    Args:
        source_positions: (M, 3) array of source coordinates
        target_positions: (N, 3) array of target coordinates
        wavelength: Operating wavelength in meters
        aperture_area: Meta-atom area in m²
        device: Torch device

    Returns:
        W: (N, M) complex transmission matrix from M sources to N targets
    """
    # Convert to numpy for distance calculation
    source_np = source_positions.cpu().numpy() if isinstance(source_positions, torch.Tensor) else source_positions
    target_np = target_positions.cpu().numpy() if isinstance(target_positions, torch.Tensor) else target_positions

    # Compute pairwise distances (N, M)
    distances = findDistance(target_np, source_np)

    # Compute propagation direction vectors
    source_exp = source_np[np.newaxis, :, :]  # (1, M, 3)
    target_exp = target_np[:, np.newaxis, :]  # (N, 1, 3)

    # Direction vectors: target - source (N, M, 3)
    directions = target_exp - source_exp

    # Normal vector (assume perpendicular to layer, pointing in +z)
    normal = np.array([0, 0, 1])

    # Compute obliquity factor: cos(angle) = dot(direction, normal) / distance
    distances_safe = distances + 1e-10
    cos_xi = np.abs(np.dot(directions, normal)) / distances_safe

    k = 2 * np.pi / wavelength

    # Complex amplitude: (A · cos(ξ) / d) · (1/(2πd) - j/λ)
    amplitude = (aperture_area * cos_xi / distances_safe) * (1 / (2 * np.pi * distances_safe) - 1j / wavelength)

    # Phase term: exp(j·k·d)
    phase = np.exp(1j * k * distances)

    # Full transmission matrix W = amplitude × phase
    W = amplitude * phase

    # Convert to torch tensor
    W = torch.tensor(W, dtype=torch.complex128, device=device)

    return W


def create_antenna_positions(M: int, spacing: float, z: float,
                              device: str = 'cpu') -> torch.Tensor:
    """
    Create rectangular-lattice antenna positions centered at (0, 0, z).

    For perfect squares (4, 9, 16, ...) creates a square grid.
    Otherwise creates the most square rectangular grid possible
    (e.g. 6 → 2×3, 8 → 2×4).

    Args:
        M: Number of antennas
        spacing: Antenna element spacing (meters)
        z: z-coordinate of the antenna plane (meters)
        device: Torch device

    Returns:
        positions: (M, 3) tensor of (x, y, z) coordinates
    """
    Mx = int(np.sqrt(M))
    if Mx * Mx == M:
        My = Mx
    else:
        for Mx in range(int(np.sqrt(M)), 0, -1):
            if M % Mx == 0:
                My = M // Mx
                break

    xs = (np.arange(Mx) - (Mx - 1) / 2.0) * spacing
    ys = (np.arange(My) - (My - 1) / 2.0) * spacing

    positions = []
    for iy in range(My):
        for ix in range(Mx):
            positions.append([xs[ix], ys[iy], z])

    positions = np.array(positions, dtype=np.float64)
    return torch.tensor(positions, dtype=torch.float64, device=device)


def compute_effective_gains(H_eff: torch.Tensor, power_alloc: np.ndarray,
                            noise_power: float, K: int) -> np.ndarray:
    """Effective gains for waterfilling per An et al. IEEE TWC 2025, Eq. (13).

    g_k = |H[k,k]|^2 / (sum_{j!=k} p_j |H[k,j]|^2 + sigma^2)

    Args:
        H_eff: (K, M) effective channel matrix
        power_alloc: (K,) current power allocation
        noise_power: noise power (linear)
        K: number of users

    Returns:
        gains: (K,) effective gains for waterfilling
    """
    H = H_eff.detach().cpu().numpy()
    H_abs2 = np.abs(H) ** 2
    gains = np.empty(K)
    for k in range(K):
        signal_gain = H_abs2[k, k]
        interference_plus_noise = noise_power
        for j in range(K):
            if j != k:
                interference_plus_noise += power_alloc[j] * H_abs2[k, j]
        gains[k] = signal_gain / (interference_plus_noise + 1e-30)
    return gains


def waterfill(effective_gains: np.ndarray, total_power: float,
              K: int) -> np.ndarray:
    """Iterative water-filling power allocation per An et al. Eq. (13).

    p_k = (p_WF - 1/g_k)^+, subject to sum(p) = total_power.

    Args:
        effective_gains: (K,) effective gains from compute_effective_gains
        total_power: total transmit power budget (linear)
        K: number of users

    Returns:
        p: (K,) power allocation
    """
    g = effective_gains.copy()
    active = np.ones(K, dtype=bool)
    for _ in range(K):
        inv_g = 1.0 / (g[active] + 1e-30)
        n_active = int(np.sum(active))
        mu_wf = (total_power + np.sum(inv_g)) / n_active
        p = mu_wf - 1.0 / (g + 1e-30)
        p[~active] = 0.0
        if np.all(p[active] >= 0):
            break
        active[p < 0] = False
        if not np.any(active):
            best = int(np.argmax(effective_gains))
            p = np.zeros(K); p[best] = total_power
            return p
    p[~active] = 0.0
    p = np.maximum(p, 0.0)
    s = p.sum()
    if s > 0:
        p *= total_power / s
    else:
        p = np.ones(K) * total_power / K
    return p


def complex_matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Manual complex matrix multiplication using real operations only.

    Workaround for MPS (Apple Silicon GPU) incomplete complex support.

    Args:
        A: Complex tensor (..., M, K)
        B: Complex tensor (..., K, N)

    Returns:
        C: Complex tensor (..., M, N) = A @ B
    """
    A_real = A.real
    A_imag = A.imag
    B_real = B.real
    B_imag = B.imag

    C_real = A_real @ B_real - A_imag @ B_imag
    C_imag = A_real @ B_imag + A_imag @ B_real

    return torch.complex(C_real, C_imag)