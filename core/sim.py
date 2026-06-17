"""SIM geometry: positions of meta-atoms and Rayleigh-Sommerfeld
inter-layer propagation matrices.

This module is geometry only. Channel composition (Ψ, H_eff) lives in
core.channel_cascade, element physics (T, R) in core.meta_atom.
"""

import numpy as np
import torch
from typing import List, Union

from .util import findDistance

C_0 = 299_792_458.0


class Sim:
    """Geometry of a Stacked Intelligent Metasurface (SIM).

    Holds:
        layers (L), metaAtoms (N), spacings, wavelength, frequency, k_0
        metaAtomPositions: list of L tensors, each (N, 3)
        W: list of L-1 RS propagation matrices, each (N, N) complex
    """

    def __init__(self, layers: int, metaAtoms: int, layerSpacing: float,
                 metaAtomSpacing: float, metaAtomArea: float, wavelength: float,
                 M: int = None, antennaSpacing: float = None,
                 device: str = 'cpu') -> None:
        self.layers = layers
        self.metaAtoms = metaAtoms
        self.metaAtomArea = metaAtomArea
        self.layerSpacing = layerSpacing
        self.metaAtomsSpacing = metaAtomSpacing
        self.antennaSpacing = (antennaSpacing if antennaSpacing is not None
                                else metaAtomSpacing)
        self.wavelength = wavelength
        self.device = device
        self.frequency = C_0 / wavelength
        self.k_0 = 2 * np.pi / wavelength

        # Convention: antenna plane at z=0, SIM layer i ∈ [0, L-1] at
        # z = (i+1)·layerSpacing, so the last layer sits at L·Δ = SIM_THICKNESS.
        self.metaAtomPositions = self._create_meta_atom_positions()
        self.W = self._compute_RS_matrices()
        # Vector kernels: each layer hop returns (W_xx, W_zx) for x-pol source.
        # W_xx is identical to scalar W; W_zx is the new longitudinal channel.
        self.W_xx, self.W_zx = self._compute_RS_matrices_vector()

        self.M = M
        if M is not None:
            self.antennaPositions = self._create_antenna_positions(M)
            # H_IT[n, m] = RS coupling from antenna m to first-layer atom n.
            self.H_IT = self._rayleighSommerfeld(self.antennaPositions,
                                                  self.metaAtomPositions[0])
            self.H_IT_xx, self.H_IT_zx, _ = self._rayleighSommerfeldVector(
                self.antennaPositions, self.metaAtomPositions[0])
        else:
            self.antennaPositions = None
            self.H_IT = None
            self.H_IT_xx = None
            self.H_IT_zx = None

    def _create_meta_atom_positions(self) -> List[torch.Tensor]:
        """Generate centered planar grids for each layer (N, 3 each)."""
        Nx = int(np.sqrt(self.metaAtoms))
        Ny = int(np.ceil(self.metaAtoms / Nx))

        positions = []
        for layer in range(self.layers):
            z = (layer + 1) * self.layerSpacing
            layer_positions = []
            for ny in range(Ny):
                for nx in range(Nx):
                    if len(layer_positions) >= self.metaAtoms:
                        break
                    x = nx * self.metaAtomsSpacing
                    y = ny * self.metaAtomsSpacing
                    layer_positions.append([x, y, z])

            layer_positions = np.array(layer_positions)
            centroid = layer_positions.mean(axis=0)
            layer_positions = layer_positions - centroid
            layer_positions[:, 2] = z

            positions.append(torch.tensor(layer_positions, dtype=torch.float64,
                                          device=self.device))
        return positions

    def _create_antenna_positions(self, M: int) -> torch.Tensor:
        """Square √M × √M antenna grid at z=0, centered in xy."""
        Mx = int(np.sqrt(M))
        if Mx * Mx != M:
            raise ValueError(f"M={M} must be a perfect square (got Mx={Mx}).")
        positions = np.array([[nx * self.antennaSpacing,
                                ny * self.antennaSpacing, 0.0]
                               for ny in range(Mx) for nx in range(Mx)])
        positions[:, :2] -= positions[:, :2].mean(axis=0)
        return torch.tensor(positions, dtype=torch.float64, device=self.device)

    def _rayleighSommerfeld(self,
                            source_positions: Union[torch.Tensor, np.ndarray],
                            target_positions: Union[torch.Tensor, np.ndarray]
                            ) -> torch.Tensor:
        """RS diffraction kernel between two sets of points.

        W[n, n'] = (A · cos(ξ) / d) · (1/(2π d) - j/λ) · exp(j k d)
        """
        source_np = (source_positions.cpu().numpy()
                     if isinstance(source_positions, torch.Tensor)
                     else source_positions)
        target_np = (target_positions.cpu().numpy()
                     if isinstance(target_positions, torch.Tensor)
                     else target_positions)

        distances = findDistance(target_np, source_np)

        directions = target_np[:, np.newaxis, :] - source_np[np.newaxis, :, :]
        normal = np.array([0, 0, 1])
        cos_xi = np.abs(np.dot(directions, normal)) / (distances + 1e-10)

        k = 2 * np.pi / self.wavelength
        amplitude = ((self.metaAtomArea * cos_xi / distances)
                     * (1 / (2 * np.pi * distances) - 1j / self.wavelength))
        phase = np.exp(1j * k * distances)
        W = amplitude * phase

        return torch.tensor(W, dtype=torch.complex128, device=self.device)

    def _rayleighSommerfeldVector(self,
                                  source_positions: Union[torch.Tensor, np.ndarray],
                                  target_positions: Union[torch.Tensor, np.ndarray]
                                  ) -> tuple:
        """Vector RS diffraction kernel — EIT 2026 Eq. 5a-c.

        Maps a transverse surface current (J_x, J_y) on the source plane to
        the three-component field (U_x, U_y, U_z) at the target plane:

            U_x[m] = Σ_n W_xx[m,n] · J_x[n]
            U_y[m] = Σ_n W_xx[m,n] · J_y[n]      (same kernel by symmetry)
            U_z[m] = Σ_n W_zx[m,n] · J_x[n]  +  W_zy[m,n] · J_y[n]

        Under our e^{+jkR} sign convention W_xx is identical to the scalar
        kernel — the new content is the longitudinal U_z channels W_zx, W_zy
        that capture depolarization and the reactive-near-field component the
        scalar drops. Returned matrices have shape (N_target, N_source).
        """
        source_np = (source_positions.cpu().numpy()
                     if isinstance(source_positions, torch.Tensor)
                     else source_positions)
        target_np = (target_positions.cpu().numpy()
                     if isinstance(target_positions, torch.Tensor)
                     else target_positions)

        distances = findDistance(target_np, source_np)
        directions = target_np[:, np.newaxis, :] - source_np[np.newaxis, :, :]
        R_safe = distances + 1e-10

        # Direction cosines from each source to each target.
        # cos_xi (= z/R) is unsigned because all hops propagate forward (+z);
        # the transverse cosines must be signed since U_z flips sign across
        # the source axis.
        cos_xi = np.abs(directions[..., 2]) / R_safe
        sin_x = directions[..., 0] / R_safe
        sin_y = directions[..., 1] / R_safe

        k = 2 * np.pi / self.wavelength
        common = ((self.metaAtomArea / distances)
                  * (1 / (2 * np.pi * distances) - 1j / self.wavelength)
                  * np.exp(1j * k * distances))

        W_xx = cos_xi * common
        W_zx = sin_x * common
        W_zy = sin_y * common

        to_tensor = lambda M: torch.tensor(M, dtype=torch.complex128,
                                            device=self.device)
        return to_tensor(W_xx), to_tensor(W_zx), to_tensor(W_zy)

    def _compute_RS_matrices(self) -> List[torch.Tensor]:
        """Pre-compute layer-to-layer RS propagation matrices W^[ℓ]."""
        return [self._rayleighSommerfeld(self.metaAtomPositions[layer - 1],
                                         self.metaAtomPositions[layer])
                for layer in range(1, self.layers)]

    def _compute_RS_matrices_vector(self) -> tuple:
        """Pre-compute vector layer-to-layer RS matrices: (W_xx_list, W_zx_list).

        For an x-polarized source on layer ℓ-1, W_xx[ℓ-1] maps J_x to U_x at
        layer ℓ (= scalar W) and W_zx[ℓ-1] maps J_x to U_z at layer ℓ.
        """
        W_xx_list, W_zx_list = [], []
        for layer in range(1, self.layers):
            W_xx, W_zx, _ = self._rayleighSommerfeldVector(
                self.metaAtomPositions[layer - 1],
                self.metaAtomPositions[layer])
            W_xx_list.append(W_xx)
            W_zx_list.append(W_zx)
        return W_xx_list, W_zx_list