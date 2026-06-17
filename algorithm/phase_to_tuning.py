"""Map ideal unit-modulus phases to Lorentzian tuning ratios.

Two mappings are provided, each per-atom independent:

1. nearest_phase  - r* = argmin_{r > 0} |arg(t(r)) - theta*| (mod 2 pi).
   Matches the angle, ignores amplitude.
2. nearest_euclid - r* = argmin_{r > 0} |t(r) - exp(j theta*)|.
   Matches the full complex value (closest point on the Lorentzian arc to the
   unit-modulus reference).

Both are 1-D problems per atom; we tabulate t(r) on a fine grid and pick the
best r for each desired phase. Vectorized over (L, N).

Usage:
    from algorithm.phase_to_tuning import build_lorentzian_grid, map_phases
    grid_r, grid_t = build_lorentzian_grid(sim, num=2001, r_max=10.0)
    r = map_phases(theta, grid_r, grid_t, criterion='phase')
"""

from __future__ import annotations

import numpy as np
import torch

from core.physical_sim import PhysicalSIM


def build_lorentzian_grid(sim: PhysicalSIM,
                          num: int = 4001,
                          r_min: float = 1e-2,
                          r_max: float = 10.0
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample t(r) on a log-spaced grid of r > 0.

    Returns (grid_r, grid_t) with grid_r shape (num,) and grid_t shape (num,).
    The grid is shared across all atoms (Lorentzian curve is the same).
    """
    grid_r = torch.from_numpy(np.geomspace(r_min, r_max, num)).float()
    with torch.no_grad():
        # Coupled Huygens: r drives both ee and mm together (single varactor).
        t = sim.meta_atom.transmission_coefficient_coupled(
            grid_r, grid_r, sim.k_0).to(torch.complex64)
    return grid_r, t


def map_phases(theta: torch.Tensor,
               grid_r: torch.Tensor,
               grid_t: torch.Tensor,
               criterion: str = 'phase') -> torch.Tensor:
    """Find r in grid_r minimizing the chosen distance to e^{j theta}.

    Args:
        theta:     real tensor, any shape; values modulo 2*pi.
        grid_r:    1-D tensor of candidate r > 0.
        grid_t:    1-D tensor of t(r) values matching grid_r.
        criterion: 'phase'  -> minimize wrapped phase difference.
                   'euclid' -> minimize |t - e^{j theta}|.

    Returns:
        r_star with the same shape as theta (best r per element).
    """
    target = torch.exp(1j * theta.to(torch.complex64))             # shape (...,)
    flat_target = target.reshape(-1, 1)                            # (P, 1)

    if criterion == 'phase':
        diff = torch.angle(flat_target * grid_t.conj()).abs()      # (P, num)
    elif criterion == 'euclid':
        diff = (flat_target - grid_t).abs()                        # (P, num)
    else:
        raise ValueError(f"unknown criterion: {criterion}")

    idx = diff.argmin(dim=1)
    r_flat = grid_r[idx]
    return r_flat.reshape(theta.shape)
