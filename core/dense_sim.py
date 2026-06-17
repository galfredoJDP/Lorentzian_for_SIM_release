"""Dense lattice SIM with sparse-tunable atoms.

A standalone helper that constructs a Sim at a denser sub-Nyquist
spacing (e.g. lambda/4) while keeping the same physical aperture as a
coarser tunable layout (lambda/2). The tunable subset stays on the
coarse lattice; the in-between atoms are passive (held at r = 1 by
the cascade composer).

Same number of tunable knobs as the baseline, 4x atoms per layer at
density_factor=2. Passive atoms interpolate the effective surface
current, smoothing the inter-cell phase gradient that drives U_z
leakage in the vector RS cascade.

This module imports from core.sim but does NOT modify it. The cascade
composers in core.dense_cascade consume (sim, tunable_indices).
"""

from __future__ import annotations

import numpy as np
import torch

from .sim import Sim


def make_dense_sim(*,
                   n_tunable: int,
                   density_factor: int = 2,
                   layers: int,
                   tunable_spacing: float,
                   metaAtomArea: float,
                   wavelength: float,
                   layerSpacing: float,
                   M: int = None,
                   antennaSpacing: float = None,
                   sub_nyquist: bool = False,
                   device: str = 'cpu') -> tuple:
    """Construct a dense-lattice Sim and the tunable-atom index mask.

    Two modes selected via ``sub_nyquist``:

    1. ``sub_nyquist=False`` (default) — **grown aperture, same lattice
       spacing**. Tunable atoms remain on a ``tunable_spacing`` grid;
       interleaved passive atoms (also at ``tunable_spacing``) extend
       the surface to ``density_factor× nx_tunable`` per side.
       At density_factor=2 with 7×7 tunable → 13×13 = 169 atoms, 6λ
       aperture (vs 3λ for the 7×7 alone), 49 tunable + 120 dead.

    2. ``sub_nyquist=True`` — **sub-Nyquist refinement, same aperture**.
       Dense lattice at ``tunable_spacing / density_factor``. Smaller
       cells, denser packing, same physical aperture. Cascade scaling
       is fragile across architectures because A_cell differs — use
       only when comparing within a single density.

    Returns:
        sim:              core.sim.Sim instance with the dense atoms.
        tunable_indices:  (n_tunable,) int64 tensor of flattened indices
                          into the dense lattice marking the tunable
                          subset. Use to scatter r_tunable into the full
                          r vector consumed by the cascade.
    """
    nx_t = int(round(np.sqrt(n_tunable)))
    if nx_t * nx_t != n_tunable:
        raise ValueError(
            f'n_tunable={n_tunable} must be a perfect square (got nx_t={nx_t})')

    if sub_nyquist:
        nx_dense = (nx_t - 1) * density_factor + 1
        dense_spacing = tunable_spacing / density_factor
    else:
        # Grow the aperture by repeating the tunable grid at the same
        # spacing; tunable atoms at every density_factor-th position.
        nx_dense = nx_t * density_factor
        dense_spacing = tunable_spacing
    n_dense = nx_dense ** 2

    sim = Sim(layers=layers, metaAtoms=n_dense,
              layerSpacing=layerSpacing,
              metaAtomSpacing=dense_spacing,
              metaAtomArea=metaAtomArea,
              wavelength=wavelength,
              M=M, antennaSpacing=antennaSpacing,
              device=device)

    # Build tunable mask. Sim creates positions in row-major (ny, nx).
    tunable = []
    for jy in range(nx_t):
        for jx in range(nx_t):
            flat = (jy * density_factor) * nx_dense + (jx * density_factor)
            tunable.append(flat)
    tunable_indices = torch.tensor(tunable, dtype=torch.int64, device=device)

    return sim, tunable_indices
