"""Dense-lattice cascade composers — sparse-tunable wrapper.

DenseChannelCascade        — scalar RS cascade
DenseChannelCascadeVector  — vector RS cascade with U_z accounting

Both accept r_tunable of shape (L, n_tunable) and internally scatter
it into the full r vector of length sim.metaAtoms, holding passive
indices at ``passive_r`` (default 1.0). All other behavior matches the
non-dense composers in core.channel_cascade.

Uses composition (wraps a non-dense composer) rather than inheritance
to avoid double-expansion when the inner composer calls self.H_eff
recursively.
"""

from __future__ import annotations

import torch

from .channel_cascade import ChannelCascade, ChannelCascadeVector
from .meta_atom import LorentzianMetaAtom
from .sim import Sim


def _expand_r(r_tunable: torch.Tensor,
              tunable_indices: torch.Tensor,
              n_dense: int,
              passive_r: float) -> torch.Tensor:
    """Scatter r_tunable (L, n_tunable) → r_full (L, n_dense). Passive
    positions hold ``passive_r``. Differentiable in r_tunable via
    advanced indexing on an out-of-place tensor."""
    L = r_tunable.shape[0]
    out = r_tunable.new_full((L, n_dense), float(passive_r))
    out = out.clone()
    out[:, tunable_indices] = r_tunable
    return out


class DenseChannelCascade:
    """Scalar RS cascade with sparse-tunable / dense-passive atoms."""

    def __init__(self, sim: Sim, meta_atom: LorentzianMetaAtom,
                 H_RI: torch.Tensor, H_IT: torch.Tensor,
                 tunable_indices: torch.Tensor, passive_r: float = 1.0):
        self._inner = ChannelCascade(sim, meta_atom, H_RI, H_IT)
        self.sim = sim
        self.tunable_indices = tunable_indices.to(sim.device)
        self.passive_r = float(passive_r)
        self.n_tunable = int(tunable_indices.numel())
        self.n_dense = sim.metaAtoms

    def expand_r(self, r_tunable: torch.Tensor) -> torch.Tensor:
        return _expand_r(r_tunable, self.tunable_indices,
                          self.n_dense, self.passive_r)

    def H_eff(self, r_tunable: torch.Tensor) -> torch.Tensor:
        return self._inner.H_eff(self.expand_r(r_tunable))

    def H_eff_coupled(self, r_ee_tunable: torch.Tensor,
                      r_mm_tunable: torch.Tensor) -> torch.Tensor:
        return self._inner.H_eff_coupled(
            self.expand_r(r_ee_tunable), self.expand_r(r_mm_tunable))


class DenseChannelCascadeVector:
    """Vector RS cascade with sparse-tunable / dense-passive atoms."""

    def __init__(self, sim: Sim, meta_atom: LorentzianMetaAtom,
                 H_RI: torch.Tensor, H_IT: torch.Tensor,
                 tunable_indices: torch.Tensor, passive_r: float = 1.0):
        self._inner = ChannelCascadeVector(sim, meta_atom, H_RI, H_IT)
        self.sim = sim
        self.tunable_indices = tunable_indices.to(sim.device)
        self.passive_r = float(passive_r)
        self.n_tunable = int(tunable_indices.numel())
        self.n_dense = sim.metaAtoms

    def expand_r(self, r_tunable: torch.Tensor) -> torch.Tensor:
        return _expand_r(r_tunable, self.tunable_indices,
                          self.n_dense, self.passive_r)

    def H_eff(self, r_tunable: torch.Tensor) -> torch.Tensor:
        return self._inner.H_eff(self.expand_r(r_tunable))

    def H_eff_with_leakage(self, r_tunable: torch.Tensor):
        return self._inner.H_eff_with_leakage(self.expand_r(r_tunable))

    def cascade_state(self, r_tunable: torch.Tensor,
                       antenna_weights: torch.Tensor):
        return self._inner.cascade_state(self.expand_r(r_tunable),
                                          antenna_weights)
