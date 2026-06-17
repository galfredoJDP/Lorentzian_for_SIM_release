"""Circular reparametrization u ↔ r for the Lorentzian SIM.

Optimization variable: u ∈ (-π, π], one per element. Tuning ratio r is
recovered via the principal-branch (max-|T|) inverse on a precomputed
Lorentzian grid, per TWC_redo.tex §III-B, evaluated by **natural cubic
spline** interpolation. The spline is C² so quasi-Newton solvers (BFGS)
see a smooth Hessian — piecewise-linear interp produces gradient kinks
at every grid bin, which derails BFGS's Hessian approximation.

Provides one class:

    CircularParam(meta_atom, k_z, r_min, r_max, n_grid)
        .r_from_u(u)   — autograd-differentiable cubic-spline lookup
        .dr_du(u)      — analytic spline derivative (explicit mode)
        .u_from_r(r)   — non-diff inverse (for initial conditions)
        .wrap(u)       — projection onto (-π, π]
        .coverage()    — diagnostic: how much of (-π, π] the grid spans
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from scipy.linalg import solve_banded


class CircularParam:
    """Principal-branch u ↔ r mapping for a Lorentzian meta-atom.

    Builds a 1-D lookup table by sweeping r on a dense grid, evaluating
    T(r) at normal incidence, and selecting the (u, r) pairs that form
    the principal branch (max |T| at each u).
    """

    def __init__(self, meta_atom, k_z: float,
                 r_min: float = 0.60, r_max: float = 1.05,
                 n_grid: int = 10001) -> None:
        self.meta_atom = meta_atom
        self.k_z = k_z

        # Dense r sweep, all at fp64.
        r_dense = torch.linspace(r_min, r_max, n_grid, dtype=torch.float64)
        with torch.no_grad():
            T = meta_atom.transmission_coefficient(
                r_dense,
                torch.tensor(k_z, dtype=torch.float64,
                             device=meta_atom.device))
        u_dense = torch.angle(T)        # (-π, π]
        amp_dense = torch.abs(T)

        # Principal branch via max-|T| inverse:
        # bin u into [-π, π] and pick the r with largest |T| in each bin.
        # Using a high-resolution sort-and-keep approach.
        order = torch.argsort(u_dense)
        u_sorted = u_dense[order]
        r_sorted = r_dense[order]
        amp_sorted = amp_dense[order]

        # Greedy de-dup: scan in u-order, keep entries strictly greater
        # in u than the previous one; when a tie or near-tie occurs, keep
        # the entry with the larger |T|.
        keep = torch.ones(len(u_sorted), dtype=torch.bool)
        eps_u = 1e-9
        prev = 0
        for i in range(1, len(u_sorted)):
            if (u_sorted[i] - u_sorted[prev]).abs() < eps_u:
                # tie → keep the one with larger |T|
                if amp_sorted[i] > amp_sorted[prev]:
                    keep[prev] = False
                    prev = i
                else:
                    keep[i] = False
            else:
                prev = i

        self._u_grid = u_sorted[keep].clone()    # strictly monotonic
        self._r_grid = r_sorted[keep].clone()

        # Natural cubic-spline second derivatives M_i. Solve the
        # tridiagonal system  h_{i-1} M_{i-1} + 2(h_{i-1}+h_i) M_i +
        # h_i M_{i+1} = 6[(r_{i+1}-r_i)/h_i - (r_i-r_{i-1})/h_{i-1}],
        # with M_0 = M_{n-1} = 0 (natural BC). One-time, ~O(n) cost.
        self._M = self._compute_spline_M()

        self.r_min = float(self._r_grid.min())
        self.r_max = float(self._r_grid.max())
        self.u_min = float(self._u_grid.min())
        self.u_max = float(self._u_grid.max())

    # ------------------------------------------------------------------

    def _compute_spline_M(self) -> torch.Tensor:
        u = self._u_grid.cpu().numpy()
        r = self._r_grid.cpu().numpy()
        n = len(u)
        h = u[1:] - u[:-1]                       # (n-1,)
        # Tridiagonal system on M[1..n-2].
        main_diag = 2.0 * (h[:-1] + h[1:])       # (n-2,)
        off_diag = h[1:-1]                       # (n-3,)
        rhs = 6.0 * ((r[2:] - r[1:-1]) / h[1:]
                     - (r[1:-1] - r[:-2]) / h[:-1])

        ab = np.zeros((3, n - 2))
        ab[0, 1:] = off_diag                     # superdiag
        ab[1, :] = main_diag
        ab[2, :-1] = off_diag                    # subdiag
        M_interior = solve_banded((1, 1), ab, rhs)

        M = np.zeros(n)
        M[1:-1] = M_interior
        return torch.tensor(M, dtype=self._u_grid.dtype,
                            device=self._u_grid.device)

    # ------------------------------------------------------------------

    def coverage(self) -> dict:
        """Diagnostic — how much of (-π, π] is reachable on this branch."""
        span = self.u_max - self.u_min
        return dict(u_min=self.u_min, u_max=self.u_max,
                    span=span, fraction_of_2pi=span / (2 * np.pi))

    def wrap(self, u: torch.Tensor) -> torch.Tensor:
        """Map u back into (-π, π] after a PGA step."""
        return torch.remainder(u + np.pi, 2 * np.pi) - np.pi

    # ------------------------------------------------------------------

    def _segment(self, u: torch.Tensor):
        """Look up segment endpoints for u (clamped to grid range)."""
        u_clamped = u.clamp(self.u_min, self.u_max)
        idx = torch.searchsorted(self._u_grid, u_clamped, right=False)
        idx = idx.clamp(1, len(self._u_grid) - 1)
        u_lo = self._u_grid[idx - 1]
        u_hi = self._u_grid[idx]
        r_lo = self._r_grid[idx - 1]
        r_hi = self._r_grid[idx]
        M_lo = self._M[idx - 1]
        M_hi = self._M[idx]
        return u_clamped, u_lo, u_hi, r_lo, r_hi, M_lo, M_hi

    def r_from_u(self, u: torch.Tensor) -> torch.Tensor:
        """Differentiable u → r via natural cubic-spline interpolation.

        Within segment [u_lo, u_hi]:
            A = (u_hi - u) / h,  B = (u - u_lo) / h,  h = u_hi - u_lo
            r = A·r_lo + B·r_hi + ((A³ - A)·M_lo + (B³ - B)·M_hi) · h²/6
        C² in u, so quasi-Newton methods see a smooth Hessian.
        """
        u_clamped, u_lo, u_hi, r_lo, r_hi, M_lo, M_hi = self._segment(u)
        h = u_hi - u_lo
        A = (u_hi - u_clamped) / h
        B = (u_clamped - u_lo) / h
        return (A * r_lo + B * r_hi
                + ((A ** 3 - A) * M_lo + (B ** 3 - B) * M_hi) * h ** 2 / 6.0)

    def dr_du(self, u: torch.Tensor) -> torch.Tensor:
        """Analytic spline derivative dr/du.

            dr/du = (r_hi - r_lo)/h
                  + h/6 · [(3B² - 1)·M_hi - (3A² - 1)·M_lo]

        Returns 0 outside the grid range (mirrors autograd's clamp grad).
        """
        in_range = (u >= self.u_min) & (u <= self.u_max)
        u_clamped, u_lo, u_hi, r_lo, r_hi, M_lo, M_hi = self._segment(u)
        h = u_hi - u_lo
        A = (u_hi - u_clamped) / h
        B = (u_clamped - u_lo) / h
        slope = ((r_hi - r_lo) / h
                 + h / 6.0 * ((3 * B ** 2 - 1) * M_hi
                              - (3 * A ** 2 - 1) * M_lo))
        return slope * in_range.to(slope.dtype)

    def u_from_r(self, r: torch.Tensor) -> torch.Tensor:
        """Non-differentiable inverse — for initial conditions."""
        r_clamped = r.clamp(self.r_min, self.r_max)
        # The grid r is not necessarily monotonic in r (since principal
        # branch is monotonic in u, not r). Linear-search for the closest
        # r on the principal branch.
        diffs = (self._r_grid.unsqueeze(0) - r_clamped.flatten().unsqueeze(1)).abs()
        idx = diffs.argmin(dim=1)
        return self._u_grid[idx].reshape(r.shape)

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        cov = self.coverage()
        return (f"CircularParam(u_span={cov['span']:.3f} rad "
                f"= {cov['fraction_of_2pi']*100:.1f}% of 2π, "
                f"r ∈ [{self.r_min:.3f}, {self.r_max:.3f}], "
                f"n_grid={len(self._u_grid)})")
