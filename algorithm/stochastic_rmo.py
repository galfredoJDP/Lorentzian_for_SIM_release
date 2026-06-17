"""Stochastic block-coordinate Riemannian optimizer on the torus T^n.

Same setting as `RiemannianBFGS` (maximize sum rate over angles on a flat
torus with retraction `_wrap`), but each iteration only moves a random
subset of meta-atoms — the remaining coordinates are held fixed.

Why steepest descent (not BFGS) for v1: the active block changes every
iteration, so a full-dim inverse Hessian estimate accumulates stale
curvature for coordinates that haven't moved. Block-restricted BFGS
would require per-block bookkeeping; we leave that as a v2 once the
masked-direction baseline is understood.

The gradient is still computed with a full autograd backward through
`forward_fn` — see comment in `_masked_gradient`. Stochastic block
selection here changes the *direction*, not the gradient cost.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch

from core.channel_cascade import compute_sum_rate


def _wrap(x: torch.Tensor) -> torch.Tensor:
    """Map every entry of x into (-π, π]."""
    return torch.remainder(x + np.pi, 2 * np.pi) - np.pi


class StochasticRMO:
    """Stochastic block-coordinate steepest descent on T^n with Armijo.

    Each iteration:
      1. Compute full Euclidean gradient g of −SR via autograd.
      2. Sample `block_size` indices S ⊂ {0, …, n−1} uniformly at random.
      3. Build masked direction d with d[i] = −g[i] for i in S, else 0.
      4. Backtracking + Armijo line search along d.
      5. Retract: x ← wrap(x + α·d).

    Stopping: full-gradient norm below `tolerance` or `max_iter` reached.
    Note this is a global criterion — the block doesn't change the norm
    we test, only the direction we step in.
    """

    def __init__(self,
                 block_size: int,
                 max_iter: int = 200,
                 tolerance: float = 1e-7,
                 ls_max: int = 30,
                 ls_c1: float = 1e-4,
                 ls_tau: float = 0.5,
                 seed: Optional[int] = None,
                 verbose: bool = False) -> None:
        """
        Args:
            block_size: number of meta-atoms updated per iteration
                (must satisfy 1 ≤ block_size ≤ n where n = x.numel()).
            max_iter: total iterations.
            tolerance: stop when ||full grad|| < tolerance.
            ls_max: max backtracking steps per line search.
            ls_c1: Armijo sufficient-decrease constant.
            ls_tau: backtracking shrinkage factor.
            seed: RNG seed for block sampling (None = nondeterministic).
            verbose: print per-iter log.
        """
        if block_size < 1:
            raise ValueError(f"block_size must be ≥ 1, got {block_size}")
        self.block_size = block_size
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.ls_max = ls_max
        self.ls_c1 = ls_c1
        self.ls_tau = ls_tau
        self.verbose = verbose
        self._gen = torch.Generator()
        if seed is not None:
            self._gen.manual_seed(int(seed))

    # ------------------------------------------------------------------

    def run(self,
            x0: torch.Tensor,
            forward_fn: Callable[[torch.Tensor], torch.Tensor],
            *,
            power_allocation: torch.Tensor,
            noise_power: float) -> dict:
        """Run block-coordinate descent on x ∈ T^n.

        Returns dict with x (final), sum_rate, history (per-iter SR),
        iterations, grad_norm_final, and `block_size`.
        """
        x = _wrap(x0.detach().clone())
        shape = x.shape
        pa = power_allocation
        n = x.numel()
        device, dtype = x.device, torch.float64

        if self.block_size > n:
            raise ValueError(
                f"block_size={self.block_size} exceeds n={n} "
                f"({shape[0]}×{shape[1]} meta-atoms)")

        def _f_and_g(x_t: torch.Tensor):
            # Full backward: getting any subset of ∂SR/∂x costs the same
            # as getting all of it, so we always compute the full gradient
            # and mask afterwards. The "stochastic" part is the direction,
            # not the gradient cost.
            x_req = x_t.detach().clone().requires_grad_(True)
            sr = compute_sum_rate(forward_fn(x_req), pa, noise_power)
            grad, = torch.autograd.grad(sr, x_req)
            return -float(sr.item()), -grad.detach().reshape(-1).to(dtype)

        f, g = _f_and_g(x)
        sr_history = [-f]
        if self.verbose:
            print(f"[SRMO] iter   0: SR = {-f:.4f}, "
                  f"block_size = {self.block_size}/{n}")

        for k in range(1, self.max_iter + 1):
            grad_norm = float(torch.linalg.vector_norm(g).item())
            if grad_norm < self.tolerance:
                break

            # Sample block (uniform without replacement) and mask gradient.
            block_idx = torch.randperm(n, generator=self._gen,
                                       device=device)[:self.block_size]
            d = torch.zeros_like(g)
            d[block_idx] = -g[block_idx]
            slope = float((g @ d).item())   # = -||g[block]||² ≤ 0

            # Defensive: if every sampled coordinate has zero gradient,
            # there's nothing to do this iter — resample on the next k.
            if slope == 0.0:
                if self.verbose:
                    print(f"[SRMO] iter {k:3d}: zero block gradient, skip")
                continue

            # Backtracking + Armijo on masked direction.
            alpha = 1.0
            ls_ok = False
            f_new = None
            g_new = None
            x_trial = x
            for _ in range(self.ls_max):
                step = alpha * d
                x_trial = _wrap(x.reshape(-1) + step).reshape(shape)
                f_trial, g_trial = _f_and_g(x_trial)
                if f_trial <= f + self.ls_c1 * alpha * slope:
                    f_new, g_new = f_trial, g_trial
                    ls_ok = True
                    break
                alpha *= self.ls_tau

            if not ls_ok:
                # On line-search failure we keep x, refresh g (it hasn't
                # changed), and try a fresh random block next iter.
                if self.verbose:
                    print(f"[SRMO] iter {k:3d}: line search failed, "
                          f"resample block")
                continue

            x, f, g = x_trial, f_new, g_new
            sr_history.append(-f)
            if self.verbose:
                print(f"[SRMO] iter {k:3d}: SR = {-f:.4f}, "
                      f"||g|| = {grad_norm:.3e}, α = {alpha:.3e}, "
                      f"|S| = {self.block_size}")

        return dict(
            x=x.detach(),
            sum_rate=float(-f),
            history=dict(sr=sr_history),
            iterations=len(sr_history) - 1,
            grad_norm_final=float(torch.linalg.vector_norm(g).item()),
            block_size=self.block_size,
        )
