"""Riemannian BFGS on the torus T^n, following Absil et al. 2009.

For the *flat* manifold T^n, the Absil apparatus collapses to:
  - Retraction:        R_x(v) = wrap(x + v)   (mod 2π into (-π, π])
  - Vector transport:  identity (tangent spaces all isomorphic to ℝ^n)
  - Riemannian metric: Euclidean
  - Riemannian gradient: identical to the Euclidean gradient

So the algorithm is plain BFGS with three modifications:

  1. After every line-search step, retract:  x_{k+1} = wrap(x_k + α·d_k).
  2. Secant pair s_k = wrap(x_{k+1} − x_k) — wrap-aware so a step that
     crosses ±π gives the *short* tangent direction, not a 2π jump.
  3. y_k = g_{k+1} − g_k                          (gradients are tangent
                                                    vectors; transport is
                                                    identity, so direct
                                                    subtraction is correct).

Line search: backtracking + Armijo sufficient-decrease. Damped Hessian
update: skip when y·s ≤ 0 (preserves H positive-definite). On a non-
descent direction or repeated line-search failure, reset H_inv = I.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from core.channel_cascade import compute_sum_rate


def _wrap(x: torch.Tensor) -> torch.Tensor:
    """Map every entry of x into (-π, π]."""
    return torch.remainder(x + np.pi, 2 * np.pi) - np.pi


class RiemannianBFGS:
    """Riemannian BFGS on T^n with explicit retraction + wrap-aware secants.

    Maximizes sum rate by minimizing −SR. Mirrors `RMO.run`'s interface
    so it can drop in beside the scipy-BFGS version.
    """

    def __init__(self,
                 max_iter: int = 200,
                 tolerance: float = 1e-7,
                 max_restarts: int = 5,
                 ls_max: int = 30,
                 ls_c1: float = 1e-4,
                 ls_tau: float = 0.5,
                 verbose: bool = False) -> None:
        """
        Args:
            max_iter: total BFGS iterations (across resets).
            tolerance: stop when ||grad SR|| < tolerance.
            max_restarts: how many H_inv resets to allow on line-search
                or non-descent failures.
            ls_max: max backtracking steps per line search.
            ls_c1: Armijo sufficient-decrease constant.
            ls_tau: backtracking shrinkage factor.
            verbose: print iteration log.
        """
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.max_restarts = max_restarts
        self.ls_max = ls_max
        self.ls_c1 = ls_c1
        self.ls_tau = ls_tau
        self.verbose = verbose

    # ------------------------------------------------------------------

    def run(self,
            x0: torch.Tensor,
            forward_fn: Callable[[torch.Tensor], torch.Tensor],
            *,
            power_allocation: torch.Tensor,
            noise_power: float) -> dict:
        """Run RBFGS on x ∈ T^n maximizing SR(forward_fn(x), p, σ²).

        Returns dict with x (final), sum_rate, history (per-iter SR),
        iterations, restarts, and a `grad_norm_final` diagnostic.
        """
        x = _wrap(x0.detach().clone())
        shape = x.shape
        pa = power_allocation
        n = x.numel()
        device, dtype = x.device, torch.float64

        def _f_and_g(x_t: torch.Tensor):
            x_req = x_t.detach().clone().requires_grad_(True)
            sr = compute_sum_rate(forward_fn(x_req), pa, noise_power)
            grad, = torch.autograd.grad(sr, x_req)
            return -float(sr.item()), -grad.detach().reshape(-1).to(dtype)

        f, g = _f_and_g(x)
        sr_history = [-f]
        if self.verbose:
            print(f"[RBFGS] iter   0: SR = {-f:.4f}")

        H_inv = torch.eye(n, dtype=dtype, device=device)
        n_restarts = 0
        ls_failures_in_a_row = 0

        for k in range(1, self.max_iter + 1):
            grad_norm = float(torch.linalg.vector_norm(g).item())
            if grad_norm < self.tolerance:
                break

            d = -(H_inv @ g)
            slope = float((g @ d).item())

            # If H_inv has degenerated (non-descent direction), reset.
            if slope >= 0:
                if n_restarts >= self.max_restarts:
                    break
                H_inv = torch.eye(n, dtype=dtype, device=device)
                d = -g
                slope = float((g @ d).item())
                n_restarts += 1

            # Backtracking + Armijo line search.
            alpha = 1.0
            ls_ok = False
            f_new = None
            g_new = None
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
                ls_failures_in_a_row += 1
                if n_restarts >= self.max_restarts:
                    break
                H_inv = torch.eye(n, dtype=dtype, device=device)
                n_restarts += 1
                continue
            ls_failures_in_a_row = 0

            # Wrap-aware secant pair on the torus.
            s = _wrap((x_trial - x).reshape(-1))
            y = g_new - g
            ys = float((y @ s).item())

            # Damped BFGS update (skip if curvature condition violated).
            if ys > 1e-12 * float(torch.linalg.vector_norm(y) *
                                   torch.linalg.vector_norm(s)):
                rho = 1.0 / ys
                I_n = torch.eye(n, dtype=dtype, device=device)
                left = I_n - rho * torch.outer(s, y)
                right = I_n - rho * torch.outer(y, s)
                H_inv = left @ H_inv @ right + rho * torch.outer(s, s)

            x, f, g = x_trial, f_new, g_new
            sr_history.append(-f)
            if self.verbose:
                print(f"[RBFGS] iter {k:3d}: SR = {-f:.4f}, "
                      f"||g|| = {grad_norm:.3e}, α = {alpha:.3e}")

        return dict(
            x=x.detach(),
            sum_rate=float(-f),
            history=dict(sr=sr_history),
            iterations=len(sr_history) - 1,
            restarts=n_restarts,
            grad_norm_final=float(torch.linalg.vector_norm(g).item()),
        )
