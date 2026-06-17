"""Projected gradient ascent with Armijo backtracking.

One class, two modes — pass exactly one of:
    objective_fn(x) -> scalar tensor       (autograd path)
    gradient_fn(x)  -> (value, gradient)   (explicit gradient path)

Both modes share the same line search, projection, and convergence
test. A future circular-parameter mode (u <-> r reparametrization)
adds no new code: pass an objective_fn defined in u-space plus a
projection that wraps u onto (-pi, pi].
"""

from __future__ import annotations

from typing import Callable, Optional

import torch


class PGA:
    """Projected gradient ascent maximizer with Armijo line search."""

    def __init__(self, *,
                 max_iter: int = 300,
                 tolerance: float = 1e-5,
                 lr_init: float = 1.0,
                 use_backtracking: bool = True,
                 backtrack_c: float = 0.01,
                 backtrack_beta: float = 0.5,
                 backtrack_max_iter: int = 30,
                 projection: Optional[Callable] = None,
                 verbose: bool = False) -> None:
        """
        Args:
            max_iter: maximum outer iterations.
            tolerance: stop when |Δ objective| < tolerance.
            lr_init: step size. Initial value at each iteration if
                backtracking is on; the constant step otherwise.
            use_backtracking: enable Armijo line search. When False, every
                iteration takes a fixed step x_new = P(x + lr_init * grad).
                No accept/reject — useful when comparing two gradient
                sources where line-search differences would confound.
            backtrack_c: Armijo sufficient-increase parameter (in (0, 1)).
            backtrack_beta: step shrinkage factor (in (0, 1)).
            backtrack_max_iter: max shrink steps per iteration.
            projection: optional callable x -> x enforcing constraints
                after each update. Defaults to identity (unconstrained).
            verbose: print per-iteration progress.
        """
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.lr_init = lr_init
        self.use_backtracking = use_backtracking
        self.backtrack_c = backtrack_c
        self.backtrack_beta = backtrack_beta
        self.backtrack_max_iter = backtrack_max_iter
        self.projection = projection or (lambda x: x)
        self.verbose = verbose

    # ------------------------------------------------------------------

    def run(self, x0: torch.Tensor, *,
            objective_fn: Optional[Callable] = None,
            gradient_fn: Optional[Callable] = None) -> dict:
        """Maximize from x0. Provide exactly one of objective_fn / gradient_fn.

        Args:
            x0: initial real-valued parameter tensor.
            objective_fn: x -> scalar tensor (used for value AND gradient
                via autograd backward).
            gradient_fn: x -> (value, gradient_tensor). Both returned.

        Returns:
            dict with keys 'x' (final params), 'objective' (final value),
            'history' (per-iter objective / grad-norm / step-size lists),
            'iterations' (count of accepted steps).
        """
        if (objective_fn is None) == (gradient_fn is None):
            raise ValueError(
                "PGA.run requires exactly one of objective_fn or gradient_fn")

        if objective_fn is not None:
            value_at, value_and_grad = self._autograd_callables(objective_fn)
        else:
            value_at, value_and_grad = self._explicit_callables(gradient_fn)

        x = self.projection(x0.detach().clone())
        history = {'objective': [], 'gradient_norm': [], 'step_size': []}
        prev_val = -float('inf')

        for it in range(self.max_iter):
            val, grad = value_and_grad(x)
            grad_norm_sq = float((grad ** 2).sum())
            history['objective'].append(val)
            history['gradient_norm'].append(grad_norm_sq ** 0.5)

            if self.use_backtracking:
                # Armijo backtracking: shrink eta until
                #   f(P(x + eta*g)) >= f(x) + c * eta * ||g||^2
                eta = self.lr_init
                accepted = False
                x_new = x
                val_new = val
                for _ in range(self.backtrack_max_iter):
                    x_candidate = self.projection(x + eta * grad)
                    val_candidate = value_at(x_candidate)
                    if val_candidate >= val + self.backtrack_c * eta * grad_norm_sq:
                        x_new = x_candidate
                        val_new = val_candidate
                        accepted = True
                        break
                    eta *= self.backtrack_beta

                if not accepted:
                    if self.verbose:
                        print(f"[PGA] iter {it}: backtracking failed, stopping")
                    break
            else:
                # Fixed step. No accept/reject; objective may decrease.
                eta = self.lr_init
                x_new = self.projection(x + eta * grad)
                val_new = value_at(x_new)

            history['step_size'].append(eta)

            if self.verbose:
                print(f"[PGA] iter {it}: val={val_new:.6f}, "
                      f"||g||={grad_norm_sq ** 0.5:.3e}, eta={eta:.3e}")

            if abs(val_new - prev_val) < self.tolerance and it > 0:
                x = x_new
                prev_val = val_new
                break

            x = x_new
            prev_val = val_new

        return {
            'x': x.detach(),
            'objective': prev_val,
            'history': history,
            'iterations': len(history['step_size']),
        }

    # ------------------------------------------------------------------
    # Mode adapters: produce a common (value_at, value_and_grad) interface.
    # ------------------------------------------------------------------

    @staticmethod
    def _autograd_callables(objective_fn: Callable):
        def value_at(x: torch.Tensor) -> float:
            with torch.no_grad():
                return float(objective_fn(x))

        def value_and_grad(x: torch.Tensor):
            x_var = x.detach().clone().requires_grad_(True)
            val_t = objective_fn(x_var)
            val_t.backward()
            return val_t.item(), x_var.grad.detach()

        return value_at, value_and_grad

    @staticmethod
    def _explicit_callables(gradient_fn: Callable):
        # No outer no_grad here: gradient_fn may use autograd internally
        # (e.g. ExplicitChainRuleGradient._psi_bar runs a targeted backward
        # on Psi). We just discard the gradient when only value is needed.
        def value_at(x: torch.Tensor) -> float:
            val, _ = gradient_fn(x)
            return float(val) if not torch.is_tensor(val) else float(val.item())

        def value_and_grad(x: torch.Tensor):
            val, grad = gradient_fn(x)
            v = float(val) if not torch.is_tensor(val) else float(val.item())
            return v, grad

        return value_at, value_and_grad