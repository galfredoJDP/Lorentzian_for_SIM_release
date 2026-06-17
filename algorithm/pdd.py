"""Penalty Dual Decomposition for SIM sum-rate maximization with TV constraint.

Consensus splitting:
    minimize_{r,z}  -SR(r) + lambda * TV(z)
    subject to      r = z,  r,z in [ratio_min, ratio_max]

PDD Augmented Lagrangian (unscaled):
    L(r,z; mu,rho) = -SR(r) + lambda*TV(z) + mu^T(r-z) + (1/(2*rho))||r-z||^2

Key: rho is in the DENOMINATOR — decreasing rho = stronger penalty.

Two variants:
    Algorithm 1 (PDDOptimizer): Adaptive AL/penalty switching (Shi & Hong 2020).
    Algorithm 2 (IPDDOptimizer): Increasing penalty dual decomposition.

References:
    Shi & Hong (2020) "Penalty Dual Decomposition Method for Nonsmooth
    Nonconvex Optimization." IEEE Trans. Signal Processing.
"""

import torch
import numpy as np
from typing import Callable, Optional, Dict

from algorithm.admm import ProximalTV2D


class _PDDBase:
    """Base class for PDD variants — shared helpers and BCD updates."""

    def __init__(self,
                 grad_fn: Callable,
                 grid_side: int,
                 num_layers: int,
                 ratio_min: float,
                 ratio_max: float,
                 lam: float = 100.0,
                 rho_init: float = 1.0,
                 theta1: float = 1.01,
                 max_outer: int = 200,
                 max_inner: int = 5,
                 rho_min: float = 1e-6,
                 eps: float = 1e-4,
                 diagnostic_fn: Optional[Callable] = None,
                 device: str = 'cpu',
                 verbose: bool = True):
        self.grad_fn = grad_fn
        self.N = grid_side * grid_side
        self.num_layers = num_layers
        self.ratio_min = ratio_min
        self.ratio_max = ratio_max
        self.lam = lam
        self.rho_init = rho_init
        self.theta1 = theta1
        self.L_sr = None
        self.max_outer = max_outer
        self.max_inner = max_inner
        self.rho_min = rho_min
        self.eps = eps
        self.diagnostic_fn = diagnostic_fn
        self.device = device
        self.verbose = verbose

        self.prox_tv = ProximalTV2D(grid_side, num_layers, device)

    def _estimate_L_sr(self, r: torch.Tensor, power_alloc,
                       n_samples: int = 5) -> float:
        """Estimate Lipschitz constant of grad SR via finite differences."""
        eps = 1e-3
        L_max = 0.0
        _, g0 = self.grad_fn(r, power_alloc)
        for _ in range(n_samples):
            delta = eps * torch.randn_like(r)
            r2 = (r + delta).clamp(self.ratio_min, self.ratio_max)
            _, g1 = self.grad_fn(r2, power_alloc)
            L_est = torch.norm(g1 - g0).item() / torch.norm(r2 - r).item()
            L_max = max(L_max, L_est)
        if self.verbose:
            print(f"  Estimated L_SR: {L_max:.2f}")
        return L_max

    def _compute_tv(self, params: torch.Tensor) -> float:
        """Squared TV for logging."""
        gs = self.prox_tv.grid_side
        r = params.reshape(self.num_layers, gs, gs)
        dy = r[:, 1:, :] - r[:, :-1, :]
        dx = r[:, :, 1:] - r[:, :, :-1]
        return ((dy ** 2).sum() + (dx ** 2).sum()).item()

    def _r_update(self, r: torch.Tensor, z: torch.Tensor,
                  mu: torch.Tensor, rho: float,
                  power_alloc) -> tuple:
        """Proximal linearized step for r-subproblem.

        Minimize over r: -SR(r) + mu^T r + (1/(2*rho))||r - z||^2
        Gradient: g = -grad_SR(r) + mu + (1/rho)*(r - z)
        Step:     r <- proj(r - g / (theta1 * L1))
        where L1 = L_SR + 1/rho.
        """
        sr_val, grad_sr = self.grad_fn(r, power_alloc)

        g_tilde = -grad_sr + mu + (1.0 / rho) * (r - z)

        L1 = self.L_sr + 1.0 / rho

        step = 1.0 / (self.theta1 * L1)

        r_new = (r - step * g_tilde).clamp(self.ratio_min, self.ratio_max)
        return r_new, sr_val

    def _z_update(self, r: torch.Tensor, mu: torch.Tensor,
                  rho: float) -> torch.Tensor:
        """Proximal TV step for z-subproblem.

        Minimize over z: lambda*TV(z) - mu^T z + (1/(2*rho))||r - z||^2
        Completing the square in z:
            (1/(2*rho))||z - (r + rho*mu)||^2 + lambda*TV(z)  + const
        so v = r + rho*mu, and prox param = lambda*rho.
        """
        v = r + rho * mu
        lam_rho = self.lam * rho
        z = self.prox_tv.solve(v, lam_rho)
        z = z.clamp(self.ratio_min, self.ratio_max)
        return z

    def _sr_at_z(self, z: torch.Tensor, power_alloc) -> float:
        """Evaluate SR at the consensus variable z (for smooth history)."""
        sr_val, _ = self.grad_fn(z, power_alloc)
        return sr_val


class PDDOptimizer(_PDDBase):
    """PDD Algorithm 1 — adaptive AL/penalty switching (Shi & Hong 2020).

    Each outer iteration:
        1. Inner BCD: alternate r/z updates (max_inner passes).
        2. Check constraint violation ||r - z||_inf:
           - If <= eta_k (AL mode): update dual mu, keep rho.
           - Else (penalty mode): keep mu, shrink rho by factor c.
        3. Update eta for next iteration.
    """

    def __init__(self, *args,
                 c: float = 0.5,
                 tau: float = 0.5,
                 eta_init: float = 1.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.c = c
        self.tau = tau
        self.eta_init = eta_init

    def optimize(self, r_init: torch.Tensor,
                 power_alloc) -> Dict:
        """Run PDD Algorithm 1."""
        r = r_init.clone().to(self.device)
        z = r.clone()
        mu = torch.zeros_like(r)
        rho = self.rho_init
        eta = self.eta_init

        if self.L_sr is None:
            self.L_sr = self._estimate_L_sr(r, power_alloc)

        history = dict(sr=[], tv=[], h_inf=[], primal_res=[], rho=[],
                       eta=[], diagnostics=[])

        if self.verbose:
            print("=" * 78)
            print("PDD Optimization — Algorithm 1 (Adaptive AL/Penalty)")
            print("=" * 78)
            print(f"  lam={self.lam:.1f}  rho_init={self.rho_init:.4f}  "
                  f"c={self.c}  tau={self.tau}  eta_init={self.eta_init}")
            print(f"  max_outer={self.max_outer}  max_inner={self.max_inner}  "
                  f"rho_min={self.rho_min:.1e}  eps={self.eps:.1e}")
            print()

        converged = False
        for k in range(self.max_outer):
            # Step 2: Inner BCD — approximately solve AL subproblem
            for _ in range(self.max_inner):
                r, sr_val = self._r_update(r, z, mu, rho, power_alloc)
                z = self._z_update(r, mu, rho)

            # Diagnostic callback
            if self.diagnostic_fn is not None:
                diag = self.diagnostic_fn(r, z, k)
                history['diagnostics'].append(diag)

            # Constraint violation h(z^k) = r - z
            h = r - z
            h_inf = torch.norm(h, p=float('inf')).item()
            primal_res = torch.norm(h).item()

            # Steps 3–8: AL/penalty switching (Table I)
            if h_inf <= eta:
                mode = "AL "
                mu = mu + (1.0 / rho) * h
            else:
                mode = "PEN"
                rho = max(self.c * rho, self.rho_min)
            eta = self.tau * min(eta, h_inf)

            # Log SR at z for smooth history
            sr_z = self._sr_at_z(z, power_alloc)
            tv_val = self._compute_tv(z)

            history['sr'].append(sr_z)
            history['tv'].append(tv_val)
            history['h_inf'].append(h_inf)
            history['primal_res'].append(primal_res)
            history['rho'].append(rho)
            history['eta'].append(eta)

            if self.verbose:
                print(f"PDD  {k:3d} | SR(z) {sr_z:9.4f} | TV {tv_val:.4e} | "
                      f"||h||_inf {h_inf:.3e} | ||h||_2 {primal_res:.3e} | "
                      f"rho {rho:.4f} | eta {eta:.3e} | {mode}")

            if h_inf <= self.eps:
                converged = True
                if self.verbose:
                    print(f"\nPDD converged at iteration {k + 1}  "
                          f"(||h||_inf = {h_inf:.2e} <= eps = {self.eps:.2e})")
                break

        # Final objective
        final_sr = self._sr_at_z(z, power_alloc)
        final_tv = self._compute_tv(z)
        final_obj = final_sr - self.lam * final_tv

        if self.verbose:
            print()
            print(f"Final SR: {final_sr:.4f}  TV: {final_tv:.4e}  "
                  f"Obj: {final_obj:.4f}")
            print("=" * 78)

        return dict(
            optimal_params=r.detach(),
            optimal_z=z.detach(),
            optimal_objective=final_obj,
            final_sr=final_sr,
            final_tv=final_tv,
            iterations=k + 1,
            converged=converged,
            history=history,
        )


class IPDDOptimizer(_PDDBase):
    """PDD Algorithm 2 — Increasing Penalty Dual Decomposition (Shi & Hong 2020).

    Simpler than Algorithm 1: always update dual AND shrink rho.
    Uses gentler contraction (c closer to 1) since penalty increases every step.
    """

    def __init__(self, *args,
                 c: float = 0.9,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.c = c

    def optimize(self, r_init: torch.Tensor,
                 power_alloc) -> Dict:
        """Run IPDD (PDD Algorithm 2)."""
        r = r_init.clone().to(self.device)
        z = r.clone()
        mu = torch.zeros_like(r)
        rho = self.rho_init

        if self.L_sr is None:
            self.L_sr = self._estimate_L_sr(r, power_alloc)

        history = dict(sr=[], tv=[], h_inf=[], primal_res=[], rho=[],
                       diagnostics=[])

        if self.verbose:
            print("=" * 78)
            print("IPDD Optimization — Algorithm 2 (Always Increasing Penalty)")
            print("=" * 78)
            print(f"  lam={self.lam:.1f}  rho_init={self.rho_init:.4f}  "
                  f"c={self.c}")
            print(f"  max_outer={self.max_outer}  max_inner={self.max_inner}  "
                  f"rho_min={self.rho_min:.1e}  eps={self.eps:.1e}")
            print()

        converged = False
        for k in range(self.max_outer):
            # Step 2: Inner BCD — approximately solve AL subproblem
            for _ in range(self.max_inner):
                r, sr_val = self._r_update(r, z, mu, rho, power_alloc)
                z = self._z_update(r, mu, rho)

            # Diagnostic callback
            if self.diagnostic_fn is not None:
                diag = self.diagnostic_fn(r, z, k)
                history['diagnostics'].append(diag)

            # Steps 4–5: Always update dual and decrease rho (Table II)
            h = r - z
            h_inf = torch.norm(h, p=float('inf')).item()
            primal_res = torch.norm(h).item()
            mu = mu + (1.0 / rho) * h
            rho = max(self.c * rho, self.rho_min)

            # Log SR at z for smooth history
            sr_z = self._sr_at_z(z, power_alloc)
            tv_val = self._compute_tv(z)

            history['sr'].append(sr_z)
            history['tv'].append(tv_val)
            history['h_inf'].append(h_inf)
            history['primal_res'].append(primal_res)
            history['rho'].append(rho)

            if self.verbose:
                print(f"IPDD {k:3d} | SR(z) {sr_z:9.4f} | TV {tv_val:.4e} | "
                      f"||h||_inf {h_inf:.3e} | ||h||_2 {primal_res:.3e} | "
                      f"rho {rho:.4f}")

            if h_inf <= self.eps:
                converged = True
                if self.verbose:
                    print(f"\nIPDD converged at iteration {k + 1}  "
                          f"(||h||_inf = {h_inf:.2e} <= eps = {self.eps:.2e})")
                break

        # Final objective
        final_sr = self._sr_at_z(z, power_alloc)
        final_tv = self._compute_tv(z)
        final_obj = final_sr - self.lam * final_tv

        if self.verbose:
            print()
            print(f"Final SR: {final_sr:.4f}  TV: {final_tv:.4e}  "
                  f"Obj: {final_obj:.4f}")
            print("=" * 78)

        return dict(
            optimal_params=r.detach(),
            optimal_z=z.detach(),
            optimal_objective=final_obj,
            final_sr=final_sr,
            final_tv=final_tv,
            iterations=k + 1,
            converged=converged,
            history=history,
        )
