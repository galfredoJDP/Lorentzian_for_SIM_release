"""Riemannian BFGS on the torus T^n + AO wrapper with WMMSE power
allocation (Bahingayi et al. Algorithm 1; Absil et al. 2009 for RBFGS).

  RMO            — Riemannian BFGS on the angle torus, fixed power. Thin
                   wrapper around `RiemannianBFGS` for backward-compatible
                   API; existing callers (RMOAlternating, scripts) keep
                   working.
  RMOAlternating — outer AO loop:
                       repeat
                           x ← RMO(x; p)        # phases with p fixed
                           p ← WMMSE(H_eff(x))  # power with phases fixed
                       until convergence

Model-agnostic — the forward_fn determines which problem we solve:
    forward = lambda phases: ideal_channel.H_eff(phases)        — ideal
    forward = lambda u:      channel.H_eff(circ.r_from_u(u))    — Lorentzian on u
Both phases and u live on T^{LN} (mod 2π), so the same RBFGS retraction
(wrap-to-(-π, π]) applies in both cases.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from core.channel_cascade import compute_sum_rate
from algorithm.power_allocation import wmmse_power
from algorithm.riemannian_bfgs import RiemannianBFGS


class RMO:
    """Riemannian BFGS on the angle torus, fixed power allocation.

    Backward-compatible thin wrapper around `RiemannianBFGS` so existing
    callers (`RMOAlternating`, sweep scripts, diagnostic suite) get the
    paper-faithful manifold solver without any code changes.
    """

    def __init__(self,
                 max_iter: int = 200,
                 tolerance: float = 1e-7,
                 max_restarts: int = 5,
                 verbose: bool = False) -> None:
        """
        Args:
            max_iter: total RBFGS iterations.
            tolerance: gradient norm threshold for early stopping.
            max_restarts: H_inv resets allowed on line-search or
                non-descent failures (see `RiemannianBFGS`).
            verbose: print iteration log.
        """
        self._impl = RiemannianBFGS(
            max_iter=max_iter, tolerance=tolerance,
            max_restarts=max_restarts, verbose=verbose)

    def run(self,
            x0: torch.Tensor,
            forward_fn: Callable[[torch.Tensor], torch.Tensor],
            *,
            power_allocation: torch.Tensor,
            noise_power: float) -> dict:
        return self._impl.run(x0, forward_fn,
                              power_allocation=power_allocation,
                              noise_power=noise_power)


class RMOAlternating:
    """RMO + WMMSE alternating optimization (Bahingayi Algorithm 1).

    Each AO round:
        1. Update angle variable x via RMO with current p.
        2. Update power allocation p via WMMSE on H_eff(x).
    Stops when relative SR change < tolerance or max_ao_rounds reached.
    """

    def __init__(self,
                 max_ao_rounds: int = 10,
                 ao_tolerance: float = 1e-4,
                 rmo_max_iter: int = 500,
                 rmo_tolerance: float = 1e-7,
                 rmo_max_restarts: int = 5,
                 wmmse_iter: int = 50,
                 verbose: bool = False) -> None:
        self.max_ao_rounds = max_ao_rounds
        self.ao_tolerance = ao_tolerance
        self.rmo = RMO(max_iter=rmo_max_iter,
                       tolerance=rmo_tolerance,
                       max_restarts=rmo_max_restarts,
                       verbose=False)
        self.wmmse_iter = wmmse_iter
        self.verbose = verbose

    def run(self,
            x0: torch.Tensor,
            forward_fn: Callable[[torch.Tensor], torch.Tensor],
            *,
            total_power: float,
            noise_power: float,
            K: int) -> dict:
        """Run AO from initial angles x0 with equal-power init.

        Returns dict with x, p, sum_rate, ao_history (per-round SR).
        """
        x = x0.detach().clone()
        p = torch.ones(K, dtype=torch.float64) * (total_power / K)

        ao_history = []
        sr_prev = -float('inf')
        for ao in range(self.max_ao_rounds):
            # 1. RMO step on x with current p.
            out = self.rmo.run(x, forward_fn,
                               power_allocation=p,
                               noise_power=noise_power)
            x = out['x']
            sr_after_rmo = out['sum_rate']

            # 2. WMMSE step on p with current x.
            with torch.no_grad():
                H_eff = forward_fn(x)
            p = wmmse_power(H_eff, noise_power, total_power,
                            num_iter=self.wmmse_iter)

            # Evaluate SR at the new (x, p) pair.
            with torch.no_grad():
                sr = compute_sum_rate(forward_fn(x), p, noise_power).item()
            ao_history.append(sr)

            if self.verbose:
                print(f"[AO] round {ao + 1}/{self.max_ao_rounds}: "
                      f"SR(after RMO)={sr_after_rmo:.4f}, "
                      f"SR(after WMMSE)={sr:.4f}")

            if abs(sr - sr_prev) < self.ao_tolerance * abs(sr_prev + 1e-30):
                break
            sr_prev = sr

        return dict(x=x.detach(),
                    p=p.detach(),
                    sum_rate=sr,
                    history=dict(sr=ao_history),
                    ao_rounds=len(ao_history))
