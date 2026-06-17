"""SR vs L sweep at N=64 — Ideal upper bound, u-RMO, phase mapping.

Each worker fully reconstructs its own Sim/atom/channels from its seed
so nothing complex needs to cross process boundaries. Output:
    results/L_sweep_N64.npz
        Ls, sr_ideal, sr_u, sr_mapped   shape (len(Ls), SEEDS)

To render the published IEEE figure from this .npz, run:
    scripts/plot_L_sweep_compact.py
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def _worker(args):
    seed, L, N, K, M, rmo_iters = args

    import torch
    from CONFIG import CONFIG_SIM, CONFIG_ATOM, CONFIG_CH
    from core import (Sim, LorentzianMetaAtom,
                      ChannelCascade, IdealChannel, compute_sum_rate)
    from core.channel import generate_user_positions, generate_H_RI
    from algorithm.circular_param import CircularParam
    from algorithm.rmo import RMOAlternating

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    sim = Sim(layers=L, metaAtoms=N, M=M,
              layerSpacing=CONFIG_SIM.layer_spacing(L),
              metaAtomSpacing=CONFIG_SIM.ELEMENT_SPACING,
              metaAtomArea=CONFIG_SIM.ELEMENT_AREA,
              antennaSpacing=CONFIG_SIM.ANTENNA_SPACING,
              wavelength=CONFIG_SIM.WAVELENGTH)
    atom = LorentzianMetaAtom(
        f_p_ee=CONFIG_ATOM.F_P_EE, Q_ee=CONFIG_ATOM.Q_EE,
        f_p_mm=CONFIG_ATOM.F_P_MM, Q_mm=CONFIG_ATOM.Q_MM,
        carrier_freq=sim.frequency,
        f0_ee=CONFIG_ATOM.F0_EE, f0_mm=CONFIG_ATOM.F0_MM,
        extra_poles_ee=list(CONFIG_ATOM.EXTRA_POLES_EE),
        extra_poles_mm=list(CONFIG_ATOM.EXTRA_POLES_MM))

    _, distances = generate_user_positions(K, CONFIG_CH.ROOM_SIDE,
                                            CONFIG_CH.MIN_USER_DISTANCE, rng)
    H_RI = generate_H_RI(K, N, distances, rng, **CONFIG_CH.channel_kwargs())

    ideal = IdealChannel(sim, H_RI, sim.H_IT)
    cascade = ChannelCascade(sim, atom, H_RI, sim.H_IT)
    circ = CircularParam(atom, sim.k_0, r_min=0.60, r_max=1.05, n_grid=20001)

    total_power = CONFIG_CH.total_power_watts(30.0)
    noise_power = CONFIG_CH.noise_power_watts()
    init_angle = (torch.rand(L, N) * 2 - 1) * np.pi

    ao_kw = dict(max_ao_rounds=10, ao_tolerance=1e-4,
                 rmo_max_iter=rmo_iters, rmo_tolerance=1e-7,
                 rmo_max_restarts=5, wmmse_iter=50, verbose=False)

    out_ideal = RMOAlternating(**ao_kw).run(
        init_angle.clone(),
        forward_fn=lambda theta: ideal.H_eff(theta),
        total_power=total_power, noise_power=noise_power, K=K)
    out_u = RMOAlternating(**ao_kw).run(
        init_angle.clone(),
        forward_fn=lambda u: cascade.H_eff(circ.r_from_u(u)),
        total_power=total_power, noise_power=noise_power, K=K)

    # Naive baseline: project the ideal-converged θ to nearest principal
    # branch r, then evaluate at the WMMSE power found for the ideal path.
    theta_star = out_ideal['x']
    p_ideal = out_ideal['p']
    u_mapped = circ.wrap(theta_star)
    r_mapped = circ.r_from_u(u_mapped)
    with torch.no_grad():
        sr_mapped = compute_sum_rate(cascade.H_eff(r_mapped), p_ideal,
                                      noise_power).item()

    return dict(seed=seed, L=L,
                sr_ideal=out_ideal['sum_rate'],
                sr_u=out_u['sum_rate'],
                sr_mapped=sr_mapped)


def main():
    # --- Configuration -------------------------------------------------
    # Edit these constants to change the sweep.
    LS         = [2, 3, 4, 5, 6, 8]   # layer counts
    N          = 64                   # atoms per layer (fixed)
    K          = 4                    # users
    M          = 4                    # BS antennas
    SEEDS      = 100                  # Monte-Carlo trials per L
    RMO_ITER   = 1000                 # BFGS iters per RMO call
    PARALLEL   = True                 # Parallelization only verified on Apple Silicon
    N_WORKERS  = os.cpu_count() or 4
    # -------------------------------------------------------------------

    print(f"[size]   N={N}, K={K}, M={M}")
    print(f"[sweep]  L ∈ {LS}, {SEEDS} seeds, {RMO_ITER} BFGS iters")
    n_jobs = len(LS) * SEEDS
    print(f"[run]    {'parallel, ' + str(N_WORKERS) + ' workers' if PARALLEL else 'serial'}, "
          f"{n_jobs} total jobs")

    jobs = [(seed, L, N, K, M, RMO_ITER)
            for L in LS for seed in range(SEEDS)]

    sr_ideal  = np.zeros((len(LS), SEEDS))
    sr_u      = np.zeros((len(LS), SEEDS))
    sr_mapped = np.zeros((len(LS), SEEDS))
    L_to_idx  = {L: i for i, L in enumerate(LS)}

    def _record(r):
        i = L_to_idx[r['L']]
        sr_ideal[i, r['seed']]  = r['sr_ideal']
        sr_u[i, r['seed']]      = r['sr_u']
        sr_mapped[i, r['seed']] = r['sr_mapped']

    def _progress(done, t0):
        if done % max(1, n_jobs // 20) == 0 or done == n_jobs:
            print(f"  {done:4d}/{n_jobs} done ({time.time() - t0:5.1f}s)")

    t0 = time.time()
    if PARALLEL:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            futures = [ex.submit(_worker, job) for job in jobs]
            for done, fut in enumerate(as_completed(futures), 1):
                _record(fut.result()); _progress(done, t0)
    else:
        for done, job in enumerate(jobs, 1):
            _record(_worker(job)); _progress(done, t0)
    print(f"[done]   total {time.time() - t0:.1f}s")

    print(f"\n{'L':>3} {'ideal':>10} {'u-RMO':>10} {'mapped':>10}")
    print("-" * 40)
    for i, L in enumerate(LS):
        print(f"{L:>3} {sr_ideal[i].mean():>10.3f} "
              f"{sr_u[i].mean():>10.3f} {sr_mapped[i].mean():>10.3f}")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'results')
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, 'L_sweep_N64.npz')
    np.savez(npz_path, Ls=np.array(LS),
             sr_ideal=sr_ideal, sr_u=sr_u, sr_mapped=sr_mapped)
    print(f"raw results -> {npz_path}")


if __name__ == "__main__":
    main()
