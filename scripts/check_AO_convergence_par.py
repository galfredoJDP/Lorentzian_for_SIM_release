"""u-RMO + WMMSE AO convergence sweep — sawtooth trajectory.

Runs the alternating optimization manually so the trajectory captures
both the BFGS climbs and the WMMSE jumps. Output:
    results/AO_convergence.npz
        L{L}_N{N}_traj   (SEEDS, max_len) padded SR trajectories
        L{L}_N{N}_marks  (SEEDS,) object array of per-trial AO-mark indices

To render the published IEEE figure from this .npz, run:
    scripts/plot_T_amp_vs_phase_AO_combined.py
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def _worker(args):
    seed, L, N, K, M, ao_rounds, rmo_iter = args

    import torch
    from CONFIG import CONFIG_SIM, CONFIG_ATOM, CONFIG_CH
    from core import Sim, LorentzianMetaAtom, ChannelCascade, compute_sum_rate
    from core.channel import generate_user_positions, generate_H_RI
    from algorithm.circular_param import CircularParam
    from algorithm.rmo import RMO
    from algorithm.power_allocation import wmmse_power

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
    circ = CircularParam(atom, sim.k_0, r_min=0.60, r_max=1.05, n_grid=20001)

    _, distances = generate_user_positions(K, CONFIG_CH.ROOM_SIDE,
                                            CONFIG_CH.MIN_USER_DISTANCE, rng)
    H_RI = generate_H_RI(K, N, distances, rng, **CONFIG_CH.channel_kwargs())

    cascade = ChannelCascade(sim, atom, H_RI, sim.H_IT)
    total_power = CONFIG_CH.total_power_watts(30.0)
    noise_power = CONFIG_CH.noise_power_watts()
    p = torch.ones(K, dtype=torch.float64) * (total_power / K)
    u = (torch.rand(L, N) * 2 - 1) * np.pi

    def forward(x):
        return cascade.H_eff(circ.r_from_u(x))

    rmo = RMO(max_iter=rmo_iter, tolerance=1e-7, max_restarts=5, verbose=False)
    traj = []
    ao_marks = []
    for ao in range(ao_rounds):
        out = rmo.run(u, forward,
                      power_allocation=p, noise_power=noise_power)
        u = out['x']
        traj.extend(out['history']['sr'])

        with torch.no_grad():
            H_eff = forward(u)
        p = wmmse_power(H_eff, noise_power, total_power, num_iter=50)

        with torch.no_grad():
            sr_post = compute_sum_rate(forward(u), p, noise_power).item()
        ao_marks.append(len(traj))
        traj.append(sr_post)

    return dict(seed=seed, L=L, N=N,
                traj=np.asarray(traj, dtype=np.float64),
                ao_marks=np.asarray(ao_marks, dtype=np.int64))


def pad_to_length(seq, length):
    a = np.asarray(seq, dtype=np.float64)
    if len(a) >= length:
        return a[:length]
    pad = np.full(length - len(a), a[-1] if len(a) else 0.0)
    return np.concatenate([a, pad])


def main():
    # --- Configuration -------------------------------------------------
    # Edit these constants to change the sweep.
    K          = 4              # users
    M          = 4              # BS antennas
    SEEDS      = 100            # Monte-Carlo trials per (L, N)
    AO_ROUNDS  = 8              # alternating RMO + WMMSE rounds
    RMO_ITER   = 300            # BFGS inner iters per RMO call
    LS         = [2, 4, 8]      # layer counts to sweep
    NS         = [36, 81]       # atoms per layer to sweep
    PARALLEL   = True           # Parallelization only verified on Apple Silicon
    N_WORKERS  = os.cpu_count() or 4
    # -------------------------------------------------------------------

    print(f"[size]   K={K}, M={M}, L ∈ {LS}, N ∈ {NS}")
    print(f"[sweep]  {SEEDS} seeds × {AO_ROUNDS} AO rounds × {RMO_ITER} RMO iters")
    n_jobs = len(LS) * len(NS) * SEEDS
    print(f"[run]    {'parallel, ' + str(N_WORKERS) + ' workers' if PARALLEL else 'serial'}, "
          f"{n_jobs} total jobs")

    jobs = [(seed, L, N, K, M, AO_ROUNDS, RMO_ITER)
            for L in LS for N in NS for seed in range(SEEDS)]
    raw = {(L, N): {'traj': [None] * SEEDS, 'marks': [None] * SEEDS}
           for L in LS for N in NS}

    def _record(r):
        raw[(r['L'], r['N'])]['traj'][r['seed']]  = r['traj']
        raw[(r['L'], r['N'])]['marks'][r['seed']] = r['ao_marks']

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

    padded = {}
    for (L, N), d in raw.items():
        max_len = max(len(t) for t in d['traj'])
        padded[(L, N)] = np.stack([pad_to_length(t, max_len) for t in d['traj']])

    print(f"\n{'L':>3} {'N':>3} {'final SR (mean)':>16}")
    print("-" * 30)
    for L in LS:
        for N in NS:
            print(f"{L:>3} {N:>3} {padded[(L, N)][:, -1].mean():>16.3f}")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'results')
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, 'AO_convergence.npz')

    save_kwargs = {}
    for (L, N) in padded:
        save_kwargs[f'L{L}_N{N}_traj']  = padded[(L, N)]
        save_kwargs[f'L{L}_N{N}_marks'] = np.array(raw[(L, N)]['marks'],
                                                    dtype=object)
    np.savez(npz_path, **save_kwargs)
    print(f"trajectories saved -> {npz_path}")


if __name__ == "__main__":
    main()
