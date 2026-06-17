"""IEEE single-column figure: |T| vs phase (principal branch) on the
left, AO+WMMSE convergence on the right.

Reads results/AO_convergence.npz; the meta-atom is reconstructed from
CONFIG_ATOM at runtime.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from CONFIG import CONFIG_SIM, CONFIG_ATOM
from core import Sim, LorentzianMetaAtom


def _build_T_curve():
    sim = Sim(layers=2, metaAtoms=4,
              layerSpacing=CONFIG_SIM.layer_spacing(2),
              metaAtomSpacing=CONFIG_SIM.ELEMENT_SPACING,
              metaAtomArea=CONFIG_SIM.ELEMENT_AREA,
              wavelength=CONFIG_SIM.WAVELENGTH)
    atom = LorentzianMetaAtom(
        f_p_ee=CONFIG_ATOM.F_P_EE, Q_ee=CONFIG_ATOM.Q_EE,
        f_p_mm=CONFIG_ATOM.F_P_MM, Q_mm=CONFIG_ATOM.Q_MM,
        carrier_freq=sim.frequency,
        f0_ee=CONFIG_ATOM.F0_EE, f0_mm=CONFIG_ATOM.F0_MM,
        extra_poles_ee=list(CONFIG_ATOM.EXTRA_POLES_EE),
        extra_poles_mm=list(CONFIG_ATOM.EXTRA_POLES_MM))
    r = torch.linspace(0.40, 1.40, 5001, dtype=torch.float64)
    k_z = torch.tensor(sim.k_0, dtype=torch.float64)
    with torch.no_grad():
        T = atom.transmission_coefficient(r, k_z)
    amp = torch.abs(T).numpy()
    phase = np.unwrap(torch.angle(T).numpy())
    r_np = r.numpy()
    # Re-center the unwrapped phase so the principal-branch midpoint = 0,
    # keeping the visible 2π-wrap inside [-π, π] on the y-axis.
    branch_mid = 0.5 * (0.60 + 1.05)
    mid_idx = int(np.argmin(np.abs(r_np - branch_mid)))
    phase = phase - phase[mid_idx]
    return r_np, amp, phase


def main():
    results_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'results')
    npz = np.load(os.path.join(results_dir, 'AO_convergence.npz'),
                  allow_pickle=True)

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9, 'axes.labelsize': 10, 'legend.fontsize': 7.5,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'lines.linewidth': 1.5, 'lines.markersize': 3.5,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
    })

    # Wong colorblind-safe palette (Nature 2011): blue, vermillion, bluish green.
    C_AMP = '#0072B2'        # amplitude — blue
    C_PHASE = '#CC79A7'      # phase — reddish purple (high contrast vs blue,
                             #         readable against white, not yellow)
    C_L = {2: '#0072B2', 4: '#D55E00', 8: '#009E73'}  # convergence by L

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(3.5, 2.1),
                                      gridspec_kw=dict(wspace=1.0))

    # --- Left: |T(r)| (left y) and angle(T(r)) (right y), shaded branch.
    r, amp, phase = _build_T_curve()
    branch_lo, branch_hi = 0.60, 1.05
    ax_l.axvspan(branch_lo, branch_hi, alpha=0.15, color='0.6', linewidth=0)
    line_amp, = ax_l.plot(r, amp, color=C_AMP, linewidth=1.4,
                           label=r'$|T(r)|$')
    ax_l.set_xlabel(r'Tuning ratio $r$')
    ax_l.set_ylabel(r'Amplitude')
    ax_l.set_ylim(0.80, 1.02)
    ax_l.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax_l.set_xlim(r[0], r[-1])
    ax_l.grid(True, alpha=0.25, linewidth=0.4)
    ax_l.set_axisbelow(True)

    ax_l_p = ax_l.twinx()
    line_ph, = ax_l_p.plot(r, phase, color=C_PHASE, linewidth=1.4,
                            linestyle='--', label=r'$\angle T(r)$')
    ax_l_p.set_ylabel(r'Phase (rad)')
    ax_l_p.set_ylim(-1.6 * np.pi, 1.6 * np.pi)
    ax_l_p.set_yticks([-np.pi, 0, np.pi])
    ax_l_p.set_yticklabels([r'$-\pi$', '0', r'$\pi$'])

    # Annotate which line goes with which y-axis: circle a point on each
    # curve, then arrow pointing toward its axis.
    amp_idx = int(0.18 * len(r))      # leftish point on amplitude curve
    ax_l.plot(r[amp_idx], amp[amp_idx], 'o',
               markerfacecolor='white', markeredgecolor=C_AMP,
               markersize=7, markeredgewidth=1.4, zorder=5)
    ax_l.annotate('', xy=(r[0], amp[amp_idx]),
                   xytext=(r[amp_idx], amp[amp_idx]),
                   arrowprops=dict(arrowstyle='->', color=C_AMP, lw=1.0,
                                    shrinkA=4, shrinkB=2))

    ph_idx = int(0.30 * len(r))       # low-phase point on the curve
    ax_l_p.plot(r[ph_idx], phase[ph_idx], 'o',
                 markerfacecolor='white', markeredgecolor=C_PHASE,
                 markersize=7, markeredgewidth=1.4, zorder=5)
    ax_l_p.annotate('', xy=(r[-1], phase[ph_idx]),
                     xytext=(r[ph_idx], phase[ph_idx]),
                     arrowprops=dict(arrowstyle='->', color=C_PHASE, lw=1.0,
                                      shrinkA=4, shrinkB=2))

    # --- Right: AO convergence (6 curves) ---
    Ls, Ns = [2, 4, 8], [36, 81]
    style_map = {2: '-', 4: '--', 8: ':'}      # L → linestyle
    marker_map = {36: 's', 81: 'o'}            # N → marker
    sr_max = 0.0
    for L in Ls:
        for N in Ns:
            traj = npz[f'L{L}_N{N}_traj']
            mean = traj.mean(axis=0)
            sr_max = max(sr_max, float(mean.max()))
            iters = np.arange(len(mean))
            mark_every = max(1, len(iters) // 6)
            ax_r.plot(iters, mean,
                      color=C_L[L], linestyle=style_map[L],
                      marker=marker_map[N], markevery=mark_every,
                      markerfacecolor='white', markeredgewidth=0.9)
    ax_r.set_xlabel('Iteration')
    ax_r.set_ylabel('Sum Rate [bps/Hz]')
    ax_r.set_xlim(0, 1000)
    ax_r.set_ylim(0, np.ceil(sr_max / 5) * 5)
    ax_r.grid(True, alpha=0.25, linewidth=0.4)
    ax_r.set_axisbelow(True)

    # Compound legend: linestyle encodes L (greyscale-safe), marker encodes N.
    from matplotlib.lines import Line2D
    L_handles = [Line2D([0], [0], color=C_L[L], linewidth=1.5,
                          linestyle=style_map[L],
                          label=fr'$L{{=}}{L}$') for L in Ls]
    N_handles = [Line2D([0], [0], color='0.3', linestyle='-',
                          marker=marker_map[N],
                          markerfacecolor='white', markeredgewidth=0.9,
                          markersize=3.5,
                          label=fr'$N{{=}}{N}$') for N in Ns]
    leg_r = ax_r.legend(handles=L_handles + N_handles,
                         loc='lower right', framealpha=0.95,
                         edgecolor='0.75', fancybox=False,
                         borderpad=0.25, labelspacing=0.15,
                         handlelength=1.4, handletextpad=0.4,
                         ncol=1, columnspacing=0.5)
    leg_r.get_frame().set_linewidth(0.5)

    fig.tight_layout(pad=0.3)
    ax_l.text(0.5, -0.30, '(a)', transform=ax_l.transAxes,
              ha='center', va='top', fontsize=9)
    ax_r.text(0.5, -0.30, '(b)', transform=ax_r.transAxes,
              ha='center', va='top', fontsize=9)
    pdf_path = os.path.join(results_dir, 'T_amp_vs_phase_AO_combined.pdf')
    png_path = os.path.join(results_dir, 'T_amp_vs_phase_AO_combined.png')
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    fig.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"plot saved -> {pdf_path}")
    print(f"plot saved -> {png_path}")


if __name__ == "__main__":
    main()
