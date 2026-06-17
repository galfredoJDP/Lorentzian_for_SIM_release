"""Compact IEEE single-column L-sweep plot (1/6 column page height).

Reads results/L_sweep_N64.npz (produced by check_L_sweep_N64_par.py)
and renders a 3.5" × 1.6" figure suitable for tight inline placement
in an IEEE letter / Trans column.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    results_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'results')
    data = np.load(os.path.join(results_dir, 'L_sweep_N64.npz'))
    Ls = data['Ls']
    sr_ideal = data['sr_ideal']
    sr_u = data['sr_u']
    sr_mapped = data['sr_mapped']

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

    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    ax.plot(Ls, sr_ideal.mean(axis=1),
            color='#0072B2', linestyle='-',  marker='o',
            markerfacecolor='white', markeredgewidth=1.0,
            label='Ideal UM')
    ax.plot(Ls, sr_u.mean(axis=1),
            color='#D55E00', linestyle='--', marker='s',
            markerfacecolor='white', markeredgewidth=1.0,
            label='Physical')
    ax.plot(Ls, sr_mapped.mean(axis=1),
            color='#009E73', linestyle=':',  marker='^',
            markerfacecolor='white', markeredgewidth=1.0,
            label='Phase mapping')
    ax.set_xlabel(r'Layers $L$')
    ax.set_ylabel('Sum Rate [bps/Hz]')
    ax.set_xticks(Ls)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.set_axisbelow(True)
    leg = ax.legend(loc='lower right', framealpha=0.95, edgecolor='0.75',
                    fancybox=False, borderpad=0.25, labelspacing=0.15,
                    handlelength=1.4, handletextpad=0.4,
                    ncol=3, columnspacing=0.8)
    leg.get_frame().set_linewidth(0.5)
    fig.tight_layout(pad=0.2)

    pdf_path = os.path.join(results_dir, 'L_sweep_N64_compact.pdf')
    png_path = os.path.join(results_dir, 'L_sweep_N64_compact.png')
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"plot saved -> {pdf_path}")
    print(f"plot saved -> {png_path}")


if __name__ == "__main__":
    main()
