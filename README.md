# Physically Consistent SIM — Replication Bundle

Code and data to reproduce the figures in the IEEE WCL submission
"A Physically Consistent Model for Stacked Intelligent Metasurfaces."

## Layout

```
.
├── CONFIG.py            global config (geometry, atom, channel)
├── core/                physics: Sim, LorentzianMetaAtom, T-parameter cascade, channel
├── algorithm/           optimization: RMO, circular parametrization, WMMSE power, etc.
├── scripts/             data generators (check_*) and plot scripts (plot_*)
├── tikz/                LaTeX/TikZ sources for the two schematic figures
└── results/             precomputed .npz inputs and final-figure PDFs
```

## Requirements

- Python 3.11
- `numpy`, `torch` (2.x), `matplotlib`
- Times New Roman font installed (required for IEEE-styled output; falls back to
  DejaVu Serif if absent)

## Figure → script map

| Paper figure | Type | Source |
|---|---|---|
| `cascade_figure_final.pdf` | TikZ schematic | `tikz/cascade_figure.tex` |
| `figure_v3.pdf`            | TikZ schematic | `tikz/figure1_3d.tex` |
| `T_amp_vs_phase_AO_combined.pdf` | Python plot | `scripts/plot_T_amp_vs_phase_AO_combined.py` |
| `L_sweep_N64_compact.pdf`  | Python plot | `scripts/plot_L_sweep_compact.py` |
| `N_sweep_L4_compact.pdf`   | Python plot | `scripts/plot_N_sweep_compact.py` |

The two `tikz/*.tex` files are `standalone` documents — compile with
`pdflatex` (or `latexmk -pdf`) to produce the PDF.

## Reproducing the Python figures

The `.npz` data files in `results/` are already provided, so the plot
scripts can be run directly:

```bash
python scripts/plot_T_amp_vs_phase_AO_combined.py
python scripts/plot_L_sweep_compact.py
python scripts/plot_N_sweep_compact.py
```

Outputs are written back into `results/`.

## Regenerating the data (.npz) files

The data generators run the full RMO/WMMSE alternating optimization
across many seeds and parameter values; expect minutes to hours
depending on CPU count.

```bash
python scripts/check_AO_convergence_par.py   # → results/AO_convergence.npz
python scripts/check_L_sweep_N64_par.py      # → results/L_sweep_N64.npz
python scripts/check_N_sweep_L4_par.py       # → results/N_sweep_L4.npz
```

Each generator's sweep parameters live in a single `# Configuration`
block at the top of `main()` — edit the constants directly to change
`K`, `M`, `SEEDS`, layer / atom grids, RMO iterations, etc.

A `PARALLEL` boolean in the same block toggles between a
`ProcessPoolExecutor` fan-out and a plain serial loop. Parallelization
has only been verified on Apple Silicon — set `PARALLEL = False` if
you hit pickling / spawn issues on another platform.

After regenerating, rerun the corresponding plot script.

## Notes

- All scripts resolve paths relative to the repository root via
  `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`, so they
  must be launched with the repo root as either `cwd` or on `PYTHONPATH`.
  The `sys.path.insert(...)` calls at the top of each script handle this
  automatically when run as `python scripts/foo.py` from the repo root.
- The `figure_v3.pdf` and `cascade_figure_final.pdf` shipped in `results/`
  are the exact PDFs included in the paper. Recompiling the `.tex` sources
  produces visually identical output (only embedded creation timestamps
  differ).
