"""
Metasurface Equations Package
=============================
Reference: Achouri, Salem, Caloz - IEEE TAP 2015
"General Metasurface Synthesis Based on Susceptibility Tensors"

This package implements the susceptibility-based equations for
metasurface analysis using electric (χ_ee) and magnetic (χ_mm)
susceptibility tensors.

Modules
-------
constants : Physical constants (c0, ε0, μ0, η0)
eq3_fields : Field definitions (ΔE, ΔH, averages)
eq5_birefringent : Birefringent metasurface T/R (forward model)
eq19_extraction : Susceptibility extraction (inverse model)
lorentzian : Lorentzian dispersion model fitting
"""

from .constants import C0, EPS0, MU0, ETA0, freq_to_k0, freq_to_omega
from .eq19_extraction import extract_susceptibilities, eq19_chi_ee_xx, eq19_chi_mm_yy
from .eq5_birefringent import eq5a_R, eq5b_T, birefringent_forward
from .lorentzian import (
    lorentzian_single,
    lorentzian_n_poles,
    fit_lorentzian,
    params_to_dict,
    print_fit_results
)

__all__ = [
    # Constants
    'C0', 'EPS0', 'MU0', 'ETA0',
    'freq_to_k0', 'freq_to_omega',
    # Extraction (inverse)
    'extract_susceptibilities',
    'eq19_chi_ee_xx',
    'eq19_chi_mm_yy',
    # Forward
    'eq5a_R',
    'eq5b_T',
    'birefringent_forward',
    # Lorentzian fitting
    'lorentzian_single',
    'lorentzian_n_poles',
    'fit_lorentzian',
    'params_to_dict',
    'print_fit_results',
]
