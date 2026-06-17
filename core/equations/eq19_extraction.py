"""
Equation (19) - Susceptibility Extraction
=========================================
Reference: Achouri, Salem, Caloz - IEEE TAP 2015, Eq. (19)

Extracts electric and magnetic susceptibilities from measured
transmission and reflection coefficients at normal incidence.

For normal incidence (θ=0), k = k0 = kz.
"""

import numpy as np


def eq19_chi_ee_xx(T, R, k):
    """
    Equation (19): Extract χ_ee^xx from T and R at normal incidence.

    χ_ee^xx = 2j(T + R - 1) / [k(T + R + 1)]

    Parameters
    ----------
    T : complex or array
        Transmission coefficient
    R : complex or array
        Reflection coefficient
    k : float or array
        Wavenumber k0 [rad/m]

    Returns
    -------
    chi_ee_xx : complex or array
        Electric susceptibility χ_ee^xx [m]
    """
    numerator = 2j * (T + R - 1)
    denominator = k * (T + R + 1)

    chi_ee_xx = numerator / (denominator + 1e-30)
    return chi_ee_xx


def eq19_chi_mm_yy(T, R, k):
    """
    Equation (19): Extract χ_mm^yy from T and R at normal incidence.

    χ_mm^yy = 2j(T - R - 1) / [k(T - R + 1)]

    Parameters
    ----------
    T : complex or array
        Transmission coefficient
    R : complex or array
        Reflection coefficient
    k : float or array
        Wavenumber k0 [rad/m]

    Returns
    -------
    chi_mm_yy : complex or array
        Magnetic susceptibility χ_mm^yy [m]
    """
    numerator = 2j * (T - R - 1)
    denominator = k * (T - R + 1)

    chi_mm_yy = numerator / (denominator + 1e-30)
    return chi_mm_yy


def extract_susceptibilities(S11, S21, freq_hz):
    """
    Extract both susceptibilities from S-parameters at normal incidence.

    Parameters
    ----------
    S11 : complex or array
        Reflection S-parameter (= R at normal incidence)
    S21 : complex or array
        Transmission S-parameter (= T at normal incidence)
    freq_hz : float or array
        Frequency in Hz

    Returns
    -------
    chi_ee_xx : complex or array
        Electric susceptibility χ_ee^xx [m]
    chi_mm_yy : complex or array
        Magnetic susceptibility χ_mm^yy [m]
    """
    from .constants import C0

    k0 = 2 * np.pi * freq_hz / C0

    # At normal incidence, S11 = R and S21 = T
    R = S11
    T = S21

    chi_ee_xx = eq19_chi_ee_xx(T, R, k0)
    chi_mm_yy = eq19_chi_mm_yy(T, R, k0)

    return chi_ee_xx, chi_mm_yy
