"""
Equation (5) - Birefringent Metasurfaces
========================================
Reference: Achouri & Martin, IEEE TAP 2020, Eq. (5a)-(5b)

Birefringent metasurfaces with only tangential polarizations.
For p-polarized waves, only χ_ee^xx and χ_mm^yy are excited.

Key properties:
- Fully reciprocal
- Fully symmetric (same response for θ and -θ)
- Same response for top and bottom illumination
"""

import numpy as np


def eq5a_R(k0, kz, chi_ee_xx, chi_mm_yy):
    """
    Equation (5a): Reflection coefficient for birefringent metasurface.

    R = 2j(k0² χ_mm^yy - kz² χ_ee^xx) / [(2 + jkz χ_ee^xx)(2kz + jk0² χ_mm^yy)]

    Parameters
    ----------
    k0 : float or array
        Free-space wavenumber [rad/m]
    kz : float or array
        z-component of wave vector [rad/m]
    chi_ee_xx : complex or array
        Electric susceptibility χ_ee^xx [m]
    chi_mm_yy : complex or array
        Magnetic susceptibility χ_mm^yy [m]

    Returns
    -------
    R : complex or array
        Reflection coefficient
    """
    numerator = 2j * (k0**2 * chi_mm_yy - kz**2 * chi_ee_xx)
    denominator = (2 + 1j * kz * chi_ee_xx) * (2 * kz + 1j * k0**2 * chi_mm_yy)

    R = numerator / (denominator + 1e-30)
    return R


def eq5b_T(k0, kz, chi_ee_xx, chi_mm_yy):
    """
    Equation (5b): Transmission coefficient for birefringent metasurface.

    T = kz(4 + k0² χ_mm^yy χ_ee^xx) / [(2 + jkz χ_ee^xx)(2kz + jk0² χ_mm^yy)]

    Parameters
    ----------
    k0 : float or array
        Free-space wavenumber [rad/m]
    kz : float or array
        z-component of wave vector [rad/m]
    chi_ee_xx : complex or array
        Electric susceptibility χ_ee^xx [m]
    chi_mm_yy : complex or array
        Magnetic susceptibility χ_mm^yy [m]

    Returns
    -------
    T : complex or array
        Transmission coefficient
    """
    numerator = kz * (4 + k0**2 * chi_mm_yy * chi_ee_xx)
    denominator = (2 + 1j * kz * chi_ee_xx) * (2 * kz + 1j * k0**2 * chi_mm_yy)

    T = numerator / (denominator + 1e-30)
    return T


def birefringent_forward(chi_ee_xx, chi_mm_yy, freq_hz, theta_rad):
    """
    Compute R and T for birefringent metasurface at given frequency and angle.

    Parameters
    ----------
    chi_ee_xx : complex or array
        Electric susceptibility χ_ee^xx [m]
    chi_mm_yy : complex or array
        Magnetic susceptibility χ_mm^yy [m]
    freq_hz : float or array
        Frequency in Hz
    theta_rad : float
        Incidence angle in radians

    Returns
    -------
    R, T : complex or array
        Reflection and transmission coefficients
    """
    from .constants import C0

    k0 = 2 * np.pi * freq_hz / C0
    kz = k0 * np.cos(theta_rad)

    R = eq5a_R(k0, kz, chi_ee_xx, chi_mm_yy)
    T = eq5b_T(k0, kz, chi_ee_xx, chi_mm_yy)

    return R, T
