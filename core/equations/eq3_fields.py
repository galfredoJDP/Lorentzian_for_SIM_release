"""
Equation (3) - Field Definitions
================================
Reference: Achouri & Martin, IEEE TAP 2020, Eq. (3a)-(3e)

Defines the difference and average fields at z=0 in terms of
reflection (R) and transmission (T) coefficients for p-polarization.

Convention from Fig. 2:
- Top signs (±) → incident wave propagating backward along z (downward)
- Bottom signs (∓) → incident wave propagating forward along z (upward)
"""

import numpy as np


def compute_kx_kz(k0, theta_rad):
    """
    Compute wave vector components.

    Parameters
    ----------
    k0 : float or array
        Free-space wavenumber [rad/m]
    theta_rad : float
        Incidence angle in radians

    Returns
    -------
    kx, kz : float or array
        Wave vector components [rad/m]
    """
    kx = k0 * np.sin(theta_rad)
    kz = k0 * np.cos(theta_rad)
    return kx, kz


def eq3a_delta_E(R, T, k0, kz, from_top=True):
    """
    Equation (3a): ΔE = E⁺ - E⁻

    ΔE = ±x̂ (kz/k0) (1 + R - T)

    Parameters
    ----------
    R : complex
        Reflection coefficient
    T : complex
        Transmission coefficient
    k0 : float
        Free-space wavenumber
    kz : float
        z-component of wave vector
    from_top : bool
        True if illumination from top (downward), False if from bottom (upward)

    Returns
    -------
    delta_Ex : complex
        x-component of field difference
    """
    sign = 1 if from_top else -1
    delta_Ex = sign * (kz / k0) * (1 + R - T)
    return delta_Ex


def eq3b_delta_H(R, T, eta0):
    """
    Equation (3b): ΔH = H⁺ - H⁻

    ΔH = ŷ (1/η0) (-1 + R + T)

    Parameters
    ----------
    R : complex
        Reflection coefficient
    T : complex
        Transmission coefficient
    eta0 : float
        Vacuum impedance

    Returns
    -------
    delta_Hy : complex
        y-component of magnetic field difference
    """
    delta_Hy = (1 / eta0) * (-1 + R + T)
    return delta_Hy


def eq3c_Ex_avg(R, T, k0, kz):
    """
    Equation (3c): Average tangential E-field (x-component)

    Ex,av = (kz / 2k0) (1 + T + R)

    Parameters
    ----------
    R : complex
        Reflection coefficient
    T : complex
        Transmission coefficient
    k0 : float
        Free-space wavenumber
    kz : float
        z-component of wave vector

    Returns
    -------
    Ex_av : complex
        Average x-component of E-field
    """
    Ex_av = (kz / (2 * k0)) * (1 + T + R)
    return Ex_av


def eq3d_Ez_avg(R, T, k0, kx):
    """
    Equation (3d): Average normal E-field (z-component)

    Ez,av = (kx / 2k0) (1 + T - R)

    Parameters
    ----------
    R : complex
        Reflection coefficient
    T : complex
        Transmission coefficient
    k0 : float
        Free-space wavenumber
    kx : float
        x-component of wave vector

    Returns
    -------
    Ez_av : complex
        Average z-component of E-field
    """
    Ez_av = (kx / (2 * k0)) * (1 + T - R)
    return Ez_av


def eq3e_Hy_avg(R, T, eta0, from_top=True):
    """
    Equation (3e): Average magnetic field (y-component)

    Hy,av = ∓ (1 / 2η0) (1 + T - R)

    Parameters
    ----------
    R : complex
        Reflection coefficient
    T : complex
        Transmission coefficient
    eta0 : float
        Vacuum impedance
    from_top : bool
        True if illumination from top (downward), False if from bottom (upward)

    Returns
    -------
    Hy_av : complex
        Average y-component of H-field
    """
    sign = -1 if from_top else 1
    Hy_av = sign * (1 / (2 * eta0)) * (1 + T - R)
    return Hy_av
