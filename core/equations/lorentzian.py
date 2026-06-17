"""
Lorentzian Dispersion Model (Varactor Biasing Form)
====================================================
Fits Lorentzian curves to extracted susceptibility data.

Varactor biasing model: χ(ω) = ω_p² / (ω_0² - ω² + jγ·ω)

Parameters per resonance:
- ω_p : plasma frequency (oscillator strength) [rad/s] — fixed by geometry
- ω_0 : resonant frequency [rad/s] — shifts with bias (ω_0 = r · ω_0_base)
- γ   : damping [rad/s] — fixed (Ohmic losses)
"""

import numpy as np
from scipy.optimize import curve_fit


def lorentzian_single(omega, omega_p, omega_0, gamma):
    """
    Single Lorentzian resonance (varactor form).

    χ(ω) = ω_p² / (ω_0² - ω² + jγω)

    Parameters
    ----------
    omega : array
        Angular evaluation frequency [rad/s] (carrier, fixed).
    omega_p : float or array
        Plasma frequency [rad/s] — fixed oscillator strength.
    omega_0 : float or array
        Resonant frequency [rad/s] — shifts with bias (r · ω_0_base).
    gamma : float or array
        Damping factor [rad/s] — fixed (not scaled with bias).

    Returns
    -------
    chi : complex array
        Complex susceptibility.
    """
    return omega_p**2 / (omega_0**2 - omega**2 + 1j * gamma * omega)


# ---------------------------------------------------------------------------
# DEPRECATED: old signature using A = (f_p/f0)² (oscillator strength ratio).
# Kept here for reference only — produced numerator A·ω_0² that scaled as
# r²·ω_p² when ω_0 was passed as the tuned resonance. See the varactor form
# above, which keeps ω_p² fixed.
# ---------------------------------------------------------------------------
# def lorentzian_single(omega, A, omega_0, gamma):
#     """χ(ω) = A · ω_0² / (ω_0² - ω² + jγω)"""
#     return A * omega_0**2 / (omega_0**2 - omega**2 + 1j * gamma * omega)


def lorentzian_double(omega, A1, omega_01, gamma1, A2, omega_02, gamma2):
    """
    Double Lorentzian resonance (sum of two poles).
    """
    chi1 = A1 * omega_01**2 / (omega_01**2 - omega**2 + 1j * gamma1 * omega)
    chi2 = A2 * omega_02**2 / (omega_02**2 - omega**2 + 1j * gamma2 * omega)
    return chi1 + chi2


def lorentzian_n_poles(omega, *params):
    """
    N-pole Lorentzian model.

    Parameters are ordered as: A1, omega_01, gamma1, A2, omega_02, gamma2, ...
    """
    n_poles = len(params) // 3
    chi = np.zeros_like(omega, dtype=complex)

    for i in range(n_poles):
        A = params[3*i]
        omega_0 = params[3*i + 1]
        gamma = params[3*i + 2]
        chi += A * omega_0**2 / (omega_0**2 - omega**2 + 1j * gamma * omega)

    return chi


# ============================================================================
# Fitting functions (work with real-valued optimization)
# ============================================================================

def _lorentzian_real_imag(omega, *params):
    """
    Returns concatenated [real, imag] for curve_fit compatibility.
    """
    chi = lorentzian_n_poles(omega, *params)
    return np.concatenate([np.real(chi), np.imag(chi)])


def fit_lorentzian(freq_hz, chi_data, n_poles=1, p0=None, bounds=None):
    """
    Fit Lorentzian model to complex susceptibility data.

    Parameters
    ----------
    freq_hz : array
        Frequency in Hz
    chi_data : complex array
        Complex susceptibility data
    n_poles : int
        Number of Lorentzian poles to fit
    p0 : array, optional
        Initial guess [A1, omega_01, gamma1, A2, ...]
    bounds : tuple, optional
        (lower_bounds, upper_bounds) for parameters

    Returns
    -------
    params : array
        Fitted parameters [A1, omega_01, gamma1, ...]
    params_cov : array
        Covariance matrix
    chi_fit : complex array
        Fitted susceptibility curve
    """
    omega = 2 * np.pi * freq_hz

    # Prepare data as concatenated real/imag
    y_data = np.concatenate([np.real(chi_data), np.imag(chi_data)])

    # Default bounds (all positive, reasonable ranges)
    if bounds is None:
        lower = []
        upper = []
        for i in range(n_poles):
            lower.extend([-np.inf, omega[0] * 0.5, 0])  # A can be negative
            upper.extend([np.inf, omega[-1] * 2, omega[-1] * 10])
        bounds = (lower, upper)

    # Default initial guess - must respect bounds
    if p0 is None:
        omega_span = omega[-1] - omega[0]

        # Estimate amplitude from data
        A_est = np.max(np.abs(chi_data))
        gamma_est = omega_span / 10  # ~10% bandwidth

        p0 = []
        for i in range(n_poles):
            # Get omega bounds for this pole (indices: 1, 4, 7, ...)
            omega_lower = bounds[0][3*i + 1]
            omega_upper = bounds[1][3*i + 1]

            # Place pole at center of allowed range
            omega_i = (omega_lower + omega_upper) / 2

            # Spread multiple poles within the range
            if n_poles > 1:
                omega_range = omega_upper - omega_lower
                omega_i = omega_lower + (i + 1) * omega_range / (n_poles + 1)

            p0.extend([A_est / n_poles, omega_i, gamma_est])

    # Wrapper for fitting
    def fit_func(omega_in, *params):
        return _lorentzian_real_imag(omega_in, *params)

    # Perform fit
    params, params_cov = curve_fit(
        fit_func, omega, y_data, p0=p0, bounds=bounds, maxfev=10000
    )

    # Compute fitted curve
    chi_fit = lorentzian_n_poles(omega, *params)

    return params, params_cov, chi_fit


def params_to_dict(params):
    """
    Convert flat parameter array to list of dicts.

    Returns
    -------
    list of dict with keys: 'A', 'f0_hz', 'omega0', 'gamma', 'Q', 'fp_ghz'
    """
    n_poles = len(params) // 3
    result = []

    for i in range(n_poles):
        A = params[3*i]
        omega_0 = params[3*i + 1]
        gamma = params[3*i + 2]

        f0_hz = omega_0 / (2 * np.pi)
        Q = omega_0 / gamma if gamma > 0 else np.inf

        # Plasma frequency: ω_p² = |A| · ω_0²  →  f_p = sqrt(|A|) · f_0
        omega_p = np.sqrt(np.abs(A)) * omega_0
        fp_hz = omega_p / (2 * np.pi)

        result.append({
            'A': A,
            'omega0': omega_0,
            'f0_hz': f0_hz,
            'f0_ghz': f0_hz / 1e9,
            'gamma': gamma,
            'Q': Q,
            'omega_p': omega_p,
            'fp_hz': fp_hz,
            'fp_ghz': fp_hz / 1e9,
        })

    return result


def print_fit_results(params, name="χ"):
    """Pretty print fit results."""
    poles = params_to_dict(params)

    print(f"\n{name} Lorentzian Fit Results:")
    print("-" * 50)

    for i, pole in enumerate(poles):
        print(f"  Pole {i+1}:")
        print(f"    A      = {pole['A']:.4e} m")
        print(f"    f₀     = {pole['f0_ghz']:.3f} GHz")
        print(f"    χₒ     = {pole['fp_ghz']:.3f} GHz")
        print(f"    γ      = {pole['gamma']:.4e} rad/s")
        print(f"    Q      = {pole['Q']:.1f}")

    print("-" * 50)
