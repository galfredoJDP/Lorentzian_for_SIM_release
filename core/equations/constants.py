"""
Physical Constants
==================
Reference: Achouri, Salem, Caloz - IEEE TAP 2015
"""

import numpy as np

# Speed of light in vacuum [m/s]
C0 = 299792458.0

# Vacuum permittivity [F/m]
EPS0 = 8.8541878128e-12

# Vacuum permeability [H/m]
MU0 = 4 * np.pi * 1e-7

# Vacuum impedance [Ohm]
ETA0 = np.sqrt(MU0 / EPS0)  # ≈ 376.73 Ohm


def freq_to_k0(freq_hz):
    """Convert frequency [Hz] to free-space wavenumber k0 [rad/m]."""
    return 2 * np.pi * freq_hz / C0


def freq_to_omega(freq_hz):
    """Convert frequency [Hz] to angular frequency omega [rad/s]."""
    return 2 * np.pi * freq_hz
