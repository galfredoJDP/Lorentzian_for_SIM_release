"""
Physically Consistent Meta-Atom Model

Implements Lorentzian susceptibility and GSTC-derived transmission/reflection
coefficients for varactor-tuned resonators in Stacked Intelligent Metasurfaces.

Varactor biasing model: the tuning ratio r shifts the **resonant frequency**
while the plasma frequency (oscillator strength) and Q factor stay fixed:

    chi_q(omega) = omega_p_q^2 /
                   (omega_0_q^2 - omega_c^2 + j·omega_c·omega_0_q / Q_q)

where omega_0_q = r·omega_0_base is the tuned resonance, omega_c is the
fixed carrier, omega_p is fixed (geometry), and Q is fixed (Smy & Gupta 2017).
gamma = omega_0_q / Q scales with r.

Delegates Lorentzian evaluation to core.equations.lorentzian and T/R
computation to core.equations.eq5_birefringent.

References:
    - Lorentzian model: Smy et al. (2020)
    - GSTC formulation: Achouri et al. (2015, 2020)
"""

import torch
import numpy as np
from typing import Union, Tuple, Optional

from .equations.lorentzian import lorentzian_single
from .equations.eq5_birefringent import eq5a_R, eq5b_T

# Speed of light in vacuum (m/s)
C_0 = 299792458.0


class LorentzianMetaAtom:
    """
    Lorentzian susceptibility model for varactor-tuned meta-atoms.

    Models electric and magnetic surface susceptibilities with separate
    Lorentzian parameters. The tuning ratio r shifts only the resonant
    frequency; the plasma frequency (oscillator strength) and damping
    are fixed. The system always evaluates at the fixed carrier omega_c:

        chi(r) = omega_p^2 / ((r·omega_0)^2 - omega_c^2 + j·gamma·omega_c)

    Parameters:
        omega_p = 2*pi*f_p       — plasma frequency (fixed oscillator strength)
        gamma   = omega_0_base/Q — damping (fixed, set at base resonance)
        omega_0 = 2*pi*f0        — base resonant frequency (shifted by r)
        omega_c = 2*pi*f_carrier — carrier / evaluation frequency (fixed)

    T/R computed via Achouri forward model (eqs 5a/5b, IEEE TAP 2020).
    """

    def __init__(self, f_p_ee: float, Q_ee: float,
                 f_p_mm: float, Q_mm: float,
                 carrier_freq: float,
                 f0_ee: Optional[float] = None,
                 f0_mm: Optional[float] = None,
                 extra_poles_ee: Optional[list] = None,
                 extra_poles_mm: Optional[list] = None,
                 device: str = 'cpu'):
        """
        Initialize Lorentzian meta-atom model.

        Args:
            f_p_ee: Electric plasma frequency in Hz (primary pole)
            Q_ee: Electric quality factor (primary pole)
            f_p_mm: Magnetic plasma frequency in Hz (primary pole)
            Q_mm: Magnetic quality factor (primary pole)
            carrier_freq: Carrier frequency in Hz
            f0_ee: Electric resonance in Hz for primary pole (default carrier_freq)
            f0_mm: Magnetic resonance in Hz for primary pole (default carrier_freq)
            extra_poles_ee: Optional list of (f_p, Q, f0) tuples for additional
                electric poles (each tuned by the same r as the primary).
            extra_poles_mm: Same, for additional magnetic poles.
            device: Computation device
        """
        self.f_p_ee = f_p_ee
        self.Q_ee = Q_ee
        self.f_p_mm = f_p_mm
        self.Q_mm = Q_mm
        self.carrier_freq = carrier_freq
        self.f0_ee = f0_ee if f0_ee is not None else carrier_freq
        self.f0_mm = f0_mm if f0_mm is not None else carrier_freq
        self.device = device

        # Derived angular quantities for the primary pole
        self.omega_0_ee = 2 * np.pi * self.f0_ee
        self.omega_0_mm = 2 * np.pi * self.f0_mm
        self.omega_c = 2 * np.pi * carrier_freq
        self.k_0 = 2 * np.pi * carrier_freq / C_0
        self.omega_p_ee = 2 * np.pi * f_p_ee
        self.omega_p_mm = 2 * np.pi * f_p_mm

        # Multi-pole tables: list of (f_p, Q, f0) tuples per polarization.
        self._ee_poles = [(f_p_ee, Q_ee, self.f0_ee)]
        self._mm_poles = [(f_p_mm, Q_mm, self.f0_mm)]
        if extra_poles_ee:
            self._ee_poles.extend(extra_poles_ee)
        if extra_poles_mm:
            self._mm_poles.extend(extra_poles_mm)

    def _sum_poles(self, r: torch.Tensor, poles: list) -> torch.Tensor:
        """Sum Lorentzian susceptibilities across poles, each tuned by r.

        For pole (f_p, Q, f0): omega_res = r * 2*pi*f0,
        gamma = omega_res / Q, contribution = lorentzian_single(omega_c,
        2*pi*f_p, omega_res, gamma).
        """
        chi = None
        for f_p, Q, f0 in poles:
            omega_res = r * (2 * np.pi * f0)
            gamma = omega_res / Q
            term = lorentzian_single(self.omega_c, 2 * np.pi * f_p,
                                     omega_res, gamma)
            chi = term if chi is None else chi + term
        return chi

    def susceptibility_ee(self, r_or_fres: Union[torch.Tensor, float]) -> torch.Tensor:
        """Electric susceptibility summed across all electric poles.

        Accepts the **tuning ratio r** (dimensionless). For backward
        compatibility, large positive arguments (>= 1e6, i.e. expressed in Hz)
        are interpreted as f_res and converted to r via r = f_res / f0_ee.
        """
        if not isinstance(r_or_fres, torch.Tensor):
            r_or_fres = torch.tensor(r_or_fres, dtype=torch.float64,
                                     device=self.device)
        # Heuristic backward compat: if value looks like Hz (>= 1e6), treat as f_res.
        if r_or_fres.abs().max() >= 1e6:
            r = r_or_fres / self.f0_ee
        else:
            r = r_or_fres
        return self._sum_poles(r, self._ee_poles)

    def susceptibility_mm(self, r_or_fres: Union[torch.Tensor, float]) -> torch.Tensor:
        """Magnetic susceptibility summed across all magnetic poles.

        Same backward-compat heuristic as susceptibility_ee.
        """
        if not isinstance(r_or_fres, torch.Tensor):
            r_or_fres = torch.tensor(r_or_fres, dtype=torch.float64,
                                     device=self.device)
        if r_or_fres.abs().max() >= 1e6:
            r = r_or_fres / self.f0_mm
        else:
            r = r_or_fres
        return self._sum_poles(r, self._mm_poles)

    def susceptibility_at_resonance(self) -> Tuple[complex, complex]:
        """Compute susceptibilities at untuned resonance (r = 1.0).

        Evaluates chi at omega_c with omega_0 = omega_0_base (untuned).
        When f0 = carrier_freq: chi = -j·Q·(omega_p/omega_0)^2.

        Returns:
            Tuple of (chi_ee, chi_mm) at r = 1.0.
        """
        chi_ee = self.susceptibility_ee(self.f0_ee)
        chi_mm = self.susceptibility_mm(self.f0_mm)
        return (complex(chi_ee), complex(chi_mm))

    def transmission_coefficient(self, r: Union[torch.Tensor, float],
                                  k_z: Union[torch.Tensor, float]) -> torch.Tensor:
        """Compute GSTC-derived transmission coefficient T.

        Args:
            r: Tuning ratio (dimensionless). Shifts both ee and mm resonances.
            k_z: Normal component of wavenumber (rad/m).

        Returns:
            Complex transmission coefficient T
        """
        T, _ = self.transmission_reflection(r, k_z)
        return T

    def reflection_coefficient(self, r: Union[torch.Tensor, float],
                                k_z: Union[torch.Tensor, float]) -> torch.Tensor:
        """Compute GSTC-derived reflection coefficient R.

        Args:
            r: Tuning ratio (dimensionless).
            k_z: Normal component of wavenumber (rad/m)

        Returns:
            Complex reflection coefficient R
        """
        _, R = self.transmission_reflection(r, k_z)
        return R

    def transmission_reflection(self, r: Union[torch.Tensor, float],
                                 k_z: Union[torch.Tensor, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute both T and R from tuning ratio r.

        For joint tuning, the same ratio r shifts both resonances:
            f_res_ee = r * f0_ee,  f_res_mm = r * f0_mm

        Args:
            r: Tuning ratio (dimensionless, typically in [0.9, 1.1]).
            k_z: Normal component of wavenumber (rad/m)

        Returns:
            Tuple of (T, R) complex tensors
        """
        if not isinstance(r, torch.Tensor):
            r = torch.tensor(r, dtype=torch.float64, device=self.device)
        if not isinstance(k_z, torch.Tensor):
            k_z = torch.tensor(k_z, dtype=torch.float64, device=self.device)

        chi_ee = self.susceptibility_ee(r * self.f0_ee)
        chi_mm = self.susceptibility_mm(r * self.f0_mm)

        R = eq5a_R(self.k_0, k_z, chi_ee, chi_mm)
        T = eq5b_T(self.k_0, k_z, chi_ee, chi_mm)

        return T, R

    def get_phase_range(self, k_z: Optional[float] = None,
                        num_points: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the achievable phase-amplitude response curve.

        Sweeps tuning ratio r from 0.1 to 10.0.

        Args:
            k_z: Normal wavenumber component. If None, uses k_0 (normal incidence).
            num_points: Number of points in sweep

        Returns:
            Tuple of (r_values, amplitude, phase_deg)
        """
        if k_z is None:
            k_z = self.k_0

        r_values = np.linspace(0.1, 10.0, num_points)
        r_tensor = torch.tensor(r_values, dtype=torch.float64, device=self.device)
        k_z_tensor = torch.tensor(k_z, dtype=torch.float64, device=self.device)

        T = self.transmission_coefficient(r_tensor, k_z_tensor)

        amplitude = torch.abs(T).cpu().numpy()
        phase_deg = torch.angle(T).cpu().numpy() * 180 / np.pi

        return r_values, amplitude, phase_deg

    def invert_phase_to_tuning(self, target_phase: torch.Tensor,
                                k_z: Union[torch.Tensor, float],
                                num_search_points: int = 10000) -> torch.Tensor:
        """Deprecated: uses unbounded search range. Use invert_phase_to_ratio instead."""
        if not isinstance(target_phase, torch.Tensor):
            target_phase = torch.tensor(target_phase, dtype=torch.float64, device=self.device)
        if not isinstance(k_z, torch.Tensor):
            k_z = torch.tensor(k_z, dtype=torch.float64, device=self.device)

        r_search = torch.linspace(0.1, 10.0, num_search_points, device=self.device)

        k_z_expanded = k_z.expand(num_search_points) if k_z.dim() == 0 else k_z
        T_search = self.transmission_coefficient(r_search, k_z_expanded)
        phase_search = torch.angle(T_search)

        target_phase = torch.remainder(target_phase + np.pi, 2 * np.pi) - np.pi

        if target_phase.dim() == 0:
            phase_diff = torch.abs(phase_search - target_phase)
            min_idx = torch.argmin(phase_diff)
            return r_search[min_idx]
        else:
            phase_diff = torch.abs(phase_search.unsqueeze(1) - target_phase.unsqueeze(0))
            min_idx = torch.argmin(phase_diff, dim=0)
            return r_search[min_idx]

    def invert_phase_to_ratio(self, target_phase: torch.Tensor,
                               ratio_min: float = 0.9,
                               ratio_max: float = 1.1,
                               num_search_points: int = 10000) -> torch.Tensor:
        """Find tuning ratio r that produces closest transmission phase.

        Searches r in [ratio_min, ratio_max] at normal incidence (k_z = k_0).
        Uses wrap-safe angular distance.

        Args:
            target_phase: (N,) target phase angles in radians.
            ratio_min: lower bound on tuning ratio.
            ratio_max: upper bound on tuning ratio.
            num_search_points: grid density for brute-force search.

        Returns:
            (N,) tuning ratios that produce the nearest achievable phase.
        """
        if not isinstance(target_phase, torch.Tensor):
            target_phase = torch.tensor(target_phase, dtype=torch.float64,
                                        device=self.device)

        r_search = torch.linspace(ratio_min, ratio_max,
                                  num_search_points, device=self.device)
        k_z = torch.tensor(self.k_0, dtype=torch.float64, device=self.device)

        T_search = self.transmission_coefficient(r_search, k_z)
        phase_search = torch.angle(T_search)  # (S,)

        # Wrap-safe angular distance
        diff = phase_search.unsqueeze(1) - target_phase.unsqueeze(0)  # (S, N)
        ang_dist = torch.abs(torch.atan2(torch.sin(diff), torch.cos(diff)))
        min_idx = torch.argmin(ang_dist, dim=0)  # (N,)
        return r_search[min_idx]

    def invert_phase_to_ratio_euclidean(self, target_phase: torch.Tensor,
                                         ratio_min: float = 0.9,
                                         ratio_max: float = 1.1,
                                         num_search_points: int = 10000
                                         ) -> torch.Tensor:
        """Find tuning ratio r whose T is closest to exp(j*target_phase).

        Minimizes |T(r) - exp(j*phi)|^2 in the complex plane, accounting
        for both amplitude and phase mismatch.

        Args:
            target_phase: (N,) target phase angles in radians.
            ratio_min: lower bound on tuning ratio.
            ratio_max: upper bound on tuning ratio.
            num_search_points: grid density for brute-force search.

        Returns:
            (N,) tuning ratios that minimize Euclidean distance to exp(j*phi).
        """
        if not isinstance(target_phase, torch.Tensor):
            target_phase = torch.tensor(target_phase, dtype=torch.float64,
                                        device=self.device)

        r_search = torch.linspace(ratio_min, ratio_max,
                                  num_search_points, device=self.device)
        k_z = torch.tensor(self.k_0, dtype=torch.float64, device=self.device)

        T_search = self.transmission_coefficient(r_search, k_z)  # (S,)
        T_target = torch.exp(1j * target_phase.to(torch.float64))  # (N,)

        # |T(r) - exp(j*phi)|^2, shape (S, N)
        dist_sq = torch.abs(T_search.unsqueeze(1) - T_target.unsqueeze(0)) ** 2
        min_idx = torch.argmin(dist_sq, dim=0)  # (N,)
        return r_search[min_idx]

    def transmission_reflection_coupled(self, r_ee: Union[torch.Tensor, float],
                                          r_mm: Union[torch.Tensor, float],
                                          k_z: Union[torch.Tensor, float]
                                          ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute T and R from separate electric and magnetic tuning ratios.

        Args:
            r_ee: Electric tuning ratio (dimensionless).
            r_mm: Magnetic tuning ratio (dimensionless).
            k_z: Normal component of wavenumber (rad/m)

        Returns:
            Tuple of (T, R) complex tensors
        """
        if not isinstance(r_ee, torch.Tensor):
            r_ee = torch.tensor(r_ee, dtype=torch.float64, device=self.device)
        if not isinstance(r_mm, torch.Tensor):
            r_mm = torch.tensor(r_mm, dtype=torch.float64, device=self.device)
        if not isinstance(k_z, torch.Tensor):
            k_z = torch.tensor(k_z, dtype=torch.float64, device=self.device)
        chi_ee = self.susceptibility_ee(r_ee * self.f0_ee)
        chi_mm = self.susceptibility_mm(r_mm * self.f0_mm)
        T = eq5b_T(self.k_0, k_z, chi_ee, chi_mm)
        R = eq5a_R(self.k_0, k_z, chi_ee, chi_mm)
        return T, R

    def transmission_coefficient_coupled(self, r_ee: Union[torch.Tensor, float],
                                          r_mm: Union[torch.Tensor, float],
                                          k_z: Union[torch.Tensor, float]) -> torch.Tensor:
        """Compute T from separate electric and magnetic tuning ratios.

        Args:
            r_ee: Electric tuning ratio (dimensionless).
            r_mm: Magnetic tuning ratio (dimensionless).
            k_z: Normal component of wavenumber (rad/m)

        Returns:
            Complex transmission coefficient T
        """
        T, _ = self.transmission_reflection_coupled(r_ee, r_mm, k_z)
        return T

    def compute_absorption_loss(self, r: Union[torch.Tensor, float],
                                 k_z: Union[torch.Tensor, float]) -> torch.Tensor:
        """Compute absorption loss: 1 - |T|^2 - |R|^2.

        Args:
            r: Tuning ratio (dimensionless).
            k_z: Normal wavenumber component

        Returns:
            Absorption loss (0 to 1)
        """
        T, R = self.transmission_reflection(r, k_z)
        return 1 - torch.abs(T)**2 - torch.abs(R)**2

    def __repr__(self) -> str:
        return (f"LorentzianMetaAtom(f_p_ee={self.f_p_ee/1e9:.4f} GHz, Q_ee={self.Q_ee:.1f}, "
                f"f_p_mm={self.f_p_mm/1e9:.4f} GHz, Q_mm={self.Q_mm:.1f}, "
                f"carrier_freq={self.carrier_freq/1e9:.2f} GHz)")
