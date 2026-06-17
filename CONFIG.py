"""Centralized configuration for all SIM simulation scripts.

All parameters from Table I of the IEEE TWC paper, plus optimizer
and simulation defaults. Import from here instead of hard-coding
in each main_*.py / run_*.py script.

Usage:
    from CONFIG import CONFIG_SIM, CONFIG_ATOM, CONFIG_CH, CONFIG_OPT, CONFIG_RUN
"""

import numpy as np

# Speed of light (also available from core.meta_atom.C_0)
C_0 = 299_792_458.0


# =====================================================================
# SIM Geometry (Table I)
# =====================================================================

class CONFIG_SIM:
    FREQUENCY = 28e9                            # 28 GHz carrier
    WAVELENGTH = C_0 / FREQUENCY
    ELEMENT_SPACING = WAVELENGTH / 2            # λ/2 inter-element
    SIM_THICKNESS = 5 * WAVELENGTH              # antennas → last layer (fixed)
    ELEMENT_AREA = ELEMENT_SPACING ** 2

    L = 2                                       # number of layers
    N = 49                                    # meta-atoms per layer
    GRID_SIDE = int(np.sqrt(N))

    K = 4                                       # users
    M = 4                                       # antennas

    ANTENNA_SPACING = WAVELENGTH / 2            # inter-antenna spacing

    @classmethod
    def layer_spacing(cls, L=None):
        """Inter-layer spacing under fixed-thickness convention.

            Δ = SIM_THICKNESS / L
        which equals the antenna-to-first-layer spacing.
        """
        return cls.SIM_THICKNESS / (L if L is not None else cls.L)

    @classmethod
    def sim_kwargs(cls, n_atoms=None, L=None, device='cpu'):
        """Return geometry kwargs for the Sim constructor.

        Inter-layer spacing is computed from `SIM_THICKNESS / L` so the
        physical thickness (antennas → last layer) stays fixed at 5λ
        regardless of L.
        """
        n = n_atoms or cls.N
        L = L if L is not None else cls.L
        return dict(
            layers=L,
            metaAtoms=n,
            layerSpacing=cls.layer_spacing(L),
            metaAtomSpacing=cls.ELEMENT_SPACING,
            metaAtomArea=cls.ELEMENT_AREA,
            wavelength=cls.WAVELENGTH,
            device=device,
        )


# =====================================================================
# Meta-Atom Lorentzian Parameters (Table I)
# =====================================================================

class CONFIG_ATOM:
    # Pole 1 (carrier): matched Huygens at 28 GHz, Q=70 → ~200 MHz FR2 1-dB BW.
    F_P_EE = 1.172e9                           # electric plasma frequency (Hz)
    F_P_MM = 1.172e9                           # magnetic plasma frequency (Hz)
    Q_EE = 70                                  # electric quality factor
    Q_MM = 70                                  # magnetic quality factor

    OFFSET_PCT = 0
    DELTA_FREQ = 0.0
    F0_EE = CONFIG_SIM.FREQUENCY               # electric resonance = carrier
    F0_MM = CONFIG_SIM.FREQUENCY               # magnetic resonance = carrier

    # Pole 2 (out-of-band, Smy-style): 50 GHz, f_p=1.5 GHz, Q=70.
    # Together with pole 1 this gives a full 612° phase wrap (2π + margin)
    # with a single ~1 dB amplitude dip at resonance.
    EXTRA_POLES_EE = [(1.5e9, 70, 50e9)]      # list of (f_p, Q, f0)
    EXTRA_POLES_MM = [(1.5e9, 70, 50e9)]

    @classmethod
    def meta_atom_kwargs(cls, f0_ee=None, f0_mm=None,
                         Q_ee=None, Q_mm=None,
                         f_p_mm=None):
        """Return dict for PhysicalSIM constructor (meta-atom only).

        Override individual parameters for mismatch scenarios.
        """
        return dict(
            f_p_ee=cls.F_P_EE,
            Q_ee=Q_ee or cls.Q_EE,
            f_p_mm=f_p_mm or cls.F_P_MM,
            Q_mm=Q_mm or cls.Q_MM,
            f0_ee=f0_ee or cls.F0_EE,
            f0_mm=f0_mm or cls.F0_MM,
            extra_poles_ee=list(cls.EXTRA_POLES_EE),
            extra_poles_mm=list(cls.EXTRA_POLES_MM),
        )

    @classmethod
    def phase_bounds_rad(cls):
        """Compute achievable T(r) phase range from the Lorentzian at runtime.

        Returns (phase_lo, phase_hi) in radians (unwrapped).
        """
        import torch
        from core.meta_atom import LorentzianMetaAtom
        carrier = CONFIG_SIM.FREQUENCY
        atom = LorentzianMetaAtom(
            f_p_ee=cls.F_P_EE, Q_ee=cls.Q_EE,
            f_p_mm=cls.F_P_MM, Q_mm=cls.Q_MM,
            carrier_freq=carrier,
            f0_ee=cls.F0_EE, f0_mm=cls.F0_MM,
            extra_poles_ee=list(cls.EXTRA_POLES_EE),
            extra_poles_mm=list(cls.EXTRA_POLES_MM),
        )
        k0 = 2 * np.pi * carrier / C_0
        r_search = torch.linspace(0.9, 1.1, 10000)
        T = atom.transmission_coefficient(r_search, k0)
        phases_uw = np.unwrap(torch.angle(T).numpy())
        return float(phases_uw.min()), float(phases_uw.max())

    @classmethod
    def lorentzian_constants(cls):
        """Pre-computed Lorentzian constants.

        With the resonant-frequency tuning model, gamma depends on r:
            gamma_t = r * omega_0 / Q
        so we return Q_ee/Q_mm instead of fixed gamma values.
        omega_c is the fixed carrier angular frequency.
        """
        return dict(
            omega_0_ee=2 * np.pi * cls.F0_EE,
            omega_0_mm=2 * np.pi * cls.F0_MM,
            A_ee=(cls.F_P_EE / cls.F0_EE) ** 2,
            A_mm=(cls.F_P_MM / cls.F0_MM) ** 2,
            Q_ee=cls.Q_EE,
            Q_mm=cls.Q_MM,
            omega_c=2 * np.pi * CONFIG_SIM.FREQUENCY,
            k_0=2 * np.pi * CONFIG_SIM.FREQUENCY / C_0,
        )


# =====================================================================
# Channel Model
# =====================================================================

class CONFIG_CH:
    MODEL = 'correlated_rayleigh'                  # 'simple', '3gpp_umi', 'umi_correlated', or 'correlated_rayleigh'

    # --- Simple model ---
    NOISE_POWER_DBM = -80.0                     # kT*BW: 400 MHz BW at 28 GHz + ~8 dB NF
    PATH_LOSS_REF_DB = -30.0                    # reference path loss at 1m
    PATH_LOSS_EXPONENT = 3.5                    # d^(-alpha)
    C0_DB = -40.0                               # path loss at 1m (dB), An et al. TWC 2025

    # --- 3GPP TR 38.901 UMi-Street Canyon ---
    UMI_H_BS = 10.0                             # BS height (m)
    UMI_H_UT = 1.5                              # UT height (m)
    UMI_SIGMA_SF_LOS = 4.0                      # shadow fading std (dB)
    UMI_SIGMA_SF_NLOS = 7.82                    # shadow fading std (dB)
    UMI_RICIAN_K_DB = 9.0                       # Rician K-factor for LOS

    ROOM_SIDE = 30.0                            # room side length (m)
    MIN_USER_DISTANCE = 1.0                     # min user-SIM distance (m)

    @classmethod
    def noise_power_watts(cls):
        return 10.0 ** ((cls.NOISE_POWER_DBM - 30) / 10.0)

    @staticmethod
    def total_power_watts(power_dbm):
        return 10.0 ** ((power_dbm - 30) / 10.0)

    @classmethod
    def channel_kwargs(cls):
        """Return kwargs dict for generate_H_RI() based on MODEL."""
        if cls.MODEL == 'simple':
            return dict(model='simple',
                        path_loss_ref_db=cls.PATH_LOSS_REF_DB,
                        path_loss_exponent=cls.PATH_LOSS_EXPONENT)
        elif cls.MODEL == '3gpp_umi':
            return dict(model='3gpp_umi',
                        frequency=CONFIG_SIM.FREQUENCY,
                        h_bs=cls.UMI_H_BS, h_ut=cls.UMI_H_UT,
                        sigma_sf_los=cls.UMI_SIGMA_SF_LOS,
                        sigma_sf_nlos=cls.UMI_SIGMA_SF_NLOS,
                        rician_k_db=cls.UMI_RICIAN_K_DB)
        elif cls.MODEL == 'umi_correlated':
            return dict(model='umi_correlated',
                        frequency=CONFIG_SIM.FREQUENCY,
                        wavelength=CONFIG_SIM.WAVELENGTH,
                        element_spacing=CONFIG_SIM.ELEMENT_SPACING,
                        h_bs=cls.UMI_H_BS, h_ut=cls.UMI_H_UT,
                        sigma_sf_los=cls.UMI_SIGMA_SF_LOS,
                        sigma_sf_nlos=cls.UMI_SIGMA_SF_NLOS)
        else:  # 'correlated_rayleigh'
            return dict(model='correlated_rayleigh',
                        wavelength=CONFIG_SIM.WAVELENGTH,
                        element_spacing=CONFIG_SIM.ELEMENT_SPACING,
                        path_loss_exponent=cls.PATH_LOSS_EXPONENT,
                        c0_db=cls.C0_DB)


# =====================================================================
# Optimizer Defaults
# =====================================================================

class CONFIG_OPT:
    # Tuning ratio bounds
    RATIO_MIN = 0.40
    RATIO_MAX = 1.60

    # TV regularization
    MU = 30                                     # TV weight for PGA composite (static-mu)

    # PGA-Smooth (baseline single f_t)
    MAX_ITER = 5000                              # max PGA iterations per AO round
    TOLERANCE = 10e-5                            # relative convergence threshold

    # Alternating optimization
    NUM_AO_ROUNDS = 3                           # outer AO rounds (with waterfilling)

    # Backtracking line search (Armijo)
    BACKTRACK_C = 0.01                          # sufficient decrease parameter
    BACKTRACK_BETA = 0.5                        # step shrinkage factor
    BACKTRACK_MAX_ITER = 100                    # max backtracking steps

    # PGA dual (alternating EE/MM blocks)
    DUAL_ITERS_PER_BLOCK = 20                   # PGA steps per EE or MM block
    DUAL_ALT_ROUNDS = 100                       # EE/MM alternation rounds

    # PGA mode for SS (ideal) optimizer
    MODE = 'simultaneous'                       # 'simultaneous' or 'coordinate'
    USE_EXPLICIT_GRADIENT = True                 # use analytic gradient (no autograd)

    # Dual-ascent controller (tuned via controller_comparison_convergence.py)
    DUAL_ASCENT_RHO_KAPPA = 30.0                # kappa dual step size
    DUAL_ASCENT_MU_CAP = 50.0                   # max TV penalty
    DUAL_ASCENT_MU_DECAY = 0.9                  # per-iter decay when feasible
    DUAL_ASCENT_MU_INIT = 20.0                  # pre-seed mu for random init
    DUAL_ASCENT_KAPPA_MAX = 0.12                # kappa target for dual variable

    # Log-barrier controller (tuned via controller_comparison_convergence.py)
    BARRIER_TV_MAX = 0.08                       # barrier wall on TV(r)
    BARRIER_T_INIT = 1.0                        # initial barrier weight
    BARRIER_T_SHRINK = 0.95                     # per-iter decay of t
    BARRIER_T_MIN = 0.8                         # floor on t
    BARRIER_WARMUP_MU = 20.0                    # mu during warm-start
    BARRIER_WARMUP_ITERS = 10                   # warm-start iterations before barrier

    # ADMM parameters
    ADMM_LAM = 100.0                            # ADMM TV weight (= MU)
    ADMM_RHO_INIT = 10.0                        # initial ADMM penalty


# =====================================================================
# Simulation / Experiment Defaults
# =====================================================================

class CONFIG_RUN:
    # Power sweep
    POWER_LEVELS_DBM = list(range(0, 70, 10))    # 0, 5, ..., 50 dBm
    DEFAULT_POWER_DBM = 30.0                    # single-power experiments

    # Monte Carlo
    NUM_TRIALS = 100                            # default trial count
    BASE_SEED = 43                              # reproducibility seed

    # Workers
    @staticmethod
    def num_workers(max_workers=10):
        from multiprocessing import cpu_count
        return min(max_workers, cpu_count())


# =====================================================================
# IEEE TWC Plot Style
# =====================================================================

class CONFIG_PLOT:
    SINGLE_COL = {
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 8,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'legend.fontsize': 8,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
    }
    SINGLE_COL_FIGSIZE = (3.5, 2.8)

    THREE_PANEL = {
        **SINGLE_COL,
        'font.size': 7,
        'axes.labelsize': 8,
        'axes.titlesize': 8,
        'legend.fontsize': 5.5,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
    }
    THREE_PANEL_FIGSIZE = (2.38, 2.2)

    DPI = 300