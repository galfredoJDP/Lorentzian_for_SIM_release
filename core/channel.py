"""Channel generation: simple Rayleigh or 3GPP TR 38.901 UMi-Street Canyon.

Usage:
    from core.channel import generate_user_positions, generate_H_RI
    positions, distances = generate_user_positions(K, room_side, min_dist, rng)
    H_RI = generate_H_RI(K, N, distances, rng, model='simple', ...)
"""

import numpy as np
import torch

C_0 = 299_792_458.0  # speed of light (m/s)


def generate_user_positions(K, room_side, min_distance, rng):
    """Generate K random user positions and their 2D distances from the origin.

    Returns:
        positions: (K, 2) array of (x, y) coordinates
        distances_2d: (K,) array of 2D distances from origin
    """
    positions = np.empty((K, 2))
    count = 0
    while count < K:
        pt = rng.uniform(0, room_side, size=2)
        if np.sqrt(pt[0]**2 + pt[1]**2) >= min_distance:
            positions[count] = pt
            count += 1
    distances_2d = np.sqrt(positions[:, 0]**2 + positions[:, 1]**2)
    return positions, distances_2d


def generate_H_RI(K, N, distances_2d, rng, model='simple', **kwargs):
    """Generate (K, N) complex64 channel matrix H_RI.

    Parameters
    ----------
    K : int
        Number of users.
    N : int
        Number of RIS elements (first layer).
    distances_2d : (K,) array
        2D distances from each user to the SIM.
    rng : np.random.Generator
        Random number generator.
    model : str
        'simple' or '3gpp_umi'.

    Keyword arguments for 'simple':
        path_loss_ref_db : float  (default -30.0)
        path_loss_exponent : float  (default 2.0)

    Keyword arguments for '3gpp_umi':
        frequency : float  (Hz, e.g. 28e9)
        h_bs : float  (BS height in m, default 10.0)
        h_ut : float  (UT height in m, default 1.5)
        sigma_sf_los : float  (shadow fading std in dB, default 4.0)
        sigma_sf_nlos : float  (shadow fading std in dB, default 7.82)
        rician_k_db : float  (Rician K-factor in dB for LOS, default 9.0)

    Returns
    -------
    H_RI : torch.Tensor, shape (K, N), dtype complex64
    """
    if model == 'simple':
        return _generate_simple(K, N, distances_2d, rng, **kwargs)
    elif model == '3gpp_umi':
        return _generate_3gpp_umi(K, N, distances_2d, rng, **kwargs)
    elif model == 'correlated_rayleigh':
        return _generate_correlated_rayleigh(K, N, distances_2d, rng, **kwargs)
    elif model == 'umi_correlated':
        return _generate_umi_correlated(K, N, distances_2d, rng, **kwargs)
    else:
        raise ValueError(f"Unknown channel model: {model!r}")


# =====================================================================
# Simple Rayleigh
# =====================================================================

def _generate_simple(K, N, distances_2d, rng, *,
                     path_loss_ref_db=-30.0, path_loss_exponent=2.0):
    """Simple path loss + i.i.d. Rayleigh fading."""
    path_gain = (10.0 ** (path_loss_ref_db / 10.0)) * \
                (1.0 / distances_2d) ** path_loss_exponent
    sg = np.sqrt(path_gain)
    H = (sg[:, None] / np.sqrt(2)) * (
        rng.standard_normal((K, N)) + 1j * rng.standard_normal((K, N)))
    return torch.from_numpy(H).to(torch.complex128)


# =====================================================================
# 3GPP TR 38.901 UMi-Street Canyon (Table 7.4.1-1)
# =====================================================================

def _umi_los_probability(d_2d):
    """LOS probability per Table 7.4.2-1 (UMi-Street Canyon)."""
    prob = np.ones_like(d_2d)
    far = d_2d > 18.0
    prob[far] = 18.0 / d_2d[far] + np.exp(-d_2d[far] / 36.0) * (1.0 - 18.0 / d_2d[far])
    return prob


def _umi_path_loss_db(d_2d, fc_ghz, h_bs, h_ut, is_los):
    """Path loss in dB per Table 7.4.1-1 (UMi-Street Canyon).

    Uses PL1 (d_2D <= d'_BP branch) since d'_BP >> room size at 28 GHz.
    """
    d_3d = np.sqrt(d_2d**2 + (h_bs - h_ut)**2)
    pl = np.empty_like(d_2d)

    # LOS: PL1 = 32.4 + 21*log10(d_3D) + 20*log10(fc)
    los = is_los
    pl[los] = 32.4 + 21.0 * np.log10(d_3d[los]) + 20.0 * np.log10(fc_ghz)

    # NLOS: PL = max(PL_LOS, PL_NLOS)
    nlos = ~is_los
    if np.any(nlos):
        pl_los_nlos = 32.4 + 21.0 * np.log10(d_3d[nlos]) + 20.0 * np.log10(fc_ghz)
        pl_nlos = (35.3 * np.log10(d_3d[nlos]) + 22.4
                   + 21.3 * np.log10(fc_ghz)
                   - 0.3 * (h_ut - 1.5))
        pl[nlos] = np.maximum(pl_los_nlos, pl_nlos)

    return pl


def _generate_3gpp_umi(K, N, distances_2d, rng, *,
                       frequency, h_bs=10.0, h_ut=1.5,
                       sigma_sf_los=4.0, sigma_sf_nlos=7.82,
                       rician_k_db=9.0):
    """3GPP TR 38.901 UMi-Street Canyon channel model."""
    fc_ghz = frequency / 1e9

    # LOS/NLOS determination per user
    los_prob = _umi_los_probability(distances_2d)
    is_los = rng.random(K) < los_prob

    # Path loss (dB)
    pl_db = _umi_path_loss_db(distances_2d, fc_ghz, h_bs, h_ut, is_los)

    # Shadow fading (dB)
    sigma_sf = np.where(is_los, sigma_sf_los, sigma_sf_nlos)
    sf_db = rng.standard_normal(K) * sigma_sf

    # Total path gain (linear)
    total_pl_db = pl_db + sf_db
    path_gain = 10.0 ** (-total_pl_db / 10.0)
    sg = np.sqrt(path_gain)

    # Small-scale fading per user
    H = np.empty((K, N), dtype=np.complex128)
    rician_k_lin = 10.0 ** (rician_k_db / 10.0)

    for k in range(K):
        if is_los[k]:
            # Rician: h = sqrt(K/(K+1)) * e^{j*theta} + sqrt(1/(K+1)) * CN(0,1)
            theta = rng.uniform(0, 2 * np.pi)
            los_component = np.sqrt(rician_k_lin / (rician_k_lin + 1.0)) * np.exp(1j * theta)
            nlos_component = (np.sqrt(1.0 / (rician_k_lin + 1.0)) / np.sqrt(2)) * (
                rng.standard_normal(N) + 1j * rng.standard_normal(N))
            H[k] = sg[k] * (los_component + nlos_component)
        else:
            # Rayleigh: CN(0,1)
            H[k] = (sg[k] / np.sqrt(2)) * (
                rng.standard_normal(N) + 1j * rng.standard_normal(N))

    return torch.from_numpy(H).to(torch.complex128)


# =====================================================================
# Spatially Correlated Rayleigh (Shi et al., IEEE TWC 2026)
# =====================================================================

def _sinc_covariance(N, element_spacing, wavelength):
    """Build (N, N) spatial covariance R with R_{n,n'} = sinc(2*d_{n,n'}/lambda).

    Assumes square grid with sqrt(N) x sqrt(N) elements.
    """
    gs = int(np.sqrt(N))
    assert gs * gs == N, f"N={N} must be a perfect square"

    idx = np.arange(gs)
    gx, gy = np.meshgrid(idx, idx)
    pos = np.stack([gx.ravel(), gy.ravel()], axis=1) * element_spacing  # (N, 2)

    diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 2)
    dist = np.sqrt((diff ** 2).sum(axis=2))    # (N, N)

    R = np.sinc(2.0 * dist / wavelength)
    return R


def _generate_correlated_rayleigh(K, N, distances_2d, rng, *,
                                  wavelength, element_spacing,
                                  path_loss_exponent=3.5,
                                  c0_db=-40.0,
                                  d_ref=1.0,
                                  alpha=0.0):
    """Spatially correlated Rayleigh fading (An et al., IEEE TWC 2025).

    h_SIM,k ~ CN(0, beta_k * R)  where:
      R_{n,n'} = sinc(2*d_{n,n'}/lambda)
      beta_k = C_0 * (d_k/d_ref)^(-path_loss_exponent)
      C_0 = 10^(c0_db/10)  (default -40 dB per An et al.)

    `alpha` ∈ [0, 1] injects an inter-user shared spatial mode:
      h_k = sqrt(beta_k) * (alpha * v_shared + sqrt(1 - alpha^2) * L_chol @ w_k)
    where v_shared = L_chol @ w_shared is drawn once per realization.
    α=0 recovers the iid-per-user behavior; α=1 makes all users share the
    same channel direction (degenerate). E[h_k h_j^H] = α^2 * sqrt(β_k β_j) * R
    for k != j, so α^2 is the power-domain sharing fraction.
    """
    C_0 = 10.0 ** (c0_db / 10.0)
    beta = C_0 * (distances_2d / d_ref) ** (-path_loss_exponent)

    R = _sinc_covariance(N, element_spacing, wavelength)
    R += 1e-10 * np.eye(N)
    L_chol = np.linalg.cholesky(R)

    w_shared = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
    v_shared = L_chol @ w_shared
    keep_indep = np.sqrt(max(1.0 - alpha * alpha, 0.0))

    H = np.empty((K, N), dtype=np.complex128)
    for k in range(K):
        w = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
        h_unit = alpha * v_shared + keep_indep * (L_chol @ w)
        H[k] = np.sqrt(beta[k]) * h_unit

    return torch.from_numpy(H).to(torch.complex128)


# =====================================================================
# Hybrid: UMi large-scale + sinc-correlated small-scale
# =====================================================================

def _generate_umi_correlated(K, N, distances_2d, rng, *,
                             frequency, wavelength, element_spacing,
                             h_bs=10.0, h_ut=1.5,
                             sigma_sf_los=4.0, sigma_sf_nlos=7.82,
                             alpha=0.0):
    """UMi path loss & shadow fading + spatially correlated Rayleigh fading.

    Large-scale (per-user):
        3GPP TR 38.901 UMi-Street Canyon path loss + log-normal shadow fading.

    Small-scale (across meta-atoms):
        h_k ~ CN(0, beta_k * R)  where  R_{n,n'} = sinc(2*d_{n,n'}/lambda)
        and  beta_k = 10^(-PL_k/10)  is the UMi path gain (linear).

    `alpha` ∈ [0, 1] injects an inter-user shared spatial mode; see
    `_generate_correlated_rayleigh` for the mixing formula and semantics.
    """
    fc_ghz = frequency / 1e9

    # --- Large-scale: UMi LOS/NLOS, path loss, shadow fading ---
    los_prob = _umi_los_probability(distances_2d)
    is_los = rng.random(K) < los_prob

    pl_db = _umi_path_loss_db(distances_2d, fc_ghz, h_bs, h_ut, is_los)

    sigma_sf = np.where(is_los, sigma_sf_los, sigma_sf_nlos)
    sf_db = rng.standard_normal(K) * sigma_sf

    total_pl_db = pl_db + sf_db
    beta = 10.0 ** (-total_pl_db / 10.0)  # per-user path gain (linear)

    # --- Small-scale: sinc-correlated Rayleigh with inter-user mixing ---
    R = _sinc_covariance(N, element_spacing, wavelength)
    R += 1e-10 * np.eye(N)
    L_chol = np.linalg.cholesky(R)

    w_shared = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
    v_shared = L_chol @ w_shared
    keep_indep = np.sqrt(max(1.0 - alpha * alpha, 0.0))

    H = np.empty((K, N), dtype=np.complex128)
    for k in range(K):
        w = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
        h_unit = alpha * v_shared + keep_indep * (L_chol @ w)
        H[k] = np.sqrt(beta[k]) * h_unit

    return torch.from_numpy(H).to(torch.complex128)
