"""Core modules for the Lorentzian SIM model.

Layout:
    sim              — Sim: geometry only (positions, W, k_0, frequency)
    meta_atom        — LorentzianMetaAtom: T, R from tuning ratio r
    t_parameter      — TParameterCascade: cascade math + Psi extraction
    channel_cascade  — ChannelCascade / IdealChannel composers + receiver fns
    util             — geometry helpers (findDistance, etc.)
"""

from .sim import Sim
from .util import findDistance, rayleighSommerfeld, complex_matmul
from .meta_atom import LorentzianMetaAtom, C_0
from .t_parameter import TParameterCascade, verify_t_r_properties
from .channel_cascade import (ChannelCascade, IdealChannel,
                              compute_sinr, compute_sum_rate)

__all__ = [
    'Sim',
    'findDistance',
    'rayleighSommerfeld',
    'complex_matmul',
    'LorentzianMetaAtom',
    'TParameterCascade',
    'verify_t_r_properties',
    'ChannelCascade',
    'IdealChannel',
    'compute_sinr',
    'compute_sum_rate',
    'C_0',
]