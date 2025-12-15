"""
Electrodynamics Problems
========================

Graduate-level electrodynamics problems including:
- FDTD (Finite-Difference Time-Domain) method
- Electromagnetic wave propagation
- Waveguide analysis
- Antenna radiation patterns
"""

from .fdtd_1d import FDTD1D
from .wave_equation import WaveEquation2D

__all__ = [
    "FDTD1D",
    "WaveEquation2D",
]

