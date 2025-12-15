"""
Statistical Mechanics Problems
==============================

Graduate-level statistical mechanics problems including:
- Ising model and phase transitions
- Monte Carlo methods (Metropolis, Wolff cluster)
- Molecular dynamics
- Critical phenomena and scaling
"""

from .ising_model import IsingModel2D
from .molecular_dynamics import LennardJonesMD

__all__ = [
    "IsingModel2D",
    "LennardJonesMD",
]

