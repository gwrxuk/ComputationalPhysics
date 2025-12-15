"""
Quantum Mechanics Problems
==========================

Graduate-level quantum mechanics problems including:
- Time-independent Schrödinger equation solvers
- Quantum tunneling and barrier penetration
- Perturbation theory applications
- Variational methods
- Quantum harmonic oscillator extensions
"""

from .schrodinger_1d import SchrodingerEquation1D
from .quantum_tunneling import QuantumTunneling
from .hydrogen_atom import HydrogenAtomRadial
from .double_well import DoubleWellPotential

__all__ = [
    "SchrodingerEquation1D",
    "QuantumTunneling", 
    "HydrogenAtomRadial",
    "DoubleWellPotential",
]

