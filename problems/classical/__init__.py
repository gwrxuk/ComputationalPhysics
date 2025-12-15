"""
Classical Mechanics Problems
============================

Graduate-level classical mechanics problems including:
- N-body gravitational dynamics
- Chaotic systems and Lyapunov exponents
- Hamiltonian mechanics and symplectic integrators
- Nonlinear oscillators
"""

from .n_body import NBodyGravitation
from .double_pendulum import DoublePendulum
from .lorenz_attractor import LorenzAttractor

__all__ = [
    "NBodyGravitation",
    "DoublePendulum",
    "LorenzAttractor",
]

