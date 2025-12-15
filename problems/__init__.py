"""
Computational Physics Problems Library
======================================

A collection of research-grade computational physics problems with
rigorous solutions, spanning quantum mechanics, statistical mechanics,
classical dynamics, and electrodynamics.

Problem Categories:
- quantum: Quantum mechanical systems and phenomena
- classical: Classical mechanics and dynamical systems  
- statistical: Statistical mechanics and thermodynamics
- electrodynamics: Electromagnetic phenomena and wave propagation

Each problem module contains:
- Problem statement and physical context
- Analytical derivation where applicable
- Numerical implementation in Python
- Visualization utilities
- Validation against known results
"""

from .framework import (
    PhysicsProblem,
    DifficultyLevel,
    ProblemCategory,
    ProblemRegistry,
)

__version__ = "1.0.0"
__all__ = [
    "PhysicsProblem",
    "DifficultyLevel", 
    "ProblemCategory",
    "ProblemRegistry",
]

