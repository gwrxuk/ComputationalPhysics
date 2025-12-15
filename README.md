# Computational Physics Problems Library

A comprehensive collection of **research-grade computational physics problems** with rigorous Python solutions, designed to demonstrate advanced scientific programming skills at the PhD level.

## 📚 Overview

This library implements graduate-level physics problems spanning four major domains:

| Domain | Problems | Key Methods |
|--------|----------|-------------|
| **Quantum Mechanics** | Schrödinger equation, tunneling, hydrogen atom, double well | Matrix diagonalization, shooting method, split-operator FFT |
| **Classical Mechanics** | N-body dynamics, double pendulum, Lorenz attractor | Symplectic integrators, Lyapunov exponents, chaos analysis |
| **Statistical Mechanics** | Ising model, molecular dynamics | Monte Carlo (Metropolis, Wolff), velocity Verlet |
| **Electrodynamics** | FDTD, wave equation | Yee algorithm, finite differences, absorbing boundaries |

## 🎯 Design Philosophy

Each problem follows a rigorous framework:

1. **Complete Problem Statement**: Physical context, mathematical formulation, and specific deliverables
2. **Analytical Validation**: Comparison with exact solutions where available
3. **Numerical Implementation**: Clean, documented Python code using NumPy/SciPy
4. **Publication-Quality Visualization**: Matplotlib figures suitable for presentations
5. **Difficulty Classification**: From intermediate (first-year graduate) to expert (publication-ready)

## 🚀 Installation

```bash
# Clone the repository
cd computational_physics

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## 📖 Problem Catalog

### Quantum Mechanics

#### 1. One-Dimensional Schrödinger Equation
**Difficulty**: Intermediate | **Time**: ~3 hours

Solve the time-independent Schrödinger equation for bound states using:
- Matrix diagonalization method
- Shooting method with Numerov algorithm
- Validated against quantum harmonic oscillator exact solutions

```python
from problems.quantum import SchrodingerEquation1D

problem = SchrodingerEquation1D()
result = problem.solve(potential_type="harmonic", n_states=10)
problem.visualize(result)
```

#### 2. Quantum Tunneling
**Difficulty**: Advanced | **Time**: ~4 hours

Analyze barrier penetration phenomena:
- Transfer matrix method for transmission coefficients
- Split-operator FFT for wave packet dynamics
- Resonant tunneling in double-barrier structures

```python
from problems.quantum import QuantumTunneling

tunneling = QuantumTunneling()
result = tunneling.solve(analysis_type="dynamics", V0=5.0)
tunneling.visualize(result)
```

#### 3. Hydrogen Atom Radial Wavefunctions
**Difficulty**: Intermediate | **Time**: ~3 hours

Compute atomic structure:
- Radial equation on logarithmic grid
- Expectation values ⟨r⟩, ⟨1/r⟩
- Comparison with associated Laguerre polynomial solutions

#### 4. Double Well Potential
**Difficulty**: Advanced | **Time**: ~4 hours

Study tunneling splitting and instantons:
- Energy level doublets from tunneling
- WKB approximation comparison
- Time evolution of localized states

---

### Classical Mechanics

#### 5. N-Body Gravitational Dynamics
**Difficulty**: Advanced | **Time**: ~4 hours

Simulate gravitational systems:
- Velocity Verlet (symplectic) integrator
- Kepler problem validation
- Figure-8 three-body choreography
- Energy and angular momentum conservation

```python
from problems.classical import NBodyGravitation

nbody = NBodyGravitation()
result = nbody.solve(system="figure8", n_orbits=3)
nbody.visualize(result)
```

#### 6. Double Pendulum Chaos
**Difficulty**: Intermediate | **Time**: ~3 hours

Demonstrate deterministic chaos:
- Full nonlinear equations from Lagrangian mechanics
- Lyapunov exponent calculation
- Sensitive dependence visualization
- Phase space trajectories

#### 7. Lorenz Attractor
**Difficulty**: Intermediate | **Time**: ~2.5 hours

The paradigmatic strange attractor:
- Full Lyapunov spectrum computation
- Butterfly effect demonstration
- Bifurcation analysis
- Kaplan-Yorke dimension estimate

---

### Statistical Mechanics

#### 8. 2D Ising Model
**Difficulty**: Advanced | **Time**: ~4 hours

Phase transition and critical phenomena:
- Metropolis algorithm implementation
- Wolff cluster algorithm for critical slowing down
- Finite-size scaling analysis
- Critical exponent measurement
- Comparison with Onsager's exact solution (Tc = 2.269...)

```python
from problems.statistical import IsingModel2D

ising = IsingModel2D()
result = ising.solve(L=32, algorithm="wolff")
ising.visualize(result)
```

#### 9. Lennard-Jones Molecular Dynamics
**Difficulty**: Advanced | **Time**: ~4 hours

Classical fluid simulation:
- Velocity Verlet integration
- Periodic boundary conditions
- Berendsen thermostat (NVT ensemble)
- Radial distribution function g(r)
- Pressure via virial theorem

---

### Electrodynamics

#### 10. 1D FDTD Electromagnetics
**Difficulty**: Intermediate | **Time**: ~3 hours

Finite-difference time-domain method:
- Yee algorithm implementation
- Absorbing boundary conditions (Mur ABC)
- Dielectric interface reflection/transmission
- Comparison with Fresnel coefficients

```python
from problems.electrodynamics import FDTD1D

fdtd = FDTD1D()
result = fdtd.solve(dielectric_eps_r=4.0)
fdtd.visualize(result)
```

#### 11. 2D Wave Equation
**Difficulty**: Intermediate | **Time**: ~3 hours

Wave phenomena simulation:
- Point source circular waves
- Two-source interference patterns
- Single and double slit diffraction
- Comparison with Huygens-Fresnel predictions

---

## 🧪 Testing

Run the test suite to verify implementations:

```bash
# Run all tests
pytest tests/ -v

# Run specific domain tests
pytest tests/test_quantum.py -v
pytest tests/test_classical.py -v
pytest tests/test_statistical.py -v

# With coverage report
pytest tests/ --cov=problems --cov-report=html
```

## 📊 Example Outputs

Each problem generates publication-quality figures. Example workflow:

```python
from problems.quantum import SchrodingerEquation1D
import matplotlib.pyplot as plt

# Instantiate problem
problem = SchrodingerEquation1D()

# View problem statement
print(problem.problem_statement())

# Solve with parameters
result = problem.solve(
    potential_type="harmonic",
    method="matrix",
    n_points=500,
    n_states=10
)

# Access numerical results
energies = result.data["energies"]
wavefunctions = result.data["wavefunctions"]

# Compare with analytical
if result.analytical:
    E_exact = result.analytical["energies"]
    print(f"Ground state error: {abs(energies[0] - E_exact[0]):.2e}")

# Generate visualization
fig = problem.visualize(result, save_path="harmonic_oscillator.png")
plt.show()
```

## 🏗️ Project Structure

```
computational_physics/
├── problems/
│   ├── __init__.py
│   ├── framework.py           # Base classes and problem registry
│   ├── quantum/
│   │   ├── schrodinger_1d.py
│   │   ├── quantum_tunneling.py
│   │   ├── hydrogen_atom.py
│   │   └── double_well.py
│   ├── classical/
│   │   ├── n_body.py
│   │   ├── double_pendulum.py
│   │   └── lorenz_attractor.py
│   ├── statistical/
│   │   ├── ising_model.py
│   │   └── molecular_dynamics.py
│   └── electrodynamics/
│       ├── fdtd_1d.py
│       └── wave_equation.py
├── tests/
│   ├── test_quantum.py
│   ├── test_classical.py
│   └── test_statistical.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 🔧 Technical Stack

- **NumPy**: Array operations and linear algebra
- **SciPy**: Sparse matrices, ODE integration, optimization
- **Matplotlib**: Publication-quality visualization
- **Numba**: JIT compilation for Monte Carlo performance
- **SymPy**: Symbolic mathematics (optional)

## 📝 Problem Framework

All problems inherit from `PhysicsProblem` and implement:

```python
class MyProblem(PhysicsProblem):
    @property
    def metadata(self) -> ProblemMetadata:
        """Problem classification and tags."""
        pass
    
    def problem_statement(self) -> str:
        """Formatted problem description."""
        pass
    
    def solve(self, **params) -> SolutionResult:
        """Numerical solution with validation."""
        pass
    
    def visualize(self, result, save_path=None) -> Figure:
        """Publication-quality figures."""
        pass
```

## 📚 References

### Textbooks
- Griffiths, D.J. - *Introduction to Quantum Mechanics*
- Goldstein, H. - *Classical Mechanics*
- Landau & Binder - *A Guide to Monte Carlo Simulations*
- Taflove, A. - *Computational Electrodynamics: The FDTD Method*
- Thijssen, J.M. - *Computational Physics*

### Numerical Methods
- Press et al. - *Numerical Recipes*
- Hairer et al. - *Geometric Numerical Integration*
- Newman & Barkema - *Monte Carlo Methods in Statistical Physics*

## 📄 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

Contributions welcome! Please ensure:
1. Problems follow the `PhysicsProblem` framework
2. Solutions are validated against analytical results
3. Code is documented with clear physics context
4. Tests achieve >90% coverage for new problems

---

*This library demonstrates research-grade computational physics implementations suitable for PhD-level work in theoretical and computational physics.*

