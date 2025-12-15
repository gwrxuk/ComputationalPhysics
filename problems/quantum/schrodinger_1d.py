"""
One-Dimensional Time-Independent Schrödinger Equation
=====================================================

Problem: Solve the time-independent Schrödinger equation for arbitrary
potentials using the shooting method and matrix diagonalization.

Physical Context:
The stationary states of quantum systems are determined by the eigenvalue
equation Ĥψ = Eψ. For one-dimensional systems, this reduces to:

    -ℏ²/2m d²ψ/dx² + V(x)ψ = Eψ

This problem explores numerical methods for finding bound state energies
and wavefunctions for various potential configurations.

Difficulty: INTERMEDIATE (First-year graduate level)
"""

import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Callable, Dict, List, Optional, Tuple

from ..framework import (
    PhysicsProblem,
    ProblemMetadata,
    ProblemCategory,
    DifficultyLevel,
    SolutionResult,
    ProblemRegistry,
)


@ProblemRegistry.register
class SchrodingerEquation1D(PhysicsProblem):
    """
    Numerical solution of the 1D time-independent Schrödinger equation.
    
    Implements two complementary methods:
    1. Shooting method: Integration with energy eigenvalue search
    2. Matrix method: Discretization and diagonalization
    
    Both methods are validated against analytical solutions for the
    quantum harmonic oscillator.
    """
    
    # Physical constants (atomic units: ℏ = m_e = e = 1)
    HBAR = 1.0
    MASS = 1.0
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="1D Schrödinger Equation: Bound States in Arbitrary Potentials",
            category=ProblemCategory.QUANTUM_MECHANICS,
            secondary_tags=[
                "eigenvalue problem",
                "shooting method", 
                "matrix diagonalization",
                "harmonic oscillator",
                "bound states"
            ],
            difficulty=DifficultyLevel.INTERMEDIATE,
            prerequisites=[
                "Quantum mechanics fundamentals",
                "Linear algebra (eigenvalue problems)",
                "Numerical ODEs",
            ],
            references=[
                "Griffiths, D.J. - Introduction to Quantum Mechanics, Ch. 2",
                "Thijssen, J.M. - Computational Physics, Ch. 3",
            ],
            estimated_time=3.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  ONE-DIMENSIONAL TIME-INDEPENDENT SCHRÖDINGER EQUATION                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
The stationary states of a quantum particle in a potential V(x) are determined
by the time-independent Schrödinger equation:

            ℏ²   d²ψ
         - ──── ──── + V(x)ψ(x) = Eψ(x)
            2m   dx²

For bound states, we require ψ(x) → 0 as x → ±∞.

PROBLEM FORMULATION
───────────────────
Given a potential V(x), find the discrete bound state energies {Eₙ} and 
corresponding normalized wavefunctions {ψₙ(x)}.

SPECIFIC TASKS
──────────────
1. Implement the SHOOTING METHOD:
   - Integrate the Schrödinger equation from both boundaries
   - Match solutions at a classically forbidden point
   - Use root-finding to locate eigenvalues
   
2. Implement the MATRIX METHOD:
   - Discretize the Hamiltonian on a spatial grid
   - Construct the tridiagonal matrix representation
   - Diagonalize to find eigenvalues and eigenvectors
   
3. VALIDATE against the quantum harmonic oscillator V(x) = ½mω²x²:
   - Analytical energies: Eₙ = ℏω(n + ½)
   - Compare numerical eigenvalues to analytical values
   
4. EXTENSION: Apply to anharmonic potential V(x) = ½mω²x² + λx⁴:
   - Investigate energy level shifts as function of λ
   - Compare with perturbation theory predictions

DELIVERABLES
────────────
• Eigenvalue spectrum for first 10 bound states
• Probability density |ψₙ(x)|² plots
• Convergence analysis with grid resolution
• Comparison of shooting vs. matrix method efficiency
"""

    def harmonic_potential(self, x: NDArray, omega: float = 1.0) -> NDArray:
        """Quantum harmonic oscillator potential: V(x) = ½mω²x²"""
        return 0.5 * self.MASS * omega**2 * x**2
    
    def anharmonic_potential(
        self, x: NDArray, omega: float = 1.0, lmbda: float = 0.1
    ) -> NDArray:
        """Anharmonic potential: V(x) = ½mω²x² + λx⁴"""
        return 0.5 * self.MASS * omega**2 * x**2 + lmbda * x**4
    
    def double_well_potential(
        self, x: NDArray, a: float = 2.0, b: float = 0.5
    ) -> NDArray:
        """Double well potential: V(x) = b(x² - a²)²"""
        return b * (x**2 - a**2)**2

    def solve_matrix_method(
        self,
        potential: Callable[[NDArray], NDArray],
        x_min: float,
        x_max: float,
        n_points: int,
        n_states: int = 10,
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Solve Schrödinger equation using matrix diagonalization.
        
        Discretizes the Hamiltonian:
        H_{ij} = -ℏ²/(2m·dx²) · (δ_{i,j+1} - 2δ_{ij} + δ_{i,j-1}) + V(xᵢ)δᵢⱼ
        
        Returns:
            Tuple of (energies, wavefunctions, x_grid)
        """
        # Create spatial grid (exclude boundaries where ψ = 0)
        x = np.linspace(x_min, x_max, n_points + 2)[1:-1]
        dx = x[1] - x[0]
        
        # Kinetic energy coefficient
        kinetic_coeff = self.HBAR**2 / (2 * self.MASS * dx**2)
        
        # Build tridiagonal Hamiltonian matrix
        # Main diagonal: 2·T + V(x)
        main_diag = 2 * kinetic_coeff + potential(x)
        # Off-diagonals: -T
        off_diag = -kinetic_coeff * np.ones(n_points - 1)
        
        # Construct sparse-like tridiagonal matrix
        H = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
        
        # Solve eigenvalue problem
        energies, wavefunctions = linalg.eigh(H)
        
        # Select requested number of states
        energies = energies[:n_states]
        wavefunctions = wavefunctions[:, :n_states]
        
        # Normalize wavefunctions
        for i in range(n_states):
            norm = np.sqrt(np.trapz(wavefunctions[:, i]**2, x))
            wavefunctions[:, i] /= norm
        
        return energies, wavefunctions, x
    
    def solve_shooting_method(
        self,
        potential: Callable[[NDArray], NDArray],
        x_min: float,
        x_max: float,
        energy_range: Tuple[float, float],
        n_states: int = 10,
        n_points: int = 1000,
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Solve Schrödinger equation using the shooting method.
        
        Integrates from both boundaries and matches at classical turning point.
        Uses Numerov algorithm for high accuracy second-order ODEs.
        
        Returns:
            Tuple of (energies, wavefunctions, x_grid)
        """
        x = np.linspace(x_min, x_max, n_points)
        dx = x[1] - x[0]
        V = potential(x)
        
        def numerov_integrate(E: float, x: NDArray, V: NDArray, dx: float) -> NDArray:
            """Numerov algorithm for d²ψ/dx² = f(x)ψ"""
            n = len(x)
            psi = np.zeros(n)
            
            # k²(x) = 2m(E - V(x))/ℏ²
            k_sq = 2 * self.MASS * (E - V) / self.HBAR**2
            g = 1 + dx**2 * k_sq / 12
            
            # Boundary conditions for bound state
            psi[0] = 0
            psi[1] = 1e-10  # Small initial value
            
            # Forward integration using Numerov
            for i in range(1, n - 1):
                psi[i + 1] = ((12 - 10 * g[i]) * psi[i] - g[i - 1] * psi[i - 1]) / g[i + 1]
            
            return psi
        
        def matching_function(E: float) -> float:
            """Returns mismatch at right boundary (should be zero for eigenvalue)"""
            psi = numerov_integrate(E, x, V, dx)
            return psi[-1]  # Should vanish at boundary
        
        # Find eigenvalues by detecting sign changes
        E_test = np.linspace(energy_range[0], energy_range[1], 1000)
        eigenvalues = []
        
        prev_sign = np.sign(matching_function(E_test[0]))
        for E in E_test[1:]:
            current_sign = np.sign(matching_function(E))
            if current_sign != prev_sign and len(eigenvalues) < n_states:
                # Root exists between prev and current E
                try:
                    E_eigen = brentq(matching_function, E - (E_test[1] - E_test[0]), E)
                    eigenvalues.append(E_eigen)
                except ValueError:
                    pass
            prev_sign = current_sign
        
        # Compute wavefunctions for found eigenvalues
        energies = np.array(eigenvalues[:n_states])
        wavefunctions = np.zeros((n_points, len(energies)))
        
        for i, E in enumerate(energies):
            psi = numerov_integrate(E, x, V, dx)
            # Normalize
            norm = np.sqrt(np.trapz(psi**2, x))
            if norm > 0:
                wavefunctions[:, i] = psi / norm
        
        return energies, wavefunctions, x
    
    def analytical_harmonic(
        self, n_states: int = 10, omega: float = 1.0
    ) -> NDArray:
        """Analytical energies for quantum harmonic oscillator."""
        n = np.arange(n_states)
        return self.HBAR * omega * (n + 0.5)
    
    def solve(
        self,
        potential_type: str = "harmonic",
        method: str = "matrix",
        x_min: float = -10.0,
        x_max: float = 10.0,
        n_points: int = 500,
        n_states: int = 10,
        omega: float = 1.0,
        lmbda: float = 0.0,
        **kwargs
    ) -> SolutionResult:
        """
        Solve the 1D Schrödinger equation.
        
        Args:
            potential_type: "harmonic", "anharmonic", or "double_well"
            method: "matrix" or "shooting"
            x_min, x_max: Spatial domain boundaries
            n_points: Number of grid points
            n_states: Number of bound states to compute
            omega: Oscillator frequency
            lmbda: Anharmonic coupling strength
        """
        # Select potential
        if potential_type == "harmonic":
            potential = lambda x: self.harmonic_potential(x, omega)
        elif potential_type == "anharmonic":
            potential = lambda x: self.anharmonic_potential(x, omega, lmbda)
        elif potential_type == "double_well":
            potential = lambda x: self.double_well_potential(x)
        else:
            raise ValueError(f"Unknown potential type: {potential_type}")
        
        # Solve using selected method
        if method == "matrix":
            energies, wavefunctions, x = self.solve_matrix_method(
                potential, x_min, x_max, n_points, n_states
            )
        elif method == "shooting":
            E_max = potential(np.array([0.0]))[0] + 20 * omega  # Estimate max energy
            energies, wavefunctions, x = self.solve_shooting_method(
                potential, x_min, x_max, (0.0, E_max), n_states, n_points
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Prepare result
        result_data = {
            "energies": energies,
            "wavefunctions": wavefunctions,
            "x": x,
            "potential": potential(x),
        }
        
        # Analytical comparison for harmonic oscillator
        analytical = None
        if potential_type == "harmonic":
            analytical = {"energies": self.analytical_harmonic(n_states, omega)}
        
        # Compute error estimate
        error = None
        if analytical is not None:
            n_compare = min(len(energies), len(analytical["energies"]))
            error = np.max(np.abs(
                energies[:n_compare] - analytical["energies"][:n_compare]
            ))
        
        return SolutionResult(
            data=result_data,
            analytical=analytical,
            error_estimate=error,
            metadata={
                "method": method,
                "potential_type": potential_type,
                "n_points": n_points,
            }
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None,
        n_states_plot: int = 5
    ) -> Figure:
        """
        Generate publication-quality visualization.
        
        Creates:
        - Energy level diagram
        - Probability density plots
        - Wavefunction overlay on potential
        """
        x = result.data["x"]
        V = result.data["potential"]
        energies = result.data["energies"]
        wavefunctions = result.data["wavefunctions"]
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Color scheme
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_states_plot))
        
        # Plot 1: Wavefunctions on potential
        ax1 = axes[0]
        ax1.plot(x, V, 'k-', linewidth=2, label='V(x)')
        
        for i in range(min(n_states_plot, len(energies))):
            E = energies[i]
            psi = wavefunctions[:, i]
            # Scale wavefunction for visibility and offset by energy
            scale = 0.3 * (energies[1] - energies[0]) if len(energies) > 1 else 1
            ax1.fill_between(x, E, E + scale * psi**2, alpha=0.5, color=colors[i])
            ax1.axhline(E, color=colors[i], linestyle='--', alpha=0.7)
        
        ax1.set_xlabel('Position x (a.u.)', fontsize=12)
        ax1.set_ylabel('Energy (a.u.)', fontsize=12)
        ax1.set_title('Wavefunctions and Energy Levels', fontsize=14)
        ax1.set_xlim(x[0], x[-1])
        ax1.set_ylim(0, energies[min(n_states_plot, len(energies))-1] * 1.5)
        
        # Plot 2: Energy level comparison
        ax2 = axes[1]
        n = np.arange(len(energies))
        ax2.plot(n, energies, 'o-', markersize=8, color='steelblue', label='Numerical')
        
        if result.analytical is not None:
            E_analytical = result.analytical["energies"][:len(energies)]
            ax2.plot(n, E_analytical, 's--', markersize=6, color='crimson', 
                    label='Analytical', alpha=0.7)
        
        ax2.set_xlabel('Quantum Number n', fontsize=12)
        ax2.set_ylabel('Energy Eₙ (a.u.)', fontsize=12)
        ax2.set_title('Energy Spectrum', fontsize=14)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Probability densities
        ax3 = axes[2]
        for i in range(min(n_states_plot, len(energies))):
            psi = wavefunctions[:, i]
            ax3.plot(x, psi**2, color=colors[i], linewidth=1.5, 
                    label=f'n={i}, E={energies[i]:.3f}')
        
        ax3.set_xlabel('Position x (a.u.)', fontsize=12)
        ax3.set_ylabel('|ψₙ(x)|²', fontsize=12)
        ax3.set_title('Probability Densities', fontsize=14)
        ax3.legend(fontsize=9, loc='upper right')
        ax3.set_xlim(x[0], x[-1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of the Schrödinger equation solver."""
    problem = SchrodingerEquation1D()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("SOLUTION")
    print("=" * 60)
    
    # Solve harmonic oscillator
    result = problem.solve(
        potential_type="harmonic",
        method="matrix",
        n_points=500,
        n_states=10,
        omega=1.0
    )
    
    print("\nHarmonic Oscillator Eigenvalues:")
    print("-" * 40)
    print(f"{'n':>3} {'Numerical':>12} {'Analytical':>12} {'Error':>12}")
    print("-" * 40)
    
    for i, E in enumerate(result.data["energies"]):
        E_exact = result.analytical["energies"][i]
        error = abs(E - E_exact)
        print(f"{i:>3} {E:>12.6f} {E_exact:>12.6f} {error:>12.2e}")
    
    print(f"\nMaximum error: {result.error_estimate:.2e}")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

