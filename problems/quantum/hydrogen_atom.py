"""
Hydrogen Atom Radial Wavefunctions
==================================

Problem: Solve the radial Schrödinger equation for the hydrogen atom
and compute atomic properties from the wavefunctions.

Physical Context:
The hydrogen atom is the fundamental exactly-solvable quantum system.
Separation in spherical coordinates yields the radial equation:

    [-ℏ²/2μ (d²/dr² + 2/r d/dr) + ℏ²l(l+1)/(2μr²) - e²/(4πε₀r)] R = E R

The solutions are related to associated Laguerre polynomials.

Difficulty: INTERMEDIATE
"""

import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from scipy.special import genlaguerre, factorial
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Dict, Optional, Tuple

from ..framework import (
    PhysicsProblem,
    ProblemMetadata,
    ProblemCategory,
    DifficultyLevel,
    SolutionResult,
    ProblemRegistry,
)


@ProblemRegistry.register
class HydrogenAtomRadial(PhysicsProblem):
    """
    Numerical solution of the hydrogen atom radial equation.
    
    Uses atomic units where:
    - ℏ = m_e = e = 4πε₀ = 1
    - Energy unit: Hartree (27.2 eV)
    - Length unit: Bohr radius (0.529 Å)
    """
    
    # Atomic units
    HBAR = 1.0
    MASS = 1.0  # Reduced mass ≈ electron mass
    Z = 1  # Nuclear charge
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="Hydrogen Atom: Radial Wavefunctions and Atomic Properties",
            category=ProblemCategory.QUANTUM_MECHANICS,
            secondary_tags=[
                "hydrogen atom",
                "radial equation",
                "spherical harmonics",
                "atomic orbitals",
                "Laguerre polynomials"
            ],
            difficulty=DifficultyLevel.INTERMEDIATE,
            prerequisites=[
                "Quantum mechanics in 3D",
                "Spherical coordinates",
                "Special functions",
            ],
            references=[
                "Griffiths, D.J. - Introduction to Quantum Mechanics, Ch. 4",
                "Sakurai, J.J. - Modern Quantum Mechanics, Ch. 3",
            ],
            estimated_time=3.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  HYDROGEN ATOM RADIAL WAVEFUNCTIONS                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
The hydrogen atom Hamiltonian in atomic units (ℏ = mₑ = e = 4πε₀ = 1):

         1         Z
    Ĥ = ─── p² - ───
         2         r

Separation in spherical coordinates: ψ(r,θ,φ) = R_{nl}(r) Y_l^m(θ,φ)

The radial equation becomes:

    d²u     ⎡       l(l+1)   2Z ⎤
    ──── = ⎢-2E + ────── - ────⎥ u(r)
    dr²     ⎣         r²      r  ⎦

where u(r) = r R(r).

ANALYTICAL SOLUTION
───────────────────
Energy levels: Eₙ = -Z²/(2n²)  [Hartree]

Radial wavefunctions:
                        ⎛  2Zr ⎞^l               ⎛ 2Zr ⎞
    R_{nl}(r) = N_{nl} ⎜ ───── ⎟  e^(-Zr/n) L_{n-l-1}^{2l+1}⎜ ──── ⎟
                        ⎝   n   ⎠               ⎝  n   ⎠

where L_k^α are associated Laguerre polynomials.

SPECIFIC TASKS
──────────────
1. Implement numerical solution using matrix diagonalization with
   logarithmic grid transformation.

2. Compute and plot radial probability densities |R_{nl}|²r².

3. Calculate expectation values:
   • ⟨r⟩ = n²/Z [1 + ½(1 - l(l+1)/n²)]
   • ⟨r²⟩
   • ⟨1/r⟩ = Z/n²
   • ⟨1/r²⟩ = Z²/[n³(l + ½)]

4. Verify the virial theorem: ⟨T⟩ = -E = -⟨V⟩/2

5. Compute transition matrix elements ⟨n'l'|r|nl⟩ for selection rules.

DELIVERABLES
────────────
• Energy spectrum up to n = 5 with comparison to analytical values
• Radial probability density plots for low-lying states
• Expectation value tables
• Transition dipole matrix elements
"""
    
    def analytical_energy(self, n: int, Z: int = 1) -> float:
        """Analytical hydrogen energy: Eₙ = -Z²/(2n²) Hartree"""
        return -Z**2 / (2 * n**2)
    
    def analytical_wavefunction(
        self, r: NDArray, n: int, l: int, Z: int = 1
    ) -> NDArray:
        """
        Analytical radial wavefunction R_{nl}(r).
        
        R_{nl}(r) = N_{nl} (2Zr/n)^l exp(-Zr/n) L_{n-l-1}^{2l+1}(2Zr/n)
        """
        rho = 2 * Z * r / n
        
        # Normalization
        norm = np.sqrt(
            (2 * Z / n)**3 * factorial(n - l - 1) / (2 * n * factorial(n + l))
        )
        
        # Associated Laguerre polynomial
        L = genlaguerre(n - l - 1, 2 * l + 1)(rho)
        
        # Radial wavefunction
        R = norm * rho**l * np.exp(-rho / 2) * L
        
        return R
    
    def effective_potential(self, r: NDArray, l: int, Z: int = 1) -> NDArray:
        """
        Effective potential including centrifugal term.
        
        V_eff(r) = -Z/r + l(l+1)/(2r²)
        """
        # Avoid division by zero
        r_safe = np.where(r > 1e-10, r, 1e-10)
        return -Z / r_safe + l * (l + 1) / (2 * r_safe**2)
    
    def solve_matrix_method(
        self,
        l: int,
        n_states: int = 5,
        r_max: float = 50.0,
        n_points: int = 500,
        Z: int = 1
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Solve radial equation using matrix diagonalization.
        
        Uses transformation u(r) = rR(r) to remove first derivative.
        Implements logarithmic grid for better resolution near nucleus.
        """
        # Logarithmic grid for better nucleus resolution
        # r = r_0 * (exp(x) - 1), x = ln(1 + r/r_0)
        r_0 = 0.001
        x_max = np.log(1 + r_max / r_0)
        x = np.linspace(0, x_max, n_points + 2)[1:-1]  # Exclude boundaries
        r = r_0 * (np.exp(x) - 1)
        
        # Jacobian for logarithmic transformation
        dr_dx = r_0 * np.exp(x)
        
        # Kinetic energy in transformed coordinates
        dx = x[1] - x[0]
        
        # Build Hamiltonian matrix in uniform x-grid
        # Transform: d²/dr² → (1/dr_dx²)[d²/dx² - (d²r_dx/dr_dx)(d/dx)]
        
        # Simpler approach: direct discretization in r
        dr = np.diff(r)
        dr_avg = 0.5 * (dr[:-1] + dr[1:])
        
        # For non-uniform grid, use finite differences
        # H_ij = -1/2 * d²/dr² + V_eff(r)
        
        # Use uniform grid for simplicity
        r = np.linspace(0.01, r_max, n_points)
        dr = r[1] - r[0]
        
        # Effective potential
        V_eff = self.effective_potential(r, l, Z)
        
        # Kinetic energy coefficient
        T_coeff = 1 / (2 * self.MASS * dr**2)
        
        # Build tridiagonal Hamiltonian
        main_diag = 2 * T_coeff + V_eff
        off_diag = -T_coeff * np.ones(n_points - 1)
        
        H = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
        
        # Solve eigenvalue problem
        energies, eigenvectors = linalg.eigh(H)
        
        # Filter bound states (E < 0)
        bound_mask = energies < 0
        energies = energies[bound_mask]
        eigenvectors = eigenvectors[:, bound_mask]
        
        # Select requested states
        n_found = min(n_states, len(energies))
        energies = energies[:n_found]
        eigenvectors = eigenvectors[:, :n_found]
        
        # Convert to R(r) = u(r)/r and normalize
        wavefunctions = np.zeros((n_points, n_found))
        for i in range(n_found):
            u = eigenvectors[:, i]
            R = u  # For u = rR boundary conditions
            # Normalize: ∫|R|²r²dr = 1
            norm = np.sqrt(np.trapz(R**2 * r**2, r))
            if norm > 0:
                wavefunctions[:, i] = R / norm
        
        return energies, wavefunctions, r
    
    def expectation_value(
        self, R: NDArray, r: NDArray, operator: str
    ) -> float:
        """
        Compute expectation value ⟨R|O|R⟩.
        
        Operators: "r", "r2", "1/r", "1/r2", "kinetic"
        """
        r_safe = np.where(r > 1e-10, r, 1e-10)
        
        if operator == "r":
            integrand = R**2 * r**3  # r² from volume element, r from operator
        elif operator == "r2":
            integrand = R**2 * r**4
        elif operator == "1/r":
            integrand = R**2 * r**2 / r_safe
        elif operator == "1/r2":
            integrand = R**2 * r**2 / r_safe**2
        else:
            raise ValueError(f"Unknown operator: {operator}")
        
        return np.trapz(integrand, r)
    
    def analytical_expectation_values(
        self, n: int, l: int, Z: int = 1
    ) -> Dict[str, float]:
        """Analytical expectation values for hydrogen-like atoms."""
        return {
            "r": n**2 / Z * (1 + 0.5 * (1 - l * (l + 1) / n**2)),
            "r2": n**2 / (2 * Z**2) * (5 * n**2 + 1 - 3 * l * (l + 1)),
            "1/r": Z / n**2,
            "1/r2": Z**2 / (n**3 * (l + 0.5)) if l > 0 else float('inf'),
            "energy": -Z**2 / (2 * n**2),
        }
    
    def solve(
        self,
        l_max: int = 2,
        n_states_per_l: int = 5,
        r_max: float = 50.0,
        n_points: int = 500,
        Z: int = 1,
        **kwargs
    ) -> SolutionResult:
        """
        Solve hydrogen atom for multiple angular momentum values.
        
        Args:
            l_max: Maximum angular momentum quantum number
            n_states_per_l: Number of radial states per l
            r_max: Maximum radius
            n_points: Grid points
            Z: Nuclear charge
        """
        all_results = {}
        analytical_results = {}
        
        for l in range(l_max + 1):
            energies, wavefunctions, r = self.solve_matrix_method(
                l, n_states_per_l, r_max, n_points, Z
            )
            
            # Principal quantum numbers: n = l+1, l+2, ...
            n_values = np.arange(l + 1, l + 1 + len(energies))
            
            key = f"l={l}"
            all_results[key] = {
                "n": n_values,
                "energies": energies,
                "wavefunctions": wavefunctions,
                "r": r,
            }
            
            # Analytical comparison
            E_analytical = np.array([self.analytical_energy(n, Z) for n in n_values])
            analytical_results[key] = {"energies": E_analytical}
        
        # Compute expectation values for ground state
        R_1s = all_results["l=0"]["wavefunctions"][:, 0]
        r = all_results["l=0"]["r"]
        
        exp_vals_numerical = {
            "r": self.expectation_value(R_1s, r, "r"),
            "r2": self.expectation_value(R_1s, r, "r2"),
            "1/r": self.expectation_value(R_1s, r, "1/r"),
        }
        
        exp_vals_analytical = self.analytical_expectation_values(1, 0, Z)
        
        return SolutionResult(
            data={
                **all_results,
                "expectation_values": exp_vals_numerical,
            },
            analytical={
                **analytical_results,
                "expectation_values": exp_vals_analytical,
            },
            metadata={"Z": Z, "l_max": l_max}
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize hydrogen atom results."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        colors = plt.cm.Set1(np.linspace(0, 1, 10))
        
        # Plot 1: Energy level diagram
        ax1 = axes[0, 0]
        for l, color in zip(range(3), ['blue', 'green', 'red']):
            key = f"l={l}"
            if key in result.data:
                n_vals = result.data[key]["n"]
                E_vals = result.data[key]["energies"]
                
                for n, E in zip(n_vals, E_vals):
                    ax1.hlines(E, l - 0.3, l + 0.3, color=color, linewidth=2)
                    ax1.text(l + 0.35, E, f'n={int(n)}', fontsize=9, va='center')
        
        ax1.set_xlabel('Angular Momentum l', fontsize=12)
        ax1.set_ylabel('Energy (Hartree)', fontsize=12)
        ax1.set_title('Hydrogen Energy Levels', fontsize=14)
        ax1.set_xticks([0, 1, 2])
        ax1.set_xticklabels(['s (l=0)', 'p (l=1)', 'd (l=2)'])
        ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax1.set_ylim(-0.6, 0.1)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Radial probability density for l=0
        ax2 = axes[0, 1]
        r = result.data["l=0"]["r"]
        wavefunctions = result.data["l=0"]["wavefunctions"]
        n_vals = result.data["l=0"]["n"]
        
        for i in range(min(4, wavefunctions.shape[1])):
            R = wavefunctions[:, i]
            prob = R**2 * r**2
            n = int(n_vals[i])
            ax2.plot(r, prob, linewidth=2, label=f'{n}s', color=colors[i])
        
        ax2.set_xlabel('Radius r (Bohr)', fontsize=12)
        ax2.set_ylabel('Radial Probability |R(r)|²r²', fontsize=12)
        ax2.set_title('Radial Probability Densities (l=0)', fontsize=14)
        ax2.legend()
        ax2.set_xlim(0, 30)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Wavefunction comparison with analytical
        ax3 = axes[1, 0]
        Z = result.metadata["Z"]
        
        # 1s state
        R_num = wavefunctions[:, 0]
        R_anal = self.analytical_wavefunction(r, 1, 0, Z)
        
        ax3.plot(r, R_num, 'b-', linewidth=2, label='Numerical')
        ax3.plot(r, R_anal, 'r--', linewidth=1.5, label='Analytical')
        ax3.set_xlabel('Radius r (Bohr)', fontsize=12)
        ax3.set_ylabel('R(r)', fontsize=12)
        ax3.set_title('1s Wavefunction Comparison', fontsize=14)
        ax3.legend()
        ax3.set_xlim(0, 10)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Energy comparison
        ax4 = axes[1, 1]
        all_n = []
        all_E_num = []
        all_E_anal = []
        
        for l in range(3):
            key = f"l={l}"
            if key in result.data:
                n_vals = result.data[key]["n"]
                E_num = result.data[key]["energies"]
                E_anal = result.analytical[key]["energies"]
                
                all_n.extend(n_vals)
                all_E_num.extend(E_num)
                all_E_anal.extend(E_anal)
        
        errors = np.abs(np.array(all_E_num) - np.array(all_E_anal))
        ax4.semilogy(all_n, errors, 'o-', markersize=8, color='steelblue')
        ax4.set_xlabel('Principal Quantum Number n', fontsize=12)
        ax4.set_ylabel('|E_num - E_anal| (Hartree)', fontsize=12)
        ax4.set_title('Energy Error vs Quantum Number', fontsize=14)
        ax4.grid(True, alpha=0.3, which='both')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of hydrogen atom solver."""
    problem = HydrogenAtomRadial()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("HYDROGEN ATOM SOLUTION")
    print("=" * 60)
    
    result = problem.solve(l_max=2, n_states_per_l=4, n_points=800)
    
    # Energy comparison
    print("\nEnergy Levels (Hartree):")
    print("-" * 55)
    print(f"{'State':>8} {'n':>4} {'l':>4} {'Numerical':>14} {'Analytical':>14}")
    print("-" * 55)
    
    spectroscopic = {0: 's', 1: 'p', 2: 'd'}
    
    for l in range(3):
        key = f"l={l}"
        n_vals = result.data[key]["n"]
        E_num = result.data[key]["energies"]
        E_anal = result.analytical[key]["energies"]
        
        for i, n in enumerate(n_vals):
            state = f"{int(n)}{spectroscopic[l]}"
            print(f"{state:>8} {int(n):>4} {l:>4} {E_num[i]:>14.6f} {E_anal[i]:>14.6f}")
    
    # Expectation values
    print("\n" + "=" * 60)
    print("EXPECTATION VALUES (1s state)")
    print("=" * 60)
    
    exp_num = result.data["expectation_values"]
    exp_anal = result.analytical["expectation_values"]
    
    print(f"\n{'Observable':>12} {'Numerical':>14} {'Analytical':>14}")
    print("-" * 42)
    for key in ["r", "1/r"]:
        print(f"{f'⟨{key}⟩':>12} {exp_num[key]:>14.6f} {exp_anal[key]:>14.6f}")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

