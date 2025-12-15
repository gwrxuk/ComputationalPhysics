"""
Quantum Double Well Potential and Tunneling Splitting
=====================================================

Problem: Analyze the symmetric double well potential demonstrating
quantum tunneling between classical minima.

Physical Context:
The double well potential V(x) = λ(x² - a²)² has two degenerate classical
minima. Quantum mechanically, tunneling between wells splits the degeneracy,
creating symmetric and antisymmetric states separated by the tunneling
splitting Δ = E₁ - E₀.

This system models:
- Ammonia molecule inversion
- Proton transfer in hydrogen bonds
- Two-level quantum systems (qubits)

Difficulty: ADVANCED
"""

import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from scipy.optimize import minimize_scalar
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
class DoubleWellPotential(PhysicsProblem):
    """
    Double well potential: quantum tunneling and energy splitting.
    
    Analyzes:
    1. Energy level splitting due to tunneling
    2. WKB approximation for tunneling rate
    3. Instanton calculation of splitting
    4. Time evolution of localized states
    """
    
    HBAR = 1.0
    MASS = 1.0
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="Double Well Potential: Tunneling Splitting and Instantons",
            category=ProblemCategory.QUANTUM_MECHANICS,
            secondary_tags=[
                "double well",
                "tunneling splitting",
                "WKB approximation",
                "instantons",
                "two-level systems",
                "degenerate perturbation"
            ],
            difficulty=DifficultyLevel.ADVANCED,
            prerequisites=[
                "WKB approximation",
                "Perturbation theory",
                "Path integrals (optional)",
            ],
            references=[
                "Landau & Lifshitz - Quantum Mechanics, §50",
                "Coleman, S. - Aspects of Symmetry, Ch. 7",
                "Kleinert, H. - Path Integrals in Quantum Mechanics",
            ],
            estimated_time=4.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  DOUBLE WELL POTENTIAL: TUNNELING AND ENERGY SPLITTING                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
Consider the symmetric double well potential:

    V(x) = λ(x² - a²)²

Classical mechanics predicts two degenerate ground states localized at x = ±a.
Quantum mechanically, particles can tunnel through the barrier, lifting the
degeneracy and creating symmetric (gerade) and antisymmetric (ungerade) states.

KEY PHYSICS
───────────
• Without tunneling: Two degenerate states localized in each well
• With tunneling: States hybridize into |+⟩ = (|L⟩ + |R⟩)/√2 (symmetric)
                                      |−⟩ = (|L⟩ - |R⟩)/√2 (antisymmetric)
• Energy splitting: Δ = E₁ - E₀ ∝ exp(-S₀/ℏ)

where S₀ is the instanton action under the barrier.

WKB TUNNELING FORMULA
─────────────────────
For a particle with energy E in the ground state:

             ω₀        ⎛     xᵣ                      ⎞
    Δ ≈ ──── ℏ exp ⎜-∫   √(2m(V(x)-E)) dx / ℏ ⎟
             π         ⎝    xₗ                      ⎠

where ω₀ is the classical oscillation frequency at the minimum.

SPECIFIC TASKS
──────────────
1. Solve numerically for the first several energy levels.

2. Compute tunneling splitting Δ = E₁ - E₀ as function of:
   - Barrier height (varying λ)
   - Well separation (varying a)
   
3. Compare numerical Δ with WKB prediction.

4. Analyze time evolution of initially localized states:
   |ψ(0)⟩ = |L⟩ = (|+⟩ + |−⟩)/√2
   
   |ψ(t)⟩ oscillates between wells with frequency Δ/ℏ.

5. Investigate the transition from quantum (tunneling dominant)
   to classical (thermal activation) regimes.

DELIVERABLES
────────────
• Energy spectrum showing paired tunneling doublets
• Δ vs barrier parameters with WKB comparison
• Probability oscillation |⟨L|ψ(t)⟩|² showing coherent tunneling
• Localized vs delocalized wavefunction plots
"""
    
    def potential(
        self, x: NDArray, a: float = 1.0, lmbda: float = 1.0
    ) -> NDArray:
        """Double well potential: V(x) = λ(x² - a²)²"""
        return lmbda * (x**2 - a**2)**2
    
    def barrier_height(self, a: float, lmbda: float) -> float:
        """Height of barrier at x=0: V(0) = λa⁴"""
        return lmbda * a**4
    
    def well_frequency(self, a: float, lmbda: float) -> float:
        """
        Classical oscillation frequency at minimum.
        V''(±a) = 8λa², so ω = √(8λa²/m)
        """
        return np.sqrt(8 * lmbda * a**2 / self.MASS)
    
    def wkb_splitting(
        self, a: float, lmbda: float, E: float, n_points: int = 1000
    ) -> float:
        """
        WKB approximation for tunneling splitting.
        
        Δ = (ℏω/π) exp(-∫√(2m(V-E))dx/ℏ)
        """
        omega = self.well_frequency(a, lmbda)
        
        # Find classical turning points
        # V(x) = E → λ(x² - a²)² = E
        # x² - a² = ±√(E/λ)
        # For ground state, E ≈ ℏω/2 (harmonic approx)
        
        sqrt_term = np.sqrt(E / lmbda)
        x_inner = np.sqrt(a**2 - sqrt_term)  # Inner turning point
        
        if np.isnan(x_inner):
            return 0.0
        
        # Integrate under barrier from -x_inner to x_inner
        x = np.linspace(-x_inner, x_inner, n_points)
        V = self.potential(x, a, lmbda)
        
        # Classical momentum (imaginary under barrier)
        p_classical = np.sqrt(np.maximum(2 * self.MASS * (V - E), 0))
        
        # WKB integral
        integral = np.trapz(p_classical, x)
        
        # Tunneling splitting
        delta = (self.HBAR * omega / np.pi) * np.exp(-integral / self.HBAR)
        
        return delta
    
    def solve_eigenstates(
        self,
        a: float = 1.0,
        lmbda: float = 1.0,
        x_max: float = 5.0,
        n_points: int = 500,
        n_states: int = 10
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """Solve for energy eigenstates using matrix diagonalization."""
        x = np.linspace(-x_max, x_max, n_points + 2)[1:-1]
        dx = x[1] - x[0]
        
        V = self.potential(x, a, lmbda)
        
        # Kinetic energy coefficient
        T_coeff = self.HBAR**2 / (2 * self.MASS * dx**2)
        
        # Build Hamiltonian
        main_diag = 2 * T_coeff + V
        off_diag = -T_coeff * np.ones(len(x) - 1)
        
        H = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
        
        # Solve
        energies, wavefunctions = linalg.eigh(H)
        
        # Select bound states
        V_max = self.barrier_height(a, lmbda)
        bound_mask = energies < V_max * 2  # Keep states below twice barrier
        energies = energies[bound_mask][:n_states]
        wavefunctions = wavefunctions[:, bound_mask][:, :n_states]
        
        # Normalize
        for i in range(wavefunctions.shape[1]):
            norm = np.sqrt(np.trapz(wavefunctions[:, i]**2, x))
            wavefunctions[:, i] /= norm
        
        return energies, wavefunctions, x
    
    def create_localized_state(
        self, wavefunctions: NDArray, x: NDArray, side: str = "left"
    ) -> NDArray:
        """
        Create state localized in left or right well.
        
        |L⟩ ≈ (ψ₀ + ψ₁)/√2  for left well
        |R⟩ ≈ (ψ₀ - ψ₁)/√2  for right well
        """
        psi_0 = wavefunctions[:, 0]
        psi_1 = wavefunctions[:, 1]
        
        if side == "left":
            psi = (psi_0 + psi_1) / np.sqrt(2)
        else:
            psi = (psi_0 - psi_1) / np.sqrt(2)
        
        # Ensure proper sign convention
        if side == "left" and np.sum(psi[x < 0] * np.abs(x[x < 0])) < 0:
            psi = -psi
        if side == "right" and np.sum(psi[x > 0] * np.abs(x[x > 0])) < 0:
            psi = -psi
        
        return psi
    
    def time_evolve(
        self,
        psi_0: NDArray,
        energies: NDArray,
        wavefunctions: NDArray,
        x: NDArray,
        t_max: float,
        n_times: int = 200
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Time evolve a state in the energy eigenbasis.
        
        ψ(t) = Σₙ cₙ exp(-iEₙt/ℏ) ψₙ
        """
        times = np.linspace(0, t_max, n_times)
        
        # Expand initial state in energy basis
        n_states = wavefunctions.shape[1]
        coefficients = np.zeros(n_states, dtype=complex)
        
        for n in range(n_states):
            coefficients[n] = np.trapz(wavefunctions[:, n] * psi_0, x)
        
        # Time evolution
        psi_t = np.zeros((n_times, len(x)), dtype=complex)
        
        for i, t in enumerate(times):
            psi = np.zeros(len(x), dtype=complex)
            for n in range(n_states):
                phase = np.exp(-1j * energies[n] * t / self.HBAR)
                psi += coefficients[n] * phase * wavefunctions[:, n]
            psi_t[i] = psi
        
        # Compute left well probability
        left_mask = x < 0
        P_left = np.array([np.trapz(np.abs(psi[left_mask])**2, x[left_mask]) 
                          for psi in psi_t])
        
        return psi_t, times, P_left
    
    def solve(
        self,
        a: float = 1.0,
        lmbda: float = 1.0,
        x_max: float = 5.0,
        n_points: int = 500,
        n_states: int = 10,
        compute_dynamics: bool = True,
        t_max: float = None,
        **kwargs
    ) -> SolutionResult:
        """
        Solve double well problem.
        
        Args:
            a: Well separation parameter
            lmbda: Potential strength
            x_max: Spatial domain extent
            n_points: Grid points
            n_states: Number of states to compute
            compute_dynamics: Whether to compute time evolution
            t_max: Maximum time for dynamics (auto if None)
        """
        # Solve eigenstates
        energies, wavefunctions, x = self.solve_eigenstates(
            a, lmbda, x_max, n_points, n_states
        )
        
        # Compute splitting
        if len(energies) >= 2:
            delta_numerical = energies[1] - energies[0]
        else:
            delta_numerical = 0.0
        
        # WKB prediction
        E_ground = energies[0] if len(energies) > 0 else 0.0
        delta_wkb = self.wkb_splitting(a, lmbda, E_ground)
        
        # Barrier height and frequency
        V0 = self.barrier_height(a, lmbda)
        omega = self.well_frequency(a, lmbda)
        
        result_data = {
            "energies": energies,
            "wavefunctions": wavefunctions,
            "x": x,
            "V": self.potential(x, a, lmbda),
            "delta_numerical": delta_numerical,
            "delta_wkb": delta_wkb,
            "barrier_height": V0,
            "well_frequency": omega,
        }
        
        # Compute dynamics if requested
        if compute_dynamics and len(energies) >= 2:
            # Tunneling period
            T_tunnel = 2 * np.pi * self.HBAR / delta_numerical if delta_numerical > 0 else 100.0
            if t_max is None:
                t_max = 2 * T_tunnel
            
            # Create localized state
            psi_left = self.create_localized_state(wavefunctions, x, "left")
            
            # Time evolve
            psi_t, times, P_left = self.time_evolve(
                psi_left, energies, wavefunctions, x, t_max
            )
            
            result_data.update({
                "psi_left": psi_left,
                "psi_t": psi_t,
                "times": times,
                "P_left": P_left,
                "T_tunnel": T_tunnel,
            })
        
        return SolutionResult(
            data=result_data,
            metadata={
                "a": a,
                "lmbda": lmbda,
                "compute_dynamics": compute_dynamics,
            }
        )
    
    def parameter_scan(
        self,
        param_name: str,
        param_range: NDArray,
        base_a: float = 1.0,
        base_lmbda: float = 1.0,
        **kwargs
    ) -> Dict[str, NDArray]:
        """Scan tunneling splitting vs parameter."""
        splittings = []
        wkb_splittings = []
        
        for param_val in param_range:
            if param_name == "a":
                a, lmbda = param_val, base_lmbda
            else:
                a, lmbda = base_a, param_val
            
            result = self.solve(a=a, lmbda=lmbda, compute_dynamics=False)
            splittings.append(result.data["delta_numerical"])
            wkb_splittings.append(result.data["delta_wkb"])
        
        return {
            "parameter": param_range,
            "delta_numerical": np.array(splittings),
            "delta_wkb": np.array(wkb_splittings),
        }
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize double well results."""
        compute_dynamics = result.metadata.get("compute_dynamics", False)
        
        if compute_dynamics:
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        else:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes = axes.reshape(1, 2)
        
        x = result.data["x"]
        V = result.data["V"]
        energies = result.data["energies"]
        wavefunctions = result.data["wavefunctions"]
        
        colors = plt.cm.coolwarm(np.linspace(0, 1, 6))
        
        # Plot 1: Potential and wavefunctions
        ax1 = axes[0, 0]
        ax1.fill_between(x, 0, V, alpha=0.2, color='gray')
        ax1.plot(x, V, 'k-', linewidth=2, label='V(x)')
        
        # Plot first few wavefunctions
        for i in range(min(6, len(energies))):
            E = energies[i]
            psi = wavefunctions[:, i]
            scale = 0.3 * (energies[1] - energies[0]) if len(energies) > 1 else 1
            ax1.fill_between(x, E, E + scale * psi**2, alpha=0.5, color=colors[i])
            ax1.axhline(E, color=colors[i], linestyle='--', alpha=0.5)
        
        delta = result.data["delta_numerical"]
        ax1.set_xlabel('Position x', fontsize=12)
        ax1.set_ylabel('Energy', fontsize=12)
        ax1.set_title(f'Double Well Potential (Δ = {delta:.4f})', fontsize=14)
        ax1.set_xlim(-4, 4)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Energy level diagram
        ax2 = axes[0, 1]
        for i, E in enumerate(energies[:8]):
            ax2.hlines(E, 0, 1, colors=colors[i % len(colors)], linewidth=3)
            ax2.text(1.1, E, f'n={i}', fontsize=10, va='center')
        
        # Highlight splitting
        if len(energies) >= 2:
            ax2.annotate('', xy=(0.5, energies[1]), xytext=(0.5, energies[0]),
                        arrowprops=dict(arrowstyle='<->', color='red'))
            ax2.text(0.55, (energies[0] + energies[1])/2, f'Δ = {delta:.4f}',
                    fontsize=11, color='red')
        
        ax2.set_xlim(-0.5, 2)
        ax2.set_ylabel('Energy', fontsize=12)
        ax2.set_title('Energy Spectrum', fontsize=14)
        ax2.set_xticks([])
        
        if compute_dynamics and "times" in result.data:
            # Plot 3: Localized wavefunctions
            ax3 = axes[1, 0]
            psi_left = result.data["psi_left"]
            ax3.fill_between(x, 0, V / np.max(V) * 0.3, alpha=0.2, color='gray')
            ax3.plot(x, np.abs(psi_left)**2, 'b-', linewidth=2, label='|ψ_L|²')
            ax3.plot(x, wavefunctions[:, 0]**2, 'g--', linewidth=1.5, label='|ψ₀|² (ground)')
            ax3.plot(x, wavefunctions[:, 1]**2, 'r--', linewidth=1.5, label='|ψ₁|² (first excited)')
            ax3.set_xlabel('Position x', fontsize=12)
            ax3.set_ylabel('Probability Density', fontsize=12)
            ax3.set_title('Localized vs Delocalized States', fontsize=14)
            ax3.legend()
            ax3.set_xlim(-4, 4)
            
            # Plot 4: Time evolution
            ax4 = axes[1, 1]
            times = result.data["times"]
            P_left = result.data["P_left"]
            T_tunnel = result.data["T_tunnel"]
            
            ax4.plot(times, P_left, 'b-', linewidth=2)
            ax4.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
            ax4.axvline(T_tunnel/2, color='red', linestyle=':', 
                       label=f'T/2 = {T_tunnel/2:.2f}')
            ax4.set_xlabel('Time', fontsize=12)
            ax4.set_ylabel('P(left well)', fontsize=12)
            ax4.set_title('Probability Oscillation Between Wells', fontsize=14)
            ax4.legend()
            ax4.set_ylim(0, 1)
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of double well potential analysis."""
    problem = DoubleWellPotential()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("DOUBLE WELL SOLUTION")
    print("=" * 60)
    
    # Solve for specific parameters
    result = problem.solve(a=1.0, lmbda=2.0, compute_dynamics=True)
    
    print(f"\nBarrier height: {result.data['barrier_height']:.4f}")
    print(f"Well frequency ω: {result.data['well_frequency']:.4f}")
    print(f"\nEnergy Levels:")
    print("-" * 30)
    
    for i, E in enumerate(result.data["energies"][:6]):
        print(f"  E_{i} = {E:.6f}")
    
    print(f"\nTunneling splitting:")
    print(f"  Numerical: Δ = {result.data['delta_numerical']:.6f}")
    print(f"  WKB:       Δ = {result.data['delta_wkb']:.6f}")
    
    if "T_tunnel" in result.data:
        print(f"\nTunneling period: T = {result.data['T_tunnel']:.4f}")
    
    # Parameter scan
    print("\n" + "=" * 60)
    print("PARAMETER SCAN: Splitting vs Well Separation")
    print("=" * 60)
    
    a_range = np.linspace(0.5, 2.0, 10)
    scan_result = problem.parameter_scan("a", a_range, base_lmbda=2.0)
    
    print(f"\n{'a':>6} {'Δ (numerical)':>14} {'Δ (WKB)':>14}")
    print("-" * 36)
    for i, a in enumerate(a_range):
        print(f"{a:>6.2f} {scan_result['delta_numerical'][i]:>14.6f} "
              f"{scan_result['delta_wkb'][i]:>14.6f}")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

