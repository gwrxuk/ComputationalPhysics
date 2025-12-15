"""
Quantum Tunneling Through Potential Barriers
============================================

Problem: Analyze quantum tunneling through various barrier configurations
using time-dependent and time-independent approaches.

Physical Context:
Quantum tunneling is a fundamental quantum phenomenon where particles
penetrate classically forbidden regions. This has profound implications
in nuclear decay, semiconductor devices, and scanning tunneling microscopy.

The transmission coefficient T for a rectangular barrier of height V₀
and width a is given by:

    T = [1 + V₀²sinh²(κa) / (4E(V₀-E))]⁻¹

where κ = √(2m(V₀-E))/ℏ for E < V₀.

Difficulty: ADVANCED (Research-level)
"""

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.linalg import expm
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
from typing import Callable, Dict, Optional, Tuple

from ..framework import (
    PhysicsProblem,
    ProblemMetadata,
    ProblemCategory,
    DifficultyLevel,
    SolutionResult,
    ProblemRegistry,
)


@ProblemRegistry.register
class QuantumTunneling(PhysicsProblem):
    """
    Quantum tunneling through potential barriers.
    
    Implements:
    1. Analytical transmission coefficients
    2. Transfer matrix method for arbitrary barriers
    3. Time-dependent wave packet propagation
    4. Split-operator FFT method
    """
    
    HBAR = 1.0
    MASS = 1.0
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="Quantum Tunneling: Barrier Penetration and Wave Packet Dynamics",
            category=ProblemCategory.QUANTUM_MECHANICS,
            secondary_tags=[
                "tunneling",
                "transmission coefficient",
                "wave packets",
                "transfer matrix",
                "split-operator method",
                "time evolution"
            ],
            difficulty=DifficultyLevel.ADVANCED,
            prerequisites=[
                "Quantum scattering theory",
                "Wave packet dynamics",
                "Fourier transforms",
                "Complex analysis",
            ],
            references=[
                "Griffiths, D.J. - Introduction to Quantum Mechanics, Ch. 2.5",
                "Cohen-Tannoudji, C. - Quantum Mechanics, Vol. 1, Ch. 1",
                "Numerical Recipes - Ch. 19 (Split-operator methods)",
            ],
            estimated_time=4.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  QUANTUM TUNNELING THROUGH POTENTIAL BARRIERS                                ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
In quantum mechanics, particles can penetrate potential barriers even when
their energy E is less than the barrier height V₀. This "tunneling" phenomenon
has no classical analog and underlies many physical processes:

• Alpha decay: Particles tunnel through the nuclear Coulomb barrier
• Semiconductor devices: Tunnel diodes, flash memory
• Scanning Tunneling Microscopy (STM): Electrons tunnel across vacuum gap

PROBLEM FORMULATION
───────────────────
For a particle incident on a potential barrier, calculate:

1. TRANSMISSION COEFFICIENT T(E):
   Probability of transmission through the barrier as function of energy.
   
   For rectangular barrier V(x) = V₀ for 0 < x < a:
   
   T = [1 + V₀²sinh²(κa) / (4E(V₀-E))]⁻¹    (E < V₀)
   
   where κ = √(2m(V₀-E))/ℏ

2. RESONANT TUNNELING:
   For double barriers, transmission resonances occur when
   quasi-bound states exist between barriers.

3. TIME-DEPENDENT WAVE PACKET:
   Evolve a Gaussian wave packet:
   
   ψ(x,0) = (2πσ²)^(-1/4) exp[-(x-x₀)²/(4σ²) + ik₀x]
   
   through a barrier using the time-dependent Schrödinger equation.

SPECIFIC TASKS
──────────────
1. Implement the TRANSFER MATRIX METHOD for computing T(E) for arbitrary
   piecewise-constant potentials.

2. Use the SPLIT-OPERATOR FFT METHOD to evolve wave packets:
   - ψ(t+dt) = exp(-iV·dt/2ℏ) · FFT⁻¹[exp(-iℏk²dt/2m) · FFT[exp(-iV·dt/2ℏ)ψ]]

3. Visualize wave packet splitting into reflected and transmitted components.

4. Analyze RESONANT TUNNELING in double-barrier structures.

5. Compare tunneling times for different barrier configurations.

DELIVERABLES
────────────
• T(E) curves for single and double barriers
• Animation of wave packet tunneling
• Resonance analysis for double-barrier structures
• Tunneling time calculations
"""
    
    def rectangular_barrier(
        self, x: NDArray, x_start: float, width: float, height: float
    ) -> NDArray:
        """Rectangular potential barrier."""
        V = np.zeros_like(x)
        mask = (x >= x_start) & (x < x_start + width)
        V[mask] = height
        return V
    
    def double_barrier(
        self, x: NDArray, x_start: float, 
        barrier_width: float, well_width: float, height: float
    ) -> NDArray:
        """Double rectangular barrier (resonant tunneling structure)."""
        V = np.zeros_like(x)
        # First barrier
        mask1 = (x >= x_start) & (x < x_start + barrier_width)
        V[mask1] = height
        # Second barrier
        x_second = x_start + barrier_width + well_width
        mask2 = (x >= x_second) & (x < x_second + barrier_width)
        V[mask2] = height
        return V
    
    def analytical_transmission_rectangular(
        self, E: NDArray, V0: float, a: float
    ) -> NDArray:
        """
        Analytical transmission coefficient for rectangular barrier.
        
        T = 1 / [1 + V₀²sinh²(κa)/(4E(V₀-E))]  for E < V₀
        T = 1 / [1 + V₀²sin²(ka)/(4E(E-V₀))]   for E > V₀
        """
        T = np.zeros_like(E)
        
        # E < V₀: tunneling regime
        mask_tunnel = E < V0
        E_t = E[mask_tunnel]
        kappa = np.sqrt(2 * self.MASS * (V0 - E_t)) / self.HBAR
        T[mask_tunnel] = 1 / (1 + V0**2 * np.sinh(kappa * a)**2 / (4 * E_t * (V0 - E_t)))
        
        # E > V₀: propagating regime
        mask_prop = E > V0
        E_p = E[mask_prop]
        k = np.sqrt(2 * self.MASS * (E_p - V0)) / self.HBAR
        # Avoid division by zero at E = V₀
        denom = 4 * E_p * (E_p - V0)
        denom = np.where(denom < 1e-10, 1e-10, denom)
        T[mask_prop] = 1 / (1 + V0**2 * np.sin(k * a)**2 / denom)
        
        return T
    
    def transfer_matrix_method(
        self, E: float, x: NDArray, V: NDArray
    ) -> complex:
        """
        Transfer matrix method for arbitrary piecewise potential.
        
        Propagates the solution through each potential step using
        matching conditions for ψ and dψ/dx.
        
        Returns transmission coefficient T = |t|².
        """
        n = len(x)
        dx = x[1] - x[0]
        
        # Initialize transfer matrix as identity
        M = np.eye(2, dtype=complex)
        
        for i in range(n - 1):
            V_local = V[i]
            
            if E > V_local:
                # Propagating region
                k = np.sqrt(2 * self.MASS * (E - V_local)) / self.HBAR
                # Propagation matrix
                P = np.array([
                    [np.exp(1j * k * dx), 0],
                    [0, np.exp(-1j * k * dx)]
                ], dtype=complex)
            else:
                # Evanescent region
                kappa = np.sqrt(2 * self.MASS * (V_local - E)) / self.HBAR
                P = np.array([
                    [np.exp(kappa * dx), 0],
                    [0, np.exp(-kappa * dx)]
                ], dtype=complex)
            
            M = P @ M
        
        # Extract transmission amplitude
        # For plane wave, T = 1/|M[0,0]|² (simplified)
        T = 1 / (1 + np.abs(M[0, 1])**2)
        return min(T, 1.0)  # Ensure T ≤ 1
    
    def transmission_spectrum(
        self, 
        E_range: NDArray,
        potential_func: Callable[[NDArray], NDArray],
        x: NDArray
    ) -> NDArray:
        """Compute transmission coefficient over energy range."""
        V = potential_func(x)
        T = np.zeros_like(E_range)
        
        for i, E in enumerate(E_range):
            if E > 0:
                T[i] = self.transfer_matrix_method(E, x, V)
        
        return T
    
    def initial_wave_packet(
        self, x: NDArray, x0: float, sigma: float, k0: float
    ) -> NDArray:
        """Gaussian wave packet: ψ(x,0) = N·exp[-(x-x₀)²/(4σ²)]·exp(ik₀x)"""
        norm = (2 * np.pi * sigma**2) ** (-0.25)
        envelope = np.exp(-(x - x0)**2 / (4 * sigma**2))
        phase = np.exp(1j * k0 * x)
        return norm * envelope * phase
    
    def split_operator_propagate(
        self,
        psi0: NDArray,
        x: NDArray,
        V: NDArray,
        dt: float,
        n_steps: int,
        store_interval: int = 10
    ) -> Tuple[NDArray, NDArray]:
        """
        Split-operator FFT method for time evolution.
        
        ψ(t+dt) ≈ exp(-iV·dt/2ℏ)·F⁻¹[exp(-iℏk²dt/2m)·F[exp(-iV·dt/2ℏ)ψ(t)]]
        
        This is a second-order symplectic integrator preserving unitarity.
        """
        n = len(x)
        dx = x[1] - x[0]
        
        # Momentum space grid
        k = 2 * np.pi * np.fft.fftfreq(n, dx)
        
        # Evolution operators
        V_half = np.exp(-1j * V * dt / (2 * self.HBAR))
        T_full = np.exp(-1j * self.HBAR * k**2 * dt / (2 * self.MASS))
        
        # Storage for animation
        n_stored = n_steps // store_interval + 1
        psi_history = np.zeros((n_stored, n), dtype=complex)
        times = np.zeros(n_stored)
        
        psi = psi0.copy()
        store_idx = 0
        
        for step in range(n_steps):
            if step % store_interval == 0:
                psi_history[store_idx] = psi
                times[store_idx] = step * dt
                store_idx += 1
            
            # Split-operator step
            psi = V_half * psi  # Half potential step
            psi = np.fft.ifft(T_full * np.fft.fft(psi))  # Full kinetic step
            psi = V_half * psi  # Half potential step
        
        # Store final state
        if store_idx < n_stored:
            psi_history[store_idx] = psi
            times[store_idx] = n_steps * dt
        
        return psi_history[:store_idx + 1], times[:store_idx + 1]
    
    def compute_transmission_probability(
        self, psi: NDArray, x: NDArray, barrier_end: float
    ) -> float:
        """Compute probability of finding particle past the barrier."""
        dx = x[1] - x[0]
        mask = x > barrier_end
        return np.sum(np.abs(psi[mask])**2) * dx
    
    def solve(
        self,
        barrier_type: str = "single",
        analysis_type: str = "spectrum",
        V0: float = 5.0,
        barrier_width: float = 2.0,
        well_width: float = 2.0,
        x_min: float = -30.0,
        x_max: float = 30.0,
        n_points: int = 2048,
        # Wave packet parameters
        x0: float = -15.0,
        sigma: float = 2.0,
        k0: float = 2.0,
        t_max: float = 15.0,
        dt: float = 0.01,
        **kwargs
    ) -> SolutionResult:
        """
        Solve quantum tunneling problem.
        
        Args:
            barrier_type: "single" or "double"
            analysis_type: "spectrum" (T vs E) or "dynamics" (wave packet)
            V0: Barrier height
            barrier_width: Width of barrier(s)
            well_width: Width of well between barriers (for double)
            x0, sigma, k0: Wave packet initial position, width, momentum
            t_max, dt: Time evolution parameters
        """
        x = np.linspace(x_min, x_max, n_points)
        barrier_start = -barrier_width / 2
        
        # Set up potential
        if barrier_type == "single":
            V = self.rectangular_barrier(x, barrier_start, barrier_width, V0)
            barrier_end = barrier_start + barrier_width
        else:
            V = self.double_barrier(x, barrier_start, barrier_width, well_width, V0)
            barrier_end = barrier_start + 2 * barrier_width + well_width
        
        result_data = {"x": x, "V": V, "barrier_type": barrier_type}
        analytical = None
        
        if analysis_type == "spectrum":
            # Compute transmission spectrum
            E_range = np.linspace(0.01, 2 * V0, 500)
            T_numerical = self.transmission_spectrum(
                E_range, lambda x: V, x
            )
            
            result_data["E"] = E_range
            result_data["T"] = T_numerical
            
            # Analytical comparison for single barrier
            if barrier_type == "single":
                T_analytical = self.analytical_transmission_rectangular(
                    E_range, V0, barrier_width
                )
                analytical = {"T": T_analytical, "E": E_range}
                
        elif analysis_type == "dynamics":
            # Time-dependent wave packet evolution
            psi0 = self.initial_wave_packet(x, x0, sigma, k0)
            n_steps = int(t_max / dt)
            
            psi_history, times = self.split_operator_propagate(
                psi0, x, V, dt, n_steps, store_interval=max(1, n_steps // 100)
            )
            
            # Compute transmission probability vs time
            T_prob = np.array([
                self.compute_transmission_probability(psi, x, barrier_end)
                for psi in psi_history
            ])
            
            result_data["psi_history"] = psi_history
            result_data["times"] = times
            result_data["T_probability"] = T_prob
            result_data["psi0"] = psi0
        
        return SolutionResult(
            data=result_data,
            analytical=analytical,
            metadata={
                "barrier_type": barrier_type,
                "analysis_type": analysis_type,
                "V0": V0,
                "barrier_width": barrier_width,
            }
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Generate visualization based on analysis type."""
        analysis_type = result.metadata.get("analysis_type", "spectrum")
        
        if analysis_type == "spectrum":
            return self._visualize_spectrum(result, save_path)
        else:
            return self._visualize_dynamics(result, save_path)
    
    def _visualize_spectrum(
        self, result: SolutionResult, save_path: Optional[str]
    ) -> Figure:
        """Visualize transmission spectrum."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        x = result.data["x"]
        V = result.data["V"]
        E = result.data["E"]
        T = result.data["T"]
        V0 = result.metadata["V0"]
        
        # Plot 1: Potential barrier
        ax1 = axes[0]
        ax1.fill_between(x, 0, V, alpha=0.3, color='steelblue')
        ax1.plot(x, V, 'b-', linewidth=2)
        ax1.axhline(V0, color='red', linestyle='--', alpha=0.5, label=f'V₀ = {V0}')
        ax1.set_xlabel('Position x', fontsize=12)
        ax1.set_ylabel('Potential V(x)', fontsize=12)
        ax1.set_title('Potential Barrier', fontsize=14)
        ax1.set_xlim(-5, 10)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Transmission coefficient
        ax2 = axes[1]
        ax2.semilogy(E, T, 'b-', linewidth=2, label='Numerical')
        
        if result.analytical is not None:
            T_an = result.analytical["T"]
            ax2.semilogy(E, T_an, 'r--', linewidth=1.5, label='Analytical')
        
        ax2.axvline(V0, color='gray', linestyle=':', alpha=0.7, label=f'E = V₀')
        ax2.set_xlabel('Energy E', fontsize=12)
        ax2.set_ylabel('Transmission T(E)', fontsize=12)
        ax2.set_title('Transmission Coefficient', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3, which='both')
        ax2.set_ylim(1e-6, 2)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def _visualize_dynamics(
        self, result: SolutionResult, save_path: Optional[str]
    ) -> Figure:
        """Visualize wave packet dynamics."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        x = result.data["x"]
        V = result.data["V"]
        psi_history = result.data["psi_history"]
        times = result.data["times"]
        T_prob = result.data["T_probability"]
        V0 = result.metadata["V0"]
        
        # Find interesting time indices
        t_indices = [0, len(times)//4, len(times)//2, -1]
        colors = ['blue', 'green', 'orange', 'red']
        
        # Plot 1: Wave packet evolution snapshots
        ax1 = axes[0, 0]
        V_scaled = V / V0 * 0.5  # Scale for visualization
        ax1.fill_between(x, 0, V_scaled, alpha=0.2, color='gray')
        
        for idx, t_idx in enumerate(t_indices):
            psi = psi_history[t_idx]
            prob = np.abs(psi)**2
            ax1.plot(x, prob, color=colors[idx], linewidth=1.5, 
                    label=f't = {times[t_idx]:.2f}')
        
        ax1.set_xlabel('Position x', fontsize=12)
        ax1.set_ylabel('|ψ(x,t)|²', fontsize=12)
        ax1.set_title('Wave Packet Evolution', fontsize=14)
        ax1.legend(loc='upper right')
        ax1.set_xlim(x[0], x[-1])
        ax1.set_ylim(0, None)
        
        # Plot 2: Transmission probability vs time
        ax2 = axes[0, 1]
        ax2.plot(times, T_prob, 'b-', linewidth=2)
        ax2.axhline(T_prob[-1], color='red', linestyle='--', 
                   label=f'Final T = {T_prob[-1]:.3f}')
        ax2.set_xlabel('Time t', fontsize=12)
        ax2.set_ylabel('Transmission Probability', fontsize=12)
        ax2.set_title('Time-Dependent Transmission', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Space-time density plot
        ax3 = axes[1, 0]
        prob_density = np.abs(psi_history)**2
        extent = [x[0], x[-1], times[0], times[-1]]
        im = ax3.imshow(prob_density, aspect='auto', origin='lower',
                       extent=extent, cmap='hot')
        ax3.set_xlabel('Position x', fontsize=12)
        ax3.set_ylabel('Time t', fontsize=12)
        ax3.set_title('Space-Time Probability Density', fontsize=14)
        plt.colorbar(im, ax=ax3, label='|ψ(x,t)|²')
        
        # Plot 4: Phase evolution
        ax4 = axes[1, 1]
        final_psi = psi_history[-1]
        phase = np.angle(final_psi)
        ax4.plot(x, np.abs(final_psi)**2, 'b-', linewidth=1.5, label='|ψ|²')
        
        # Plot phase where probability is significant
        mask = np.abs(final_psi)**2 > 0.001 * np.max(np.abs(final_psi)**2)
        x_masked = x.copy()
        phase_masked = phase.copy()
        phase_masked[~mask] = np.nan
        
        ax4_twin = ax4.twinx()
        ax4_twin.plot(x_masked, phase_masked, 'r-', alpha=0.5, linewidth=1, label='Phase')
        ax4_twin.set_ylabel('Phase (rad)', color='red', fontsize=12)
        
        ax4.set_xlabel('Position x', fontsize=12)
        ax4.set_ylabel('|ψ(x)|²', color='blue', fontsize=12)
        ax4.set_title('Final State', fontsize=14)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of quantum tunneling analysis."""
    problem = QuantumTunneling()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("TRANSMISSION SPECTRUM ANALYSIS")
    print("=" * 60)
    
    # Single barrier spectrum
    result_spectrum = problem.solve(
        barrier_type="single",
        analysis_type="spectrum",
        V0=5.0,
        barrier_width=2.0
    )
    
    print("\nTransmission at key energies (single barrier):")
    E = result_spectrum.data["E"]
    T = result_spectrum.data["T"]
    for E_val in [1.0, 2.5, 5.0, 7.5, 10.0]:
        idx = np.argmin(np.abs(E - E_val))
        print(f"  E = {E_val:.1f}: T = {T[idx]:.4e}")
    
    # Wave packet dynamics
    print("\n" + "=" * 60)
    print("WAVE PACKET DYNAMICS")
    print("=" * 60)
    
    result_dynamics = problem.solve(
        barrier_type="single",
        analysis_type="dynamics",
        V0=5.0,
        barrier_width=2.0,
        k0=2.5,  # Incident momentum
        t_max=20.0
    )
    
    T_final = result_dynamics.data["T_probability"][-1]
    print(f"\nFinal transmission probability: {T_final:.4f}")
    
    # Visualize
    fig1 = problem.visualize(result_spectrum)
    fig2 = problem.visualize(result_dynamics)
    plt.show()
    
    return result_spectrum, result_dynamics


if __name__ == "__main__":
    main()

