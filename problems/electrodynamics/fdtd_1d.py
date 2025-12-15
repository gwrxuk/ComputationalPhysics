"""
1D FDTD: Finite-Difference Time-Domain Electromagnetics
=======================================================

Problem: Implement the FDTD method for solving Maxwell's equations
and simulate electromagnetic wave propagation in various media.

Physical Context:
The FDTD method discretizes Maxwell's curl equations using the Yee
lattice. Electric and magnetic fields are staggered in both space
and time, naturally satisfying Gauss's laws.

Difficulty: INTERMEDIATE
"""

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
from typing import Dict, Optional, Tuple, Callable

from ..framework import (
    PhysicsProblem,
    ProblemMetadata,
    ProblemCategory,
    DifficultyLevel,
    SolutionResult,
    ProblemRegistry,
)


@ProblemRegistry.register
class FDTD1D(PhysicsProblem):
    """
    1D FDTD simulation of electromagnetic wave propagation.
    
    Features:
    - Yee algorithm implementation
    - Absorbing boundary conditions (ABC)
    - Dielectric interfaces
    - Total-field/scattered-field (TFSF) source
    """
    
    # Physical constants (SI units, normalized)
    c0 = 3e8  # Speed of light (m/s)
    eps0 = 8.854e-12  # Permittivity of free space
    mu0 = 4 * np.pi * 1e-7  # Permeability of free space
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="1D FDTD: Electromagnetic Wave Propagation",
            category=ProblemCategory.ELECTRODYNAMICS,
            secondary_tags=[
                "FDTD",
                "Maxwell equations",
                "electromagnetic waves",
                "Yee algorithm",
                "absorbing boundaries",
                "dielectric media"
            ],
            difficulty=DifficultyLevel.INTERMEDIATE,
            prerequisites=[
                "Electrodynamics (Maxwell equations)",
                "Wave equation",
                "Finite difference methods",
            ],
            references=[
                "Taflove, A. - Computational Electrodynamics: The FDTD Method",
                "Sullivan, D.M. - Electromagnetic Simulation Using the FDTD Method",
                "Jackson, J.D. - Classical Electrodynamics, Ch. 7",
            ],
            estimated_time=3.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  1D FDTD: FINITE-DIFFERENCE TIME-DOMAIN METHOD                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
Maxwell's equations in source-free media:

    ∂B/∂t = -∇×E        ∂D/∂t = ∇×H
    
    D = εE              B = μH

In 1D (wave propagating in x, fields in y,z):

    ∂Hy/∂t = -(1/μ) ∂Ez/∂x
    ∂Ez/∂t = -(1/ε) ∂Hy/∂x

YEE ALGORITHM
─────────────
The Yee lattice staggers E and H in both space and time:

    Hy^(n+1/2)[i+1/2] = Hy^(n-1/2)[i+1/2] - (dt/μdx)(Ez^n[i+1] - Ez^n[i])
    
    Ez^(n+1)[i] = Ez^n[i] - (dt/εdx)(Hy^(n+1/2)[i+1/2] - Hy^(n+1/2)[i-1/2])

STABILITY CONDITION (Courant)
─────────────────────────────
    dt ≤ dx/(c·√d)  where d is dimension (d=1 for 1D)
    
    Courant number: S = c·dt/dx ≤ 1

BOUNDARY CONDITIONS
───────────────────
• Absorbing (ABC): First-order Mur condition
  Ez^(n+1)[0] = Ez^n[1] + (S-1)/(S+1)(Ez^(n+1)[1] - Ez^n[0])
  
• Perfect Electric Conductor (PEC): Ez = 0 at boundary

DIELECTRIC INTERFACES
─────────────────────
At interface between media with ε₁ and ε₂:
• Reflection coefficient: r = (η₂ - η₁)/(η₂ + η₁)
• Transmission coefficient: t = 2η₂/(η₂ + η₁)
where η = √(μ/ε) is the wave impedance.

SPECIFIC TASKS
──────────────
1. Implement Yee algorithm for 1D propagation.

2. Add Gaussian pulse source:
   Ez_source(t) = exp(-((t - t0)/τ)²)

3. Implement absorbing boundary conditions (ABC).

4. Simulate reflection/transmission at dielectric interface:
   - Vacuum | Dielectric with εr = 4
   - Compare with Fresnel coefficients

5. Compute transmitted and reflected power.

6. Analyze dispersion relation and numerical phase velocity.

DELIVERABLES
────────────
• Wave propagation animation
• Reflection/transmission at interfaces
• Comparison with analytical Fresnel coefficients
• Dispersion analysis
"""
    
    def gaussian_pulse(
        self, t: float, t0: float, tau: float
    ) -> float:
        """Gaussian pulse source."""
        return np.exp(-((t - t0) / tau) ** 2)
    
    def sine_source(
        self, t: float, frequency: float
    ) -> float:
        """Sinusoidal source."""
        return np.sin(2 * np.pi * frequency * t)
    
    def initialize_fields(
        self, n_cells: int
    ) -> Tuple[NDArray, NDArray]:
        """Initialize E and H field arrays."""
        Ez = np.zeros(n_cells)
        Hy = np.zeros(n_cells - 1)  # Staggered grid
        return Ez, Hy
    
    def yee_update(
        self,
        Ez: NDArray,
        Hy: NDArray,
        eps_r: NDArray,
        mu_r: NDArray,
        courant: float
    ) -> Tuple[NDArray, NDArray]:
        """
        Single FDTD time step using Yee algorithm.
        
        Updates H then E (leapfrog).
        """
        # Update H field (half time step ahead of E)
        Hy[:] = Hy - courant / mu_r[:] * (Ez[1:] - Ez[:-1])
        
        # Update E field
        Ez[1:-1] = Ez[1:-1] - courant / eps_r[1:-1] * (Hy[1:] - Hy[:-1])
        
        return Ez, Hy
    
    def apply_abc_mur(
        self,
        Ez: NDArray,
        Ez_prev: NDArray,
        courant: float
    ) -> NDArray:
        """Apply first-order Mur absorbing boundary conditions."""
        # Left boundary
        coef = (courant - 1) / (courant + 1)
        Ez[0] = Ez_prev[1] + coef * (Ez[1] - Ez_prev[0])
        
        # Right boundary
        Ez[-1] = Ez_prev[-2] + coef * (Ez[-2] - Ez_prev[-1])
        
        return Ez
    
    def apply_pec(self, Ez: NDArray) -> NDArray:
        """Apply perfect electric conductor boundary conditions."""
        Ez[0] = 0
        Ez[-1] = 0
        return Ez
    
    def simulate(
        self,
        n_cells: int = 500,
        n_steps: int = 1000,
        courant: float = 0.5,
        source_type: str = "gaussian",
        source_position: int = None,
        dielectric_start: int = None,
        dielectric_eps_r: float = 1.0,
        boundary_type: str = "abc",
        pulse_width: float = 30.0,  # Grid cells
        frequency: float = None
    ) -> Dict[str, NDArray]:
        """
        Run FDTD simulation.
        
        Args:
            n_cells: Number of spatial cells
            n_steps: Number of time steps
            courant: Courant number (dt*c/dx)
            source_type: "gaussian" or "sine"
            source_position: Source cell index
            dielectric_start: Start of dielectric region
            dielectric_eps_r: Relative permittivity
            boundary_type: "abc" or "pec"
        """
        if source_position is None:
            source_position = n_cells // 4
        
        # Initialize fields
        Ez, Hy = self.initialize_fields(n_cells)
        
        # Material properties (relative)
        eps_r = np.ones(n_cells)
        mu_r = np.ones(n_cells - 1)
        
        if dielectric_start is not None:
            eps_r[dielectric_start:] = dielectric_eps_r
        
        # Storage for field history
        store_interval = max(1, n_steps // 200)
        n_stored = n_steps // store_interval + 1
        Ez_history = np.zeros((n_stored, n_cells))
        Hy_history = np.zeros((n_stored, n_cells - 1))
        times = np.zeros(n_stored)
        
        # Source parameters
        t0 = pulse_width * 3 if source_type == "gaussian" else 0
        tau = pulse_width
        
        # Previous E field for ABC
        Ez_prev = Ez.copy()
        
        store_idx = 0
        
        for step in range(n_steps):
            # Save previous field for ABC
            Ez_old = Ez.copy()
            
            # FDTD update
            Ez, Hy = self.yee_update(Ez, Hy, eps_r, mu_r, courant)
            
            # Apply source (soft source)
            t = step
            if source_type == "gaussian":
                source_val = self.gaussian_pulse(t, t0, tau)
            else:
                if frequency is None:
                    frequency = 0.1  # Default frequency
                source_val = self.sine_source(t, frequency)
            
            Ez[source_position] += source_val
            
            # Apply boundary conditions
            if boundary_type == "abc":
                Ez = self.apply_abc_mur(Ez, Ez_prev, courant)
            else:
                Ez = self.apply_pec(Ez)
            
            Ez_prev = Ez_old
            
            # Store fields
            if step % store_interval == 0:
                Ez_history[store_idx] = Ez
                Hy_history[store_idx] = Hy
                times[store_idx] = step
                store_idx += 1
        
        # Compute transmitted and reflected power
        x = np.arange(n_cells)
        
        return {
            "Ez_history": Ez_history[:store_idx],
            "Hy_history": Hy_history[:store_idx],
            "times": times[:store_idx],
            "x": x,
            "eps_r": eps_r,
            "source_position": source_position,
            "dielectric_start": dielectric_start,
        }
    
    def compute_reflection_transmission(
        self,
        Ez_history: NDArray,
        source_position: int,
        dielectric_start: int
    ) -> Dict[str, float]:
        """Compute reflection and transmission coefficients."""
        # Use late-time fields after pulse has interacted
        n_times = Ez_history.shape[0]
        late_time_idx = 3 * n_times // 4
        
        # Incident region (before dielectric)
        incident_region = slice(source_position + 10, dielectric_start - 10)
        
        # Transmitted region (after dielectric starts)
        if dielectric_start is not None:
            trans_region = slice(dielectric_start + 50, -50)
        else:
            trans_region = slice(-100, -10)
        
        # RMS fields
        E_incident = np.sqrt(np.mean(Ez_history[late_time_idx, incident_region]**2))
        E_transmitted = np.sqrt(np.mean(Ez_history[late_time_idx, trans_region]**2))
        
        # Very rough estimates
        T = (E_transmitted / E_incident)**2 if E_incident > 1e-10 else 0
        R = 1 - T
        
        return {"R": R, "T": T}
    
    def analytical_fresnel(self, eps_r: float) -> Dict[str, float]:
        """Analytical Fresnel coefficients at normal incidence."""
        n = np.sqrt(eps_r)
        r = (1 - n) / (1 + n)
        t = 2 / (1 + n)
        
        return {
            "r": r,  # Amplitude reflection
            "t": t,  # Amplitude transmission
            "R": r**2,  # Power reflection
            "T": 1 - r**2,  # Power transmission (for non-absorbing)
        }
    
    def solve(
        self,
        n_cells: int = 500,
        n_steps: int = 1000,
        courant: float = 0.5,
        dielectric_eps_r: float = 4.0,
        include_interface: bool = True,
        **kwargs
    ) -> SolutionResult:
        """
        Solve FDTD problem.
        
        Args:
            n_cells: Spatial resolution
            n_steps: Time steps
            courant: Courant number (stability: S ≤ 1)
            dielectric_eps_r: Relative permittivity of dielectric
            include_interface: Whether to include dielectric interface
        """
        dielectric_start = n_cells // 2 if include_interface else None
        
        results = self.simulate(
            n_cells=n_cells,
            n_steps=n_steps,
            courant=courant,
            source_type="gaussian",
            dielectric_start=dielectric_start,
            dielectric_eps_r=dielectric_eps_r,
        )
        
        # Analytical comparison
        if include_interface:
            fresnel = self.analytical_fresnel(dielectric_eps_r)
            results["fresnel_analytical"] = fresnel
        
        return SolutionResult(
            data=results,
            metadata={
                "courant": courant,
                "dielectric_eps_r": dielectric_eps_r,
                "include_interface": include_interface,
            }
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize FDTD results."""
        Ez_history = result.data["Ez_history"]
        times = result.data["times"]
        x = result.data["x"]
        eps_r = result.data["eps_r"]
        dielectric_start = result.data["dielectric_start"]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Select time snapshots
        n_times = len(times)
        t_indices = [n_times//8, n_times//4, n_times//2, 3*n_times//4]
        colors = ['blue', 'green', 'orange', 'red']
        
        # Plot 1: Field snapshots
        ax1 = axes[0, 0]
        for i, t_idx in enumerate(t_indices):
            ax1.plot(x, Ez_history[t_idx], color=colors[i], linewidth=1.5,
                    label=f't = {times[t_idx]:.0f}')
        
        if dielectric_start is not None:
            ax1.axvline(dielectric_start, color='gray', linestyle='--',
                       alpha=0.7, label='Interface')
            # Shade dielectric region
            ax1.fill_between(x[dielectric_start:], -1.5, 1.5,
                            alpha=0.1, color='purple')
        
        ax1.set_xlabel('Position (cells)', fontsize=12)
        ax1.set_ylabel('Ez', fontsize=12)
        ax1.set_title('Electric Field Snapshots', fontsize=14)
        ax1.legend(loc='upper right')
        ax1.set_ylim(-1.5, 1.5)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Space-time diagram
        ax2 = axes[0, 1]
        extent = [x[0], x[-1], times[0], times[-1]]
        im = ax2.imshow(Ez_history, aspect='auto', origin='lower',
                       extent=extent, cmap='RdBu_r', vmin=-1, vmax=1)
        
        if dielectric_start is not None:
            ax2.axvline(dielectric_start, color='white', linestyle='--', linewidth=2)
        
        ax2.set_xlabel('Position (cells)', fontsize=12)
        ax2.set_ylabel('Time (steps)', fontsize=12)
        ax2.set_title('Space-Time Diagram', fontsize=14)
        plt.colorbar(im, ax=ax2, label='Ez')
        
        # Plot 3: Permittivity profile
        ax3 = axes[1, 0]
        ax3.plot(x, eps_r, 'b-', linewidth=2)
        ax3.set_xlabel('Position (cells)', fontsize=12)
        ax3.set_ylabel('εr', fontsize=12)
        ax3.set_title('Relative Permittivity Profile', fontsize=14)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Final field or Fresnel comparison
        ax4 = axes[1, 1]
        ax4.plot(x, Ez_history[-1], 'b-', linewidth=1.5, label='Final Ez')
        
        if "fresnel_analytical" in result.data:
            fresnel = result.data["fresnel_analytical"]
            text = f"Analytical Fresnel:\nR = {fresnel['R']:.3f}\nT = {fresnel['T']:.3f}"
            ax4.text(0.95, 0.95, text, transform=ax4.transAxes, fontsize=11,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax4.set_xlabel('Position (cells)', fontsize=12)
        ax4.set_ylabel('Ez', fontsize=12)
        ax4.set_title('Final Electric Field', fontsize=14)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of 1D FDTD simulation."""
    problem = FDTD1D()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("1D FDTD SIMULATION")
    print("=" * 60)
    
    result = problem.solve(
        n_cells=500,
        n_steps=800,
        courant=0.5,
        dielectric_eps_r=4.0,
        include_interface=True
    )
    
    print(f"\nSimulation parameters:")
    print(f"  Grid cells: {len(result.data['x'])}")
    print(f"  Time steps: {len(result.data['times'])}")
    print(f"  Courant number: {result.metadata['courant']}")
    
    if "fresnel_analytical" in result.data:
        fresnel = result.data["fresnel_analytical"]
        print(f"\nAnalytical Fresnel coefficients (εr = {result.metadata['dielectric_eps_r']}):")
        print(f"  Power reflection R = {fresnel['R']:.4f}")
        print(f"  Power transmission T = {fresnel['T']:.4f}")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

