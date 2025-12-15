"""
Molecular Dynamics: Lennard-Jones Fluid
=======================================

Problem: Simulate a Lennard-Jones fluid using molecular dynamics,
compute thermodynamic properties, and observe phase behavior.

Physical Context:
The Lennard-Jones potential is the standard model for noble gas interactions:

    V(r) = 4ε[(σ/r)¹² - (σ/r)⁶]

The repulsive r⁻¹² term models Pauli exclusion, while the attractive
r⁻⁶ term represents van der Waals dispersion forces.

Difficulty: ADVANCED
"""

import numpy as np
from numpy.typing import NDArray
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
class LennardJonesMD(PhysicsProblem):
    """
    Molecular dynamics simulation of Lennard-Jones fluid.
    
    Features:
    - Velocity Verlet integration
    - Periodic boundary conditions
    - Neighbor list optimization
    - NVE and NVT ensembles
    - Thermodynamic property calculation
    """
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="Molecular Dynamics: Lennard-Jones Fluid Simulation",
            category=ProblemCategory.STATISTICAL_MECHANICS,
            secondary_tags=[
                "molecular dynamics",
                "Lennard-Jones",
                "pair potential",
                "thermodynamics",
                "radial distribution",
                "velocity Verlet"
            ],
            difficulty=DifficultyLevel.ADVANCED,
            prerequisites=[
                "Classical mechanics",
                "Statistical mechanics",
                "Thermodynamics",
            ],
            references=[
                "Allen & Tildesley - Computer Simulation of Liquids",
                "Frenkel & Smit - Understanding Molecular Simulation",
                "Rapaport, D.C. - The Art of Molecular Dynamics Simulation",
            ],
            estimated_time=4.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  MOLECULAR DYNAMICS: LENNARD-JONES FLUID                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
The Lennard-Jones (LJ) potential models interactions between neutral atoms:

                    ⎡⎛ σ ⎞¹²   ⎛ σ ⎞⁶⎤
    V_LJ(r) = 4ε ⎢⎜ ─ ⎟   - ⎜ ─ ⎟ ⎥
                    ⎣⎝ r ⎠     ⎝ r ⎠ ⎦

• ε: Depth of potential well (energy scale)
• σ: Distance at which V = 0 (length scale)
• r_min = 2^(1/6)σ ≈ 1.12σ: Equilibrium separation

REDUCED UNITS
─────────────
Using LJ units (ε = σ = m = 1):
• Length: σ
• Energy: ε
• Time: τ = σ√(m/ε)
• Temperature: ε/kB

EQUATIONS OF MOTION
───────────────────
Newton's equations with pairwise forces:

    m d²rᵢ/dt² = Fᵢ = -∇ᵢU = -Σⱼ≠ᵢ ∇V_LJ(rᵢⱼ)

Force from LJ potential:

           24ε ⎡  ⎛ σ ⎞¹²     ⎛ σ ⎞⁶⎤
    F(r) = ─── ⎢2 ⎜ ─ ⎟   - ⎜ ─ ⎟ ⎥ r̂
            r  ⎣  ⎝ r ⎠      ⎝ r ⎠ ⎦

THERMODYNAMIC OBSERVABLES
─────────────────────────
• Kinetic temperature: T = ⟨Σᵢ mᵢvᵢ²⟩ / (3NkB)
• Pressure (virial): P = NkBT/V + ⟨Σᵢ<ⱼ rᵢⱼ · Fᵢⱼ⟩ / (3V)
• Radial distribution function: g(r) = ⟨n(r)⟩ / (4πr²ρdr)

SPECIFIC TASKS
──────────────
1. Implement velocity Verlet integrator in periodic box.

2. Initialize system:
   - FCC lattice positions
   - Maxwell-Boltzmann velocity distribution

3. Compute forces with cutoff radius (typically rc = 2.5σ).

4. Measure thermodynamic properties:
   - Temperature, pressure, energy
   - Radial distribution function g(r)
   - Mean square displacement (diffusion)

5. Implement Berendsen thermostat for NVT ensemble.

6. Observe solid-liquid-gas phases at different densities/temperatures.

DELIVERABLES
────────────
• Energy conservation plot (NVE)
• Temperature equilibration (NVT)
• g(r) showing liquid structure
• Phase behavior analysis
"""
    
    def __init__(self, epsilon: float = 1.0, sigma: float = 1.0, mass: float = 1.0):
        self.epsilon = epsilon
        self.sigma = sigma
        self.mass = mass
        self.r_cut = 2.5 * sigma
    
    def lj_potential(self, r: NDArray) -> NDArray:
        """Lennard-Jones potential V(r)."""
        r_safe = np.where(r > 0.1 * self.sigma, r, 0.1 * self.sigma)
        sr6 = (self.sigma / r_safe) ** 6
        return 4 * self.epsilon * (sr6**2 - sr6)
    
    def lj_force_magnitude(self, r: NDArray) -> NDArray:
        """Magnitude of LJ force F(r) = -dV/dr."""
        r_safe = np.where(r > 0.1 * self.sigma, r, 0.1 * self.sigma)
        sr6 = (self.sigma / r_safe) ** 6
        return 24 * self.epsilon / r_safe * (2 * sr6**2 - sr6)
    
    def minimum_image(
        self, dr: NDArray, box_size: float
    ) -> NDArray:
        """Apply minimum image convention for periodic boundaries."""
        return dr - box_size * np.round(dr / box_size)
    
    def compute_forces(
        self, positions: NDArray, box_size: float
    ) -> Tuple[NDArray, float, float]:
        """
        Compute all pairwise forces and potential energy.
        
        Returns: (forces, potential_energy, virial)
        """
        N = len(positions)
        forces = np.zeros_like(positions)
        potential = 0.0
        virial = 0.0
        
        # Potential shift at cutoff for smooth truncation
        V_cut = self.lj_potential(np.array([self.r_cut]))[0]
        
        for i in range(N):
            for j in range(i + 1, N):
                # Minimum image distance
                dr = self.minimum_image(
                    positions[j] - positions[i], box_size
                )
                r = np.linalg.norm(dr)
                
                if r < self.r_cut:
                    # Force calculation
                    f_mag = self.lj_force_magnitude(np.array([r]))[0]
                    f_vec = f_mag * dr / r
                    
                    forces[i] += f_vec
                    forces[j] -= f_vec
                    
                    # Potential energy (shifted)
                    potential += self.lj_potential(np.array([r]))[0] - V_cut
                    
                    # Virial for pressure
                    virial += np.dot(dr, f_vec)
        
        return forces, potential, virial
    
    def kinetic_energy(self, velocities: NDArray) -> float:
        """Total kinetic energy."""
        return 0.5 * self.mass * np.sum(velocities ** 2)
    
    def temperature(self, velocities: NDArray) -> float:
        """Instantaneous kinetic temperature."""
        N = len(velocities)
        KE = self.kinetic_energy(velocities)
        return 2 * KE / (3 * N)  # kB = 1 in reduced units
    
    def initialize_fcc(self, n_cells: int, density: float) -> Tuple[NDArray, float]:
        """
        Initialize FCC lattice.
        
        Returns: (positions, box_size)
        """
        # FCC unit cell has 4 atoms
        N = 4 * n_cells ** 3
        box_size = (N / density) ** (1/3)
        a = box_size / n_cells  # Lattice constant
        
        # FCC basis
        basis = np.array([
            [0, 0, 0],
            [0.5, 0.5, 0],
            [0.5, 0, 0.5],
            [0, 0.5, 0.5]
        ]) * a
        
        positions = []
        for ix in range(n_cells):
            for iy in range(n_cells):
                for iz in range(n_cells):
                    origin = np.array([ix, iy, iz]) * a
                    for b in basis:
                        positions.append(origin + b)
        
        return np.array(positions), box_size
    
    def initialize_velocities(self, N: int, temperature: float) -> NDArray:
        """Initialize Maxwell-Boltzmann distributed velocities."""
        # Random velocities from Gaussian
        sigma_v = np.sqrt(temperature / self.mass)
        velocities = np.random.normal(0, sigma_v, (N, 3))
        
        # Remove center of mass velocity
        velocities -= np.mean(velocities, axis=0)
        
        # Rescale to exact temperature
        current_T = self.temperature(velocities)
        if current_T > 0:
            velocities *= np.sqrt(temperature / current_T)
        
        return velocities
    
    def velocity_verlet_step(
        self,
        positions: NDArray,
        velocities: NDArray,
        forces: NDArray,
        box_size: float,
        dt: float
    ) -> Tuple[NDArray, NDArray, NDArray, float, float]:
        """
        Single velocity Verlet integration step.
        
        Returns: (new_positions, new_velocities, new_forces, PE, virial)
        """
        # Half-step velocity
        velocities_half = velocities + 0.5 * dt * forces / self.mass
        
        # Full-step position
        positions_new = positions + dt * velocities_half
        
        # Apply periodic boundaries
        positions_new = positions_new % box_size
        
        # Compute new forces
        forces_new, PE, virial = self.compute_forces(positions_new, box_size)
        
        # Complete velocity step
        velocities_new = velocities_half + 0.5 * dt * forces_new / self.mass
        
        return positions_new, velocities_new, forces_new, PE, virial
    
    def berendsen_thermostat(
        self, velocities: NDArray, current_T: float, target_T: float, tau: float, dt: float
    ) -> NDArray:
        """Berendsen velocity rescaling thermostat."""
        if current_T > 0:
            lambda_scale = np.sqrt(1 + (dt / tau) * (target_T / current_T - 1))
            return velocities * lambda_scale
        return velocities
    
    def compute_rdf(
        self,
        positions: NDArray,
        box_size: float,
        n_bins: int = 100,
        r_max: float = None
    ) -> Tuple[NDArray, NDArray]:
        """Compute radial distribution function g(r)."""
        if r_max is None:
            r_max = box_size / 2
        
        N = len(positions)
        dr = r_max / n_bins
        r_bins = np.linspace(0, r_max, n_bins + 1)
        r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
        
        hist = np.zeros(n_bins)
        
        for i in range(N):
            for j in range(i + 1, N):
                d = self.minimum_image(positions[j] - positions[i], box_size)
                r = np.linalg.norm(d)
                if r < r_max:
                    bin_idx = int(r / dr)
                    if bin_idx < n_bins:
                        hist[bin_idx] += 2  # Count both i-j and j-i
        
        # Normalize by ideal gas
        rho = N / box_size**3
        for k in range(n_bins):
            shell_volume = 4 * np.pi * r_centers[k]**2 * dr
            if shell_volume > 0:
                hist[k] /= (N * rho * shell_volume)
        
        return r_centers, hist
    
    def simulate(
        self,
        n_cells: int = 3,
        density: float = 0.8,
        target_T: float = 1.0,
        dt: float = 0.005,
        n_steps: int = 5000,
        n_equilibrate: int = 1000,
        use_thermostat: bool = True,
        thermostat_tau: float = 0.5
    ) -> Dict[str, NDArray]:
        """Run molecular dynamics simulation."""
        # Initialize
        positions, box_size = self.initialize_fcc(n_cells, density)
        N = len(positions)
        velocities = self.initialize_velocities(N, target_T)
        forces, PE, virial = self.compute_forces(positions, box_size)
        
        # Storage
        store_interval = max(1, n_steps // 1000)
        n_stored = (n_steps - n_equilibrate) // store_interval + 1
        
        times = np.zeros(n_stored)
        energies = np.zeros(n_stored)
        temperatures = np.zeros(n_stored)
        pressures = np.zeros(n_stored)
        
        store_idx = 0
        
        for step in range(n_steps):
            # Integration step
            positions, velocities, forces, PE, virial = self.velocity_verlet_step(
                positions, velocities, forces, box_size, dt
            )
            
            # Thermostat (during equilibration or always if requested)
            if use_thermostat:
                current_T = self.temperature(velocities)
                velocities = self.berendsen_thermostat(
                    velocities, current_T, target_T, thermostat_tau, dt
                )
            
            # Store after equilibration
            if step >= n_equilibrate and (step - n_equilibrate) % store_interval == 0:
                KE = self.kinetic_energy(velocities)
                T = self.temperature(velocities)
                P = (N * T + virial / 3) / box_size**3
                
                times[store_idx] = step * dt
                energies[store_idx] = (KE + PE) / N
                temperatures[store_idx] = T
                pressures[store_idx] = P
                store_idx += 1
        
        # Compute final RDF
        r_rdf, g_r = self.compute_rdf(positions, box_size)
        
        return {
            "times": times[:store_idx],
            "energies": energies[:store_idx],
            "temperatures": temperatures[:store_idx],
            "pressures": pressures[:store_idx],
            "final_positions": positions,
            "final_velocities": velocities,
            "r_rdf": r_rdf,
            "g_r": g_r,
            "box_size": box_size,
            "N": N,
            "density": density,
        }
    
    def solve(
        self,
        n_cells: int = 3,
        density: float = 0.8,
        temperature: float = 1.0,
        dt: float = 0.005,
        n_steps: int = 5000,
        n_equilibrate: int = 1000,
        ensemble: str = "NVT",
        **kwargs
    ) -> SolutionResult:
        """
        Solve LJ fluid simulation.
        
        Args:
            n_cells: Number of FCC unit cells per dimension
            density: Number density in reduced units
            temperature: Target temperature in reduced units
            dt: Time step
            n_steps: Total simulation steps
            n_equilibrate: Equilibration steps
            ensemble: "NVE" or "NVT"
        """
        use_thermostat = (ensemble == "NVT")
        
        results = self.simulate(
            n_cells=n_cells,
            density=density,
            target_T=temperature,
            dt=dt,
            n_steps=n_steps,
            n_equilibrate=n_equilibrate,
            use_thermostat=use_thermostat
        )
        
        return SolutionResult(
            data=results,
            metadata={
                "ensemble": ensemble,
                "target_temperature": temperature,
                "dt": dt,
            }
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize MD simulation results."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        times = result.data["times"]
        
        # Plot 1: Energy
        ax1 = axes[0, 0]
        ax1.plot(times, result.data["energies"], 'b-', linewidth=1)
        ax1.set_xlabel('Time (τ)', fontsize=12)
        ax1.set_ylabel('Energy per particle (ε)', fontsize=12)
        ax1.set_title('Total Energy', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Temperature
        ax2 = axes[0, 1]
        ax2.plot(times, result.data["temperatures"], 'r-', linewidth=1)
        target_T = result.metadata.get("target_temperature", 1.0)
        ax2.axhline(target_T, color='gray', linestyle='--', 
                   label=f'Target T = {target_T}')
        ax2.set_xlabel('Time (τ)', fontsize=12)
        ax2.set_ylabel('Temperature (ε/kB)', fontsize=12)
        ax2.set_title('Temperature', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Pressure
        ax3 = axes[1, 0]
        ax3.plot(times, result.data["pressures"], 'g-', linewidth=1)
        ax3.set_xlabel('Time (τ)', fontsize=12)
        ax3.set_ylabel('Pressure (ε/σ³)', fontsize=12)
        ax3.set_title('Pressure', fontsize=14)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: RDF
        ax4 = axes[1, 1]
        ax4.plot(result.data["r_rdf"], result.data["g_r"], 'b-', linewidth=2)
        ax4.axhline(1, color='gray', linestyle='--', alpha=0.5)
        ax4.set_xlabel('r/σ', fontsize=12)
        ax4.set_ylabel('g(r)', fontsize=12)
        ax4.set_title('Radial Distribution Function', fontsize=14)
        ax4.set_xlim(0, None)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of LJ molecular dynamics."""
    problem = LennardJonesMD()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("LENNARD-JONES MOLECULAR DYNAMICS")
    print("=" * 60)
    
    print("\nRunning NVT simulation...")
    result = problem.solve(
        n_cells=3,
        density=0.8,
        temperature=1.0,
        n_steps=5000,
        n_equilibrate=1000,
        ensemble="NVT"
    )
    
    print(f"\nSystem: N = {result.data['N']} particles")
    print(f"Density: ρ = {result.data['density']:.3f} σ⁻³")
    print(f"Box size: L = {result.data['box_size']:.3f} σ")
    
    T_avg = np.mean(result.data["temperatures"])
    P_avg = np.mean(result.data["pressures"])
    E_avg = np.mean(result.data["energies"])
    
    print(f"\nThermodynamic averages:")
    print(f"  ⟨T⟩ = {T_avg:.4f} ε/kB")
    print(f"  ⟨P⟩ = {P_avg:.4f} ε/σ³")
    print(f"  ⟨E⟩ = {E_avg:.4f} ε per particle")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

