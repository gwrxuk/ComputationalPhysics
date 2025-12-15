"""
N-Body Gravitational Dynamics
=============================

Problem: Simulate the gravitational interaction of N massive bodies
using symplectic integrators and analyze orbital dynamics.

Physical Context:
The N-body problem is fundamental to celestial mechanics, from planetary
systems to galaxy dynamics. For N ≥ 3, the system is generally chaotic
with no closed-form solution.

The equations of motion derive from Newton's law of gravitation:
    m_i d²r_i/dt² = -G Σⱼ≠ᵢ m_i m_j (r_i - r_j) / |r_i - r_j|³

Difficulty: ADVANCED
"""

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Optional, Tuple, Callable

from ..framework import (
    PhysicsProblem,
    ProblemMetadata,
    ProblemCategory,
    DifficultyLevel,
    SolutionResult,
    ProblemRegistry,
)


@ProblemRegistry.register
class NBodyGravitation(PhysicsProblem):
    """
    N-body gravitational dynamics with symplectic integration.
    
    Features:
    - Velocity Verlet (symplectic) integrator
    - Energy and momentum conservation monitoring
    - Collision detection
    - Orbit visualization
    """
    
    G = 1.0  # Gravitational constant (normalized units)
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="N-Body Gravitational Dynamics: Symplectic Integration",
            category=ProblemCategory.CLASSICAL_MECHANICS,
            secondary_tags=[
                "N-body problem",
                "gravitational dynamics",
                "symplectic integrators",
                "energy conservation",
                "celestial mechanics",
                "chaos"
            ],
            difficulty=DifficultyLevel.ADVANCED,
            prerequisites=[
                "Classical mechanics (Lagrangian/Hamiltonian)",
                "Numerical integration",
                "Energy conservation principles",
            ],
            references=[
                "Goldstein, H. - Classical Mechanics, Ch. 3",
                "Hairer, E. et al. - Geometric Numerical Integration",
                "Murray & Dermott - Solar System Dynamics",
            ],
            estimated_time=4.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  N-BODY GRAVITATIONAL DYNAMICS                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
The gravitational N-body problem describes the motion of N massive particles
under mutual gravitational attraction:

    d²rᵢ        mⱼ(rⱼ - rᵢ)
    ──── = G Σ  ───────────
    dt²    j≠i  |rⱼ - rᵢ|³

For N = 2: Kepler problem (exactly solvable)
For N ≥ 3: Generally chaotic, requires numerical integration

CONSERVED QUANTITIES
────────────────────
• Total energy: E = T + V = Σᵢ ½mᵢvᵢ² - G Σᵢ<ⱼ mᵢmⱼ/rᵢⱼ
• Total momentum: P = Σᵢ mᵢvᵢ
• Total angular momentum: L = Σᵢ rᵢ × mᵢvᵢ

NUMERICAL METHODS
─────────────────
Standard methods like RK4 accumulate energy error. Symplectic integrators
(Verlet, leapfrog) preserve the Hamiltonian structure and maintain
bounded energy error over long times.

Velocity Verlet algorithm:
1. vᵢ(t + dt/2) = vᵢ(t) + ½ aᵢ(t) dt
2. rᵢ(t + dt) = rᵢ(t) + vᵢ(t + dt/2) dt
3. vᵢ(t + dt) = vᵢ(t + dt/2) + ½ aᵢ(t + dt) dt

SPECIFIC TASKS
──────────────
1. Implement velocity Verlet integrator for N bodies.

2. Test with Kepler problem (N = 2):
   - Verify energy and angular momentum conservation
   - Reproduce elliptical orbits with correct eccentricity

3. Simulate Sun-Earth-Jupiter system:
   - Investigate stability of Earth's orbit
   - Analyze perturbations from Jupiter

4. Study three-body figure-8 choreography:
   - Three equal masses following a figure-8 path
   - Test stability to perturbations

5. Compute Poincaré sections for chaotic orbits.

DELIVERABLES
────────────
• Orbit trajectories in 2D and 3D
• Energy/momentum conservation plots
• Phase space diagrams
• Lyapunov exponent estimation for chaotic cases
"""
    
    def gravitational_acceleration(
        self, 
        positions: NDArray,  # Shape: (N, 3)
        masses: NDArray,     # Shape: (N,)
        softening: float = 0.0
    ) -> NDArray:
        """
        Compute gravitational acceleration on each body.
        
        Uses softening parameter to avoid singularities.
        """
        N = len(masses)
        accelerations = np.zeros_like(positions)
        
        for i in range(N):
            for j in range(N):
                if i != j:
                    r_ij = positions[j] - positions[i]
                    r_mag = np.sqrt(np.sum(r_ij**2) + softening**2)
                    accelerations[i] += self.G * masses[j] * r_ij / r_mag**3
        
        return accelerations
    
    def kinetic_energy(self, velocities: NDArray, masses: NDArray) -> float:
        """Total kinetic energy: T = Σ ½mᵢvᵢ²"""
        return 0.5 * np.sum(masses[:, np.newaxis] * velocities**2)
    
    def potential_energy(
        self, positions: NDArray, masses: NDArray, softening: float = 0.0
    ) -> float:
        """Total gravitational potential energy: V = -G Σᵢ<ⱼ mᵢmⱼ/rᵢⱼ"""
        N = len(masses)
        V = 0.0
        
        for i in range(N):
            for j in range(i + 1, N):
                r_ij = np.sqrt(np.sum((positions[i] - positions[j])**2) + softening**2)
                V -= self.G * masses[i] * masses[j] / r_ij
        
        return V
    
    def total_momentum(self, velocities: NDArray, masses: NDArray) -> NDArray:
        """Total momentum: P = Σ mᵢvᵢ"""
        return np.sum(masses[:, np.newaxis] * velocities, axis=0)
    
    def total_angular_momentum(
        self, positions: NDArray, velocities: NDArray, masses: NDArray
    ) -> NDArray:
        """Total angular momentum: L = Σ rᵢ × mᵢvᵢ"""
        L = np.zeros(3)
        for i in range(len(masses)):
            L += masses[i] * np.cross(positions[i], velocities[i])
        return L
    
    def velocity_verlet_step(
        self,
        positions: NDArray,
        velocities: NDArray,
        masses: NDArray,
        dt: float,
        softening: float = 0.0
    ) -> Tuple[NDArray, NDArray]:
        """
        Single step of velocity Verlet integration.
        
        Symplectic integrator preserving phase space structure.
        """
        # Half-step velocity update
        acc = self.gravitational_acceleration(positions, masses, softening)
        velocities_half = velocities + 0.5 * dt * acc
        
        # Full-step position update
        positions_new = positions + dt * velocities_half
        
        # Compute new accelerations
        acc_new = self.gravitational_acceleration(positions_new, masses, softening)
        
        # Complete velocity update
        velocities_new = velocities_half + 0.5 * dt * acc_new
        
        return positions_new, velocities_new
    
    def integrate(
        self,
        positions_init: NDArray,
        velocities_init: NDArray,
        masses: NDArray,
        dt: float,
        n_steps: int,
        softening: float = 0.0,
        store_interval: int = 1
    ) -> Dict[str, NDArray]:
        """
        Integrate N-body system over time.
        
        Returns trajectory and conservation diagnostics.
        """
        positions = positions_init.copy()
        velocities = velocities_init.copy()
        
        n_stored = n_steps // store_interval + 1
        N = len(masses)
        
        # Storage arrays
        positions_history = np.zeros((n_stored, N, 3))
        velocities_history = np.zeros((n_stored, N, 3))
        times = np.zeros(n_stored)
        energies = np.zeros(n_stored)
        momenta = np.zeros((n_stored, 3))
        angular_momenta = np.zeros((n_stored, 3))
        
        store_idx = 0
        
        for step in range(n_steps):
            if step % store_interval == 0:
                positions_history[store_idx] = positions
                velocities_history[store_idx] = velocities
                times[store_idx] = step * dt
                
                T = self.kinetic_energy(velocities, masses)
                V = self.potential_energy(positions, masses, softening)
                energies[store_idx] = T + V
                momenta[store_idx] = self.total_momentum(velocities, masses)
                angular_momenta[store_idx] = self.total_angular_momentum(
                    positions, velocities, masses
                )
                
                store_idx += 1
            
            # Integration step
            positions, velocities = self.velocity_verlet_step(
                positions, velocities, masses, dt, softening
            )
        
        # Store final state
        if store_idx < n_stored:
            positions_history[store_idx] = positions
            velocities_history[store_idx] = velocities
            times[store_idx] = n_steps * dt
            T = self.kinetic_energy(velocities, masses)
            V = self.potential_energy(positions, masses, softening)
            energies[store_idx] = T + V
            momenta[store_idx] = self.total_momentum(velocities, masses)
            angular_momenta[store_idx] = self.total_angular_momentum(
                positions, velocities, masses
            )
        
        return {
            "positions": positions_history[:store_idx + 1],
            "velocities": velocities_history[:store_idx + 1],
            "times": times[:store_idx + 1],
            "energies": energies[:store_idx + 1],
            "momenta": momenta[:store_idx + 1],
            "angular_momenta": angular_momenta[:store_idx + 1],
        }
    
    def kepler_initial_conditions(
        self, 
        M: float = 1.0, 
        m: float = 1e-3,
        a: float = 1.0,
        e: float = 0.5
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Generate initial conditions for Kepler problem (2-body).
        
        Args:
            M: Central mass
            m: Orbiting mass
            a: Semi-major axis
            e: Eccentricity
        """
        masses = np.array([M, m])
        
        # Start at perihelion
        r_peri = a * (1 - e)
        v_peri = np.sqrt(self.G * (M + m) * (2 / r_peri - 1 / a))
        
        # Center of mass frame
        mu = m / (M + m)
        
        positions = np.array([
            [-mu * r_peri, 0, 0],
            [(1 - mu) * r_peri, 0, 0]
        ])
        
        velocities = np.array([
            [0, -mu * v_peri, 0],
            [0, (1 - mu) * v_peri, 0]
        ])
        
        return positions, velocities, masses
    
    def figure_eight_initial_conditions(self) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Initial conditions for the figure-8 three-body choreography.
        
        Discovered by Moore (1993), proven by Chenciner & Montgomery (2000).
        Three equal masses follow a figure-8 path.
        """
        masses = np.array([1.0, 1.0, 1.0])
        
        # Precise initial conditions for figure-8
        x1 = 0.97000436
        y1 = -0.24308753
        vx3 = -0.93240737
        vy3 = -0.86473146
        
        positions = np.array([
            [x1, y1, 0],
            [-x1, -y1, 0],
            [0, 0, 0]
        ])
        
        velocities = np.array([
            [-vx3/2, -vy3/2, 0],
            [-vx3/2, -vy3/2, 0],
            [vx3, vy3, 0]
        ])
        
        return positions, velocities, masses
    
    def solar_system_inner(self) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Simplified Sun-Earth-Jupiter system in normalized units.
        """
        # Masses (normalized to Sun = 1)
        masses = np.array([1.0, 3e-6, 1e-3])  # Sun, Earth, Jupiter
        
        # Initial positions (AU normalized)
        positions = np.array([
            [0, 0, 0],           # Sun
            [1.0, 0, 0],         # Earth at 1 AU
            [5.2, 0, 0],         # Jupiter at 5.2 AU
        ])
        
        # Initial velocities (circular orbits)
        # v = sqrt(GM/r)
        v_earth = np.sqrt(self.G * masses[0] / 1.0)
        v_jupiter = np.sqrt(self.G * masses[0] / 5.2)
        
        velocities = np.array([
            [0, 0, 0],
            [0, v_earth, 0],
            [0, v_jupiter, 0],
        ])
        
        return positions, velocities, masses
    
    def solve(
        self,
        system: str = "kepler",
        dt: float = 0.01,
        n_orbits: float = 5.0,
        eccentricity: float = 0.5,
        softening: float = 0.0,
        **kwargs
    ) -> SolutionResult:
        """
        Solve N-body problem for specified system.
        
        Args:
            system: "kepler", "figure8", or "solar"
            dt: Time step
            n_orbits: Number of orbital periods to simulate
            eccentricity: Eccentricity for Kepler problem
            softening: Softening parameter for close encounters
        """
        if system == "kepler":
            positions, velocities, masses = self.kepler_initial_conditions(
                e=eccentricity
            )
            # Kepler period: T = 2π√(a³/GM)
            T_orbit = 2 * np.pi * np.sqrt(1.0**3 / (self.G * np.sum(masses)))
        elif system == "figure8":
            positions, velocities, masses = self.figure_eight_initial_conditions()
            T_orbit = 6.32591398  # Known period
        elif system == "solar":
            positions, velocities, masses = self.solar_system_inner()
            T_orbit = 2 * np.pi  # Earth's year
        else:
            raise ValueError(f"Unknown system: {system}")
        
        t_max = n_orbits * T_orbit
        n_steps = int(t_max / dt)
        
        # Integrate
        trajectory = self.integrate(
            positions, velocities, masses, dt, n_steps, softening,
            store_interval=max(1, n_steps // 1000)
        )
        
        # Compute conservation errors
        E0 = trajectory["energies"][0]
        energy_error = (trajectory["energies"] - E0) / np.abs(E0)
        
        L0 = np.linalg.norm(trajectory["angular_momenta"][0])
        L_mag = np.array([np.linalg.norm(L) for L in trajectory["angular_momenta"]])
        angular_momentum_error = (L_mag - L0) / L0 if L0 > 0 else L_mag
        
        result_data = {
            **trajectory,
            "masses": masses,
            "energy_error": energy_error,
            "angular_momentum_error": angular_momentum_error,
            "T_orbit": T_orbit,
        }
        
        return SolutionResult(
            data=result_data,
            metadata={
                "system": system,
                "dt": dt,
                "n_orbits": n_orbits,
            }
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize N-body simulation results."""
        positions = result.data["positions"]
        times = result.data["times"]
        energy_error = result.data["energy_error"]
        angular_momentum_error = result.data["angular_momentum_error"]
        masses = result.data["masses"]
        N = len(masses)
        
        fig = plt.figure(figsize=(16, 12))
        
        # Colors for each body
        colors = plt.cm.tab10(np.linspace(0, 1, N))
        
        # Plot 1: 2D Orbital trajectories (x-y plane)
        ax1 = fig.add_subplot(2, 2, 1)
        for i in range(N):
            ax1.plot(positions[:, i, 0], positions[:, i, 1], 
                    color=colors[i], linewidth=1, alpha=0.7,
                    label=f'Body {i+1} (m={masses[i]:.2e})')
            # Mark initial position
            ax1.scatter(positions[0, i, 0], positions[0, i, 1], 
                       color=colors[i], s=50, marker='o', edgecolor='black')
        
        ax1.set_xlabel('x', fontsize=12)
        ax1.set_ylabel('y', fontsize=12)
        ax1.set_title('Orbital Trajectories (x-y plane)', fontsize=14)
        ax1.legend(loc='upper right', fontsize=9)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: 3D view
        ax2 = fig.add_subplot(2, 2, 2, projection='3d')
        for i in range(N):
            ax2.plot(positions[:, i, 0], positions[:, i, 1], positions[:, i, 2],
                    color=colors[i], linewidth=1, alpha=0.7)
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_zlabel('z')
        ax2.set_title('3D Trajectory', fontsize=14)
        
        # Plot 3: Energy conservation
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.plot(times, energy_error, 'b-', linewidth=1)
        ax3.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax3.set_xlabel('Time', fontsize=12)
        ax3.set_ylabel('ΔE/E₀', fontsize=12)
        ax3.set_title('Energy Conservation', fontsize=14)
        ax3.grid(True, alpha=0.3)
        ax3.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        # Plot 4: Angular momentum conservation
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.plot(times, angular_momentum_error, 'r-', linewidth=1)
        ax4.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax4.set_xlabel('Time', fontsize=12)
        ax4.set_ylabel('ΔL/L₀', fontsize=12)
        ax4.set_title('Angular Momentum Conservation', fontsize=14)
        ax4.grid(True, alpha=0.3)
        ax4.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of N-body simulation."""
    problem = NBodyGravitation()
    
    print(problem.problem_statement())
    
    # Test 1: Kepler problem
    print("\n" + "=" * 60)
    print("KEPLER PROBLEM (2-body)")
    print("=" * 60)
    
    result_kepler = problem.solve(
        system="kepler",
        dt=0.001,
        n_orbits=5,
        eccentricity=0.6
    )
    
    print(f"\nOrbital period: {result_kepler.data['T_orbit']:.4f}")
    print(f"Max energy error: {np.max(np.abs(result_kepler.data['energy_error'])):.2e}")
    print(f"Max L error: {np.max(np.abs(result_kepler.data['angular_momentum_error'])):.2e}")
    
    # Test 2: Figure-8 choreography
    print("\n" + "=" * 60)
    print("FIGURE-8 THREE-BODY CHOREOGRAPHY")
    print("=" * 60)
    
    result_figure8 = problem.solve(
        system="figure8",
        dt=0.001,
        n_orbits=3
    )
    
    print(f"\nPeriod: {result_figure8.data['T_orbit']:.4f}")
    print(f"Max energy error: {np.max(np.abs(result_figure8.data['energy_error'])):.2e}")
    
    # Visualize
    fig1 = problem.visualize(result_kepler)
    fig2 = problem.visualize(result_figure8)
    plt.show()
    
    return result_kepler, result_figure8


if __name__ == "__main__":
    main()

