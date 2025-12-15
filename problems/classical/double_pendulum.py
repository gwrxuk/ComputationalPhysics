"""
Double Pendulum: Chaos and Sensitive Dependence
===============================================

Problem: Analyze the chaotic dynamics of the double pendulum,
computing Lyapunov exponents and demonstrating sensitive dependence
on initial conditions.

Physical Context:
The double pendulum is a paradigmatic example of deterministic chaos.
Despite having exact equations of motion, its long-term behavior is
unpredictable due to exponential sensitivity to initial conditions.

Difficulty: INTERMEDIATE
"""

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
from typing import Dict, Optional, Tuple, List

from ..framework import (
    PhysicsProblem,
    ProblemMetadata,
    ProblemCategory,
    DifficultyLevel,
    SolutionResult,
    ProblemRegistry,
)


@ProblemRegistry.register
class DoublePendulum(PhysicsProblem):
    """
    Double pendulum dynamics and chaos analysis.
    
    Features:
    - Full nonlinear equations of motion
    - Lyapunov exponent calculation
    - Phase space trajectories
    - Poincaré sections
    """
    
    def __init__(self, g: float = 9.81):
        self.g = g
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="Double Pendulum: Chaos and Lyapunov Exponents",
            category=ProblemCategory.CLASSICAL_MECHANICS,
            secondary_tags=[
                "chaos",
                "Lyapunov exponents",
                "sensitive dependence",
                "phase space",
                "Poincaré sections",
                "Lagrangian mechanics"
            ],
            difficulty=DifficultyLevel.INTERMEDIATE,
            prerequisites=[
                "Lagrangian mechanics",
                "Ordinary differential equations",
                "Basic chaos theory",
            ],
            references=[
                "Strogatz, S.H. - Nonlinear Dynamics and Chaos, Ch. 9",
                "Tabor, M. - Chaos and Integrability in Nonlinear Dynamics",
            ],
            estimated_time=3.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  DOUBLE PENDULUM: DETERMINISTIC CHAOS                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
Two point masses m₁, m₂ connected by rigid massless rods of lengths l₁, l₂,
swinging under gravity. Configuration: angles θ₁, θ₂ from vertical.

LAGRANGIAN
──────────
L = ½(m₁+m₂)l₁²θ̇₁² + ½m₂l₂²θ̇₂² + m₂l₁l₂θ̇₁θ̇₂cos(θ₁-θ₂)
    + (m₁+m₂)gl₁cosθ₁ + m₂gl₂cosθ₂

EQUATIONS OF MOTION
───────────────────
The Euler-Lagrange equations yield coupled second-order ODEs:

(m₁+m₂)l₁θ̈₁ + m₂l₂θ̈₂cos(θ₁-θ₂) + m₂l₂θ̇₂²sin(θ₁-θ₂) + (m₁+m₂)gsinθ₁ = 0
m₂l₂θ̈₂ + m₂l₁θ̈₁cos(θ₁-θ₂) - m₂l₁θ̇₁²sin(θ₁-θ₂) + m₂gsinθ₂ = 0

CHAOS CHARACTERISTICS
─────────────────────
• Deterministic: Same initial conditions → same trajectory
• Unpredictable: Tiny differences → exponentially diverging trajectories
• Lyapunov exponent λ: ||δx(t)|| ∝ ||δx(0)|| e^{λt}
  - λ > 0 indicates chaos
  - λ ≈ 1-2 s⁻¹ for typical double pendulum

SPECIFIC TASKS
──────────────
1. Derive and implement the equations of motion.

2. Integrate trajectories for various initial conditions.

3. Demonstrate sensitive dependence:
   - Run two simulations with ε = 10⁻⁹ initial difference
   - Plot separation vs time

4. Compute Lyapunov exponent using:
   - Tangent space method
   - Trajectory separation method

5. Generate Poincaré sections (θ₂ = 0, θ̇₂ > 0).

6. Analyze transition from regular to chaotic motion as energy increases.

DELIVERABLES
────────────
• Trajectory animations
• Phase space portraits
• Lyapunov exponent vs energy
• Poincaré sections showing regular islands and chaotic seas
"""
    
    def equations_of_motion(
        self,
        t: float,
        state: NDArray,
        m1: float,
        m2: float,
        l1: float,
        l2: float
    ) -> NDArray:
        """
        Equations of motion for double pendulum.
        
        State vector: [θ₁, θ₂, ω₁, ω₂] where ω = dθ/dt
        """
        theta1, theta2, omega1, omega2 = state
        
        delta = theta1 - theta2
        cos_delta = np.cos(delta)
        sin_delta = np.sin(delta)
        
        # Denominators
        M = m1 + m2
        denom1 = M * l1 - m2 * l1 * cos_delta**2
        denom2 = (l2 / l1) * denom1
        
        # Angular accelerations
        alpha1 = (
            m2 * l1 * omega1**2 * sin_delta * cos_delta
            + m2 * self.g * np.sin(theta2) * cos_delta
            + m2 * l2 * omega2**2 * sin_delta
            - M * self.g * np.sin(theta1)
        ) / denom1
        
        alpha2 = (
            -m2 * l2 * omega2**2 * sin_delta * cos_delta
            + M * self.g * np.sin(theta1) * cos_delta
            - M * l1 * omega1**2 * sin_delta
            - M * self.g * np.sin(theta2)
        ) / denom2
        
        return np.array([omega1, omega2, alpha1, alpha2])
    
    def total_energy(
        self,
        state: NDArray,
        m1: float,
        m2: float,
        l1: float,
        l2: float
    ) -> float:
        """Total mechanical energy (kinetic + potential)."""
        theta1, theta2, omega1, omega2 = state
        
        # Kinetic energy
        T = 0.5 * (m1 + m2) * l1**2 * omega1**2
        T += 0.5 * m2 * l2**2 * omega2**2
        T += m2 * l1 * l2 * omega1 * omega2 * np.cos(theta1 - theta2)
        
        # Potential energy (zero at θ₁ = θ₂ = 0)
        V = -(m1 + m2) * self.g * l1 * np.cos(theta1)
        V -= m2 * self.g * l2 * np.cos(theta2)
        
        return T + V
    
    def integrate(
        self,
        initial_state: NDArray,
        t_span: Tuple[float, float],
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        n_points: int = 1000,
        method: str = 'RK45'
    ) -> Dict[str, NDArray]:
        """Integrate equations of motion."""
        t_eval = np.linspace(t_span[0], t_span[1], n_points)
        
        solution = solve_ivp(
            lambda t, y: self.equations_of_motion(t, y, m1, m2, l1, l2),
            t_span,
            initial_state,
            method=method,
            t_eval=t_eval,
            rtol=1e-10,
            atol=1e-12
        )
        
        # Compute energies
        energies = np.array([
            self.total_energy(solution.y[:, i], m1, m2, l1, l2)
            for i in range(len(solution.t))
        ])
        
        # Convert to Cartesian coordinates
        theta1 = solution.y[0]
        theta2 = solution.y[1]
        
        x1 = l1 * np.sin(theta1)
        y1 = -l1 * np.cos(theta1)
        x2 = x1 + l2 * np.sin(theta2)
        y2 = y1 - l2 * np.cos(theta2)
        
        return {
            "t": solution.t,
            "theta1": theta1,
            "theta2": theta2,
            "omega1": solution.y[2],
            "omega2": solution.y[3],
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "energy": energies,
        }
    
    def compute_lyapunov_exponent(
        self,
        initial_state: NDArray,
        t_max: float,
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        epsilon: float = 1e-9,
        n_renorm: int = 100
    ) -> Tuple[float, NDArray, NDArray]:
        """
        Compute largest Lyapunov exponent using trajectory separation.
        
        Periodically renormalizes separation to prevent overflow.
        """
        dt = t_max / n_renorm
        
        # Perturbed initial condition
        perturbed_state = initial_state.copy()
        perturbed_state[0] += epsilon
        
        lyapunov_sum = 0.0
        separations = []
        times = []
        
        state1 = initial_state.copy()
        state2 = perturbed_state.copy()
        
        for i in range(n_renorm):
            # Integrate both trajectories
            t_span = (i * dt, (i + 1) * dt)
            
            sol1 = solve_ivp(
                lambda t, y: self.equations_of_motion(t, y, m1, m2, l1, l2),
                t_span, state1, method='RK45', rtol=1e-10
            )
            sol2 = solve_ivp(
                lambda t, y: self.equations_of_motion(t, y, m1, m2, l1, l2),
                t_span, state2, method='RK45', rtol=1e-10
            )
            
            state1 = sol1.y[:, -1]
            state2 = sol2.y[:, -1]
            
            # Compute separation
            separation = np.linalg.norm(state2 - state1)
            
            # Accumulate log of growth
            if separation > 0:
                lyapunov_sum += np.log(separation / epsilon)
            
            separations.append(separation)
            times.append((i + 1) * dt)
            
            # Renormalize separation
            if separation > 0:
                state2 = state1 + epsilon * (state2 - state1) / separation
        
        # Average Lyapunov exponent
        lyapunov = lyapunov_sum / t_max
        
        return lyapunov, np.array(times), np.array(separations)
    
    def solve(
        self,
        theta1_init: float = np.pi / 2,
        theta2_init: float = np.pi / 2,
        omega1_init: float = 0.0,
        omega2_init: float = 0.0,
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        t_max: float = 30.0,
        n_points: int = 3000,
        compute_lyapunov: bool = True,
        compare_perturbation: bool = True,
        perturbation: float = 1e-9,
        **kwargs
    ) -> SolutionResult:
        """
        Solve double pendulum dynamics.
        
        Args:
            theta1_init, theta2_init: Initial angles (radians)
            omega1_init, omega2_init: Initial angular velocities
            m1, m2: Masses
            l1, l2: Rod lengths
            t_max: Maximum simulation time
            compute_lyapunov: Whether to compute Lyapunov exponent
            compare_perturbation: Whether to compare with perturbed trajectory
        """
        initial_state = np.array([theta1_init, theta2_init, omega1_init, omega2_init])
        
        # Main trajectory
        trajectory = self.integrate(
            initial_state, (0, t_max), m1, m2, l1, l2, n_points
        )
        
        result_data = {
            **trajectory,
            "initial_state": initial_state,
            "params": {"m1": m1, "m2": m2, "l1": l1, "l2": l2},
        }
        
        # Perturbed trajectory for chaos demonstration
        if compare_perturbation:
            perturbed_state = initial_state.copy()
            perturbed_state[0] += perturbation
            
            trajectory_perturbed = self.integrate(
                perturbed_state, (0, t_max), m1, m2, l1, l2, n_points
            )
            
            # Compute separation
            separation = np.sqrt(
                (trajectory["theta1"] - trajectory_perturbed["theta1"])**2 +
                (trajectory["theta2"] - trajectory_perturbed["theta2"])**2
            )
            
            result_data["trajectory_perturbed"] = trajectory_perturbed
            result_data["separation"] = separation
            result_data["perturbation"] = perturbation
        
        # Lyapunov exponent
        if compute_lyapunov:
            lyapunov, lyap_times, lyap_sep = self.compute_lyapunov_exponent(
                initial_state, t_max, m1, m2, l1, l2
            )
            result_data["lyapunov_exponent"] = lyapunov
            result_data["lyapunov_times"] = lyap_times
            result_data["lyapunov_separations"] = lyap_sep
        
        return SolutionResult(
            data=result_data,
            metadata={
                "theta1_init": theta1_init,
                "theta2_init": theta2_init,
                "t_max": t_max,
            }
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize double pendulum dynamics."""
        t = result.data["t"]
        theta1 = result.data["theta1"]
        theta2 = result.data["theta2"]
        x2 = result.data["x2"]
        y2 = result.data["y2"]
        energy = result.data["energy"]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Plot 1: Trajectory of second mass
        ax1 = axes[0, 0]
        ax1.plot(x2, y2, 'b-', linewidth=0.5, alpha=0.7)
        ax1.scatter([x2[0]], [y2[0]], color='green', s=100, marker='o', 
                   label='Start', zorder=5)
        ax1.scatter([x2[-1]], [y2[-1]], color='red', s=100, marker='x',
                   label='End', zorder=5)
        ax1.set_xlabel('x', fontsize=12)
        ax1.set_ylabel('y', fontsize=12)
        ax1.set_title('Trajectory of Second Mass', fontsize=14)
        ax1.set_aspect('equal')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Phase space (θ₁ vs ω₁)
        ax2 = axes[0, 1]
        omega1 = result.data["omega1"]
        ax2.plot(theta1, omega1, 'b-', linewidth=0.5, alpha=0.7)
        ax2.set_xlabel('θ₁ (rad)', fontsize=12)
        ax2.set_ylabel('ω₁ (rad/s)', fontsize=12)
        ax2.set_title('Phase Space (θ₁, ω₁)', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Angles vs time
        ax3 = axes[1, 0]
        ax3.plot(t, theta1, 'b-', linewidth=1, label='θ₁')
        ax3.plot(t, theta2, 'r-', linewidth=1, label='θ₂')
        ax3.set_xlabel('Time (s)', fontsize=12)
        ax3.set_ylabel('Angle (rad)', fontsize=12)
        ax3.set_title('Angles vs Time', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Sensitive dependence or energy
        ax4 = axes[1, 1]
        
        if "separation" in result.data:
            separation = result.data["separation"]
            ax4.semilogy(t, separation, 'b-', linewidth=1)
            ax4.set_xlabel('Time (s)', fontsize=12)
            ax4.set_ylabel('Trajectory Separation', fontsize=12)
            ax4.set_title('Sensitive Dependence on Initial Conditions', fontsize=14)
            
            if "lyapunov_exponent" in result.data:
                lyap = result.data["lyapunov_exponent"]
                ax4.text(0.05, 0.95, f'λ = {lyap:.3f} s⁻¹', 
                        transform=ax4.transAxes, fontsize=12,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        else:
            # Plot energy conservation
            E0 = energy[0]
            energy_error = (energy - E0) / np.abs(E0)
            ax4.plot(t, energy_error, 'b-', linewidth=1)
            ax4.set_xlabel('Time (s)', fontsize=12)
            ax4.set_ylabel('ΔE/E₀', fontsize=12)
            ax4.set_title('Energy Conservation', fontsize=14)
        
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of double pendulum chaos."""
    problem = DoublePendulum()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("DOUBLE PENDULUM SIMULATION")
    print("=" * 60)
    
    result = problem.solve(
        theta1_init=np.pi * 0.9,  # Near vertical (chaotic regime)
        theta2_init=np.pi * 0.9,
        t_max=30.0,
        compute_lyapunov=True,
        compare_perturbation=True,
        perturbation=1e-9
    )
    
    print(f"\nInitial energy: {result.data['energy'][0]:.4f}")
    print(f"Final energy: {result.data['energy'][-1]:.4f}")
    print(f"Energy drift: {(result.data['energy'][-1] - result.data['energy'][0]):.2e}")
    
    if "lyapunov_exponent" in result.data:
        print(f"\nLyapunov exponent: λ = {result.data['lyapunov_exponent']:.4f} s⁻¹")
        print("(λ > 0 indicates chaos)")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

