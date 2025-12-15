"""
Lorenz Attractor: Strange Attractors and Deterministic Chaos
============================================================

Problem: Analyze the Lorenz system, the paradigmatic example of
strange attractors and sensitive dependence on initial conditions.

Physical Context:
The Lorenz equations arose from Edward Lorenz's simplified model of
atmospheric convection (1963). They exhibit the "butterfly effect" —
tiny differences in initial conditions lead to vastly different outcomes.

Difficulty: INTERMEDIATE
"""

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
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
class LorenzAttractor(PhysicsProblem):
    """
    Lorenz system analysis and visualization.
    
    The Lorenz equations:
    dx/dt = σ(y - x)
    dy/dt = x(ρ - z) - y
    dz/dt = xy - βz
    
    Standard parameters: σ = 10, ρ = 28, β = 8/3
    """
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="Lorenz Attractor: Strange Attractors and the Butterfly Effect",
            category=ProblemCategory.CLASSICAL_MECHANICS,
            secondary_tags=[
                "strange attractor",
                "Lorenz system",
                "butterfly effect",
                "chaos",
                "fractal dimension",
                "bifurcation"
            ],
            difficulty=DifficultyLevel.INTERMEDIATE,
            prerequisites=[
                "Dynamical systems",
                "Ordinary differential equations",
                "Basic nonlinear dynamics",
            ],
            references=[
                "Lorenz, E.N. - J. Atmos. Sci. 20, 130 (1963)",
                "Strogatz, S.H. - Nonlinear Dynamics and Chaos, Ch. 9",
                "Sparrow, C. - The Lorenz Equations: Bifurcations, Chaos, Strange Attractors",
            ],
            estimated_time=2.5
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  LORENZ ATTRACTOR: DETERMINISTIC CHAOS                                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
Edward Lorenz (1963) derived a simplified model of atmospheric convection:

    dx/dt = σ(y - x)        Prandtl number: σ = ν/κ (viscosity/diffusivity)
    dy/dt = x(ρ - z) - y    Rayleigh number: ρ ∝ temperature gradient
    dz/dt = xy - βz         Geometric factor: β = 4/(1 + a²)

Standard parameters: σ = 10, ρ = 28, β = 8/3

FIXED POINTS
────────────
• Origin (0, 0, 0): Unstable for ρ > 1
• C± = (±√(β(ρ-1)), ±√(β(ρ-1)), ρ-1): Unstable for ρ > 24.74...

For ρ = 28, all fixed points are unstable → trajectories wander forever
on the strange attractor.

STRANGE ATTRACTOR
─────────────────
The Lorenz attractor has remarkable properties:
• Fractal structure with non-integer dimension (~2.06)
• Zero volume (dissipative system)
• Dense orbit (ergodic)
• Sensitive dependence on initial conditions

LYAPUNOV EXPONENTS
──────────────────
The system has three Lyapunov exponents:
• λ₁ ≈ +0.9 (positive → chaos)
• λ₂ = 0 (tangent to flow)
• λ₃ ≈ -14.6 (negative → dissipation)

SPECIFIC TASKS
──────────────
1. Integrate and visualize the Lorenz attractor.

2. Demonstrate sensitive dependence:
   - Two trajectories differing by 10⁻¹⁰ initially
   - Track divergence over time

3. Compute Lyapunov exponents numerically.

4. Generate bifurcation diagram varying ρ:
   - Steady state (ρ < 1)
   - Fixed points (1 < ρ < 24.74)
   - Chaos (ρ > 24.74)

5. Estimate fractal dimension using box-counting.

DELIVERABLES
────────────
• 3D visualization of the attractor
• Butterfly effect demonstration
• Lyapunov spectrum
• Bifurcation diagram
"""
    
    def lorenz_equations(
        self,
        t: float,
        state: NDArray,
        sigma: float,
        rho: float,
        beta: float
    ) -> NDArray:
        """Lorenz equations of motion."""
        x, y, z = state
        return np.array([
            sigma * (y - x),
            x * (rho - z) - y,
            x * y - beta * z
        ])
    
    def fixed_points(
        self, sigma: float, rho: float, beta: float
    ) -> Dict[str, NDArray]:
        """Compute fixed points of the Lorenz system."""
        points = {"origin": np.array([0, 0, 0])}
        
        if rho > 1:
            c = np.sqrt(beta * (rho - 1))
            points["C+"] = np.array([c, c, rho - 1])
            points["C-"] = np.array([-c, -c, rho - 1])
        
        return points
    
    def integrate(
        self,
        initial_state: NDArray,
        t_span: Tuple[float, float],
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8/3,
        n_points: int = 10000
    ) -> Dict[str, NDArray]:
        """Integrate Lorenz equations."""
        t_eval = np.linspace(t_span[0], t_span[1], n_points)
        
        solution = solve_ivp(
            lambda t, y: self.lorenz_equations(t, y, sigma, rho, beta),
            t_span,
            initial_state,
            method='RK45',
            t_eval=t_eval,
            rtol=1e-10,
            atol=1e-12
        )
        
        return {
            "t": solution.t,
            "x": solution.y[0],
            "y": solution.y[1],
            "z": solution.y[2],
        }
    
    def compute_lyapunov_spectrum(
        self,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8/3,
        t_max: float = 100.0,
        dt: float = 0.01
    ) -> NDArray:
        """
        Compute all three Lyapunov exponents using QR decomposition.
        
        Integrates tangent space equations along with main trajectory.
        """
        def equations_with_tangent(t, state):
            """Extended equations including tangent vectors."""
            x, y, z = state[:3]
            # Reshape tangent vectors (3x3 matrix stored as 9 elements)
            Q = state[3:].reshape(3, 3)
            
            # Main equations
            dx = sigma * (y - x)
            dy = x * (rho - z) - y
            dz = x * y - beta * z
            
            # Jacobian
            J = np.array([
                [-sigma, sigma, 0],
                [rho - z, -1, -x],
                [y, x, -beta]
            ])
            
            # Tangent space evolution
            dQ = J @ Q
            
            return np.concatenate([[dx, dy, dz], dQ.flatten()])
        
        # Initial conditions: start on attractor + orthonormal tangent vectors
        x0 = np.array([1, 1, 1])
        Q0 = np.eye(3)
        state0 = np.concatenate([x0, Q0.flatten()])
        
        # Transient to settle on attractor
        transient = solve_ivp(
            equations_with_tangent, (0, 10), state0,
            method='RK45', rtol=1e-8
        )
        state = transient.y[:, -1]
        
        # Main integration with periodic reorthogonalization
        n_steps = int(t_max / dt)
        reorth_interval = 10
        
        lyapunov_sums = np.zeros(3)
        
        for step in range(n_steps):
            sol = solve_ivp(
                equations_with_tangent, (0, dt), state,
                method='RK45', rtol=1e-8
            )
            state = sol.y[:, -1]
            
            if step % reorth_interval == 0:
                # QR decomposition to reorthogonalize
                Q = state[3:].reshape(3, 3)
                Q_new, R = np.linalg.qr(Q)
                
                # Accumulate Lyapunov exponents
                lyapunov_sums += np.log(np.abs(np.diag(R)))
                
                # Update state with orthonormalized vectors
                state[3:] = Q_new.flatten()
        
        # Normalize by total time
        lyapunov_exponents = lyapunov_sums / t_max
        
        return np.sort(lyapunov_exponents)[::-1]
    
    def bifurcation_diagram(
        self,
        rho_range: NDArray,
        sigma: float = 10.0,
        beta: float = 8/3,
        t_transient: float = 50.0,
        t_sample: float = 50.0,
        n_samples: int = 500
    ) -> Dict[str, NDArray]:
        """
        Generate bifurcation diagram by sampling z-maxima vs ρ.
        """
        all_rho = []
        all_z_max = []
        
        for rho in rho_range:
            # Integrate with transient
            x0 = np.array([1, 1, 1])
            traj = self.integrate(x0, (0, t_transient + t_sample), sigma, rho, beta, 
                                 n_points=int((t_transient + t_sample) * 100))
            
            # Find z-maxima after transient
            z = traj["z"]
            t = traj["t"]
            
            mask = t > t_transient
            z_sample = z[mask]
            
            # Find local maxima
            maxima_idx = np.where(
                (z_sample[1:-1] > z_sample[:-2]) & 
                (z_sample[1:-1] > z_sample[2:])
            )[0] + 1
            
            z_maxima = z_sample[maxima_idx]
            
            # Store
            for z_max in z_maxima[-min(n_samples, len(z_maxima)):]:
                all_rho.append(rho)
                all_z_max.append(z_max)
        
        return {
            "rho": np.array(all_rho),
            "z_max": np.array(all_z_max),
        }
    
    def solve(
        self,
        initial_state: NDArray = None,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8/3,
        t_max: float = 50.0,
        n_points: int = 10000,
        compute_lyapunov: bool = True,
        compare_perturbation: bool = True,
        perturbation: float = 1e-10,
        **kwargs
    ) -> SolutionResult:
        """
        Solve and analyze Lorenz system.
        
        Args:
            initial_state: Initial [x, y, z], defaults to [1, 1, 1]
            sigma, rho, beta: Lorenz parameters
            t_max: Integration time
            compute_lyapunov: Whether to compute Lyapunov exponents
            compare_perturbation: Whether to demonstrate sensitive dependence
        """
        if initial_state is None:
            initial_state = np.array([1.0, 1.0, 1.0])
        
        # Main trajectory
        trajectory = self.integrate(
            initial_state, (0, t_max), sigma, rho, beta, n_points
        )
        
        result_data = {
            **trajectory,
            "sigma": sigma,
            "rho": rho,
            "beta": beta,
            "fixed_points": self.fixed_points(sigma, rho, beta),
        }
        
        # Sensitive dependence
        if compare_perturbation:
            perturbed_state = initial_state.copy()
            perturbed_state[0] += perturbation
            
            trajectory_perturbed = self.integrate(
                perturbed_state, (0, t_max), sigma, rho, beta, n_points
            )
            
            separation = np.sqrt(
                (trajectory["x"] - trajectory_perturbed["x"])**2 +
                (trajectory["y"] - trajectory_perturbed["y"])**2 +
                (trajectory["z"] - trajectory_perturbed["z"])**2
            )
            
            result_data["trajectory_perturbed"] = trajectory_perturbed
            result_data["separation"] = separation
            result_data["perturbation"] = perturbation
        
        # Lyapunov exponents
        if compute_lyapunov:
            lyapunov_exponents = self.compute_lyapunov_spectrum(
                sigma, rho, beta, t_max=100.0
            )
            result_data["lyapunov_exponents"] = lyapunov_exponents
        
        return SolutionResult(
            data=result_data,
            metadata={"sigma": sigma, "rho": rho, "beta": beta}
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize Lorenz attractor."""
        x = result.data["x"]
        y = result.data["y"]
        z = result.data["z"]
        t = result.data["t"]
        
        fig = plt.figure(figsize=(16, 12))
        
        # Plot 1: 3D attractor
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        ax1.plot(x, y, z, linewidth=0.5, alpha=0.8, color='steelblue')
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_zlabel('z')
        ax1.set_title('Lorenz Attractor', fontsize=14)
        
        # Mark fixed points
        fps = result.data["fixed_points"]
        colors = ['red', 'green', 'orange']
        for i, (name, point) in enumerate(fps.items()):
            ax1.scatter(*point, color=colors[i], s=100, marker='o', label=name)
        ax1.legend(fontsize=9)
        
        # Plot 2: x-z projection
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(x, z, linewidth=0.3, alpha=0.7, color='steelblue')
        ax2.set_xlabel('x', fontsize=12)
        ax2.set_ylabel('z', fontsize=12)
        ax2.set_title('x-z Projection (Butterfly)', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Time series
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.plot(t, x, linewidth=0.8, label='x')
        ax3.plot(t, y, linewidth=0.8, label='y')
        ax3.plot(t, z, linewidth=0.8, label='z')
        ax3.set_xlabel('Time', fontsize=12)
        ax3.set_ylabel('Value', fontsize=12)
        ax3.set_title('Time Series', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, min(20, t[-1]))
        
        # Plot 4: Sensitive dependence or Lyapunov
        ax4 = fig.add_subplot(2, 2, 4)
        
        if "separation" in result.data:
            separation = result.data["separation"]
            ax4.semilogy(t, separation, 'b-', linewidth=1)
            ax4.axhline(1, color='red', linestyle='--', alpha=0.5, 
                       label='Macroscopic separation')
            ax4.set_xlabel('Time', fontsize=12)
            ax4.set_ylabel('Trajectory Separation', fontsize=12)
            ax4.set_title('Butterfly Effect', fontsize=14)
            
            if "lyapunov_exponents" in result.data:
                lyaps = result.data["lyapunov_exponents"]
                text = f'λ₁ = {lyaps[0]:.3f}\nλ₂ = {lyaps[1]:.3f}\nλ₃ = {lyaps[2]:.3f}'
                ax4.text(0.95, 0.95, text, transform=ax4.transAxes, fontsize=11,
                        verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax4.legend()
        else:
            # Show z(t) highlighting chaotic oscillations
            ax4.plot(t, z, 'b-', linewidth=0.8)
            ax4.set_xlabel('Time', fontsize=12)
            ax4.set_ylabel('z', fontsize=12)
            ax4.set_title('z-coordinate Evolution', fontsize=14)
        
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of Lorenz attractor analysis."""
    problem = LorenzAttractor()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("LORENZ SYSTEM ANALYSIS")
    print("=" * 60)
    
    result = problem.solve(
        sigma=10.0,
        rho=28.0,
        beta=8/3,
        t_max=50.0,
        compute_lyapunov=True,
        compare_perturbation=True,
        perturbation=1e-10
    )
    
    print(f"\nParameters: σ = {result.data['sigma']}, ρ = {result.data['rho']}, "
          f"β = {result.data['beta']:.4f}")
    
    print("\nFixed points:")
    for name, point in result.data["fixed_points"].items():
        print(f"  {name}: ({point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f})")
    
    if "lyapunov_exponents" in result.data:
        lyaps = result.data["lyapunov_exponents"]
        print(f"\nLyapunov exponents:")
        print(f"  λ₁ = {lyaps[0]:.4f} (positive → chaos)")
        print(f"  λ₂ = {lyaps[1]:.4f} (zero → along flow)")
        print(f"  λ₃ = {lyaps[2]:.4f} (negative → dissipation)")
        print(f"\nKaplan-Yorke dimension: D_KY = 2 + λ₁/|λ₃| = {2 + lyaps[0]/abs(lyaps[2]):.4f}")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

