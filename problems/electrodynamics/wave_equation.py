"""
2D Wave Equation: Propagation and Interference
==============================================

Problem: Solve the 2D wave equation numerically, demonstrating
wave phenomena including interference, diffraction, and reflection.

Physical Context:
The wave equation ∂²u/∂t² = c²∇²u describes many physical systems:
- Electromagnetic waves
- Acoustic waves
- Surface waves
- Vibrating membranes

Difficulty: INTERMEDIATE
"""

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib import animation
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
class WaveEquation2D(PhysicsProblem):
    """
    2D wave equation solver with various boundary conditions
    and source configurations.
    
    Features:
    - Finite difference time-domain method
    - Dirichlet and Neumann boundaries
    - Point and distributed sources
    - Multiple slit diffraction
    """
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="2D Wave Equation: Propagation, Interference, and Diffraction",
            category=ProblemCategory.ELECTRODYNAMICS,
            secondary_tags=[
                "wave equation",
                "interference",
                "diffraction",
                "Huygens principle",
                "finite differences",
                "boundary conditions"
            ],
            difficulty=DifficultyLevel.INTERMEDIATE,
            prerequisites=[
                "Wave mechanics",
                "Partial differential equations",
                "Finite difference methods",
            ],
            references=[
                "Hecht, E. - Optics, Ch. 9-10",
                "Press et al. - Numerical Recipes, Ch. 19",
                "Griffiths, D.J. - Introduction to Electrodynamics, Ch. 9",
            ],
            estimated_time=3.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  2D WAVE EQUATION: INTERFERENCE AND DIFFRACTION                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
The scalar wave equation in 2D:

    ∂²u     ⎛ ∂²u   ∂²u ⎞
    ─── = c²⎜ ─── + ─── ⎟
    ∂t²     ⎝ ∂x²   ∂y² ⎠

where u(x,y,t) is the wave amplitude and c is the wave speed.

NUMERICAL METHOD
────────────────
Explicit finite difference scheme:

    u^(n+1)_{i,j} = 2u^n_{i,j} - u^(n-1)_{i,j} 
                   + S²(u^n_{i+1,j} + u^n_{i-1,j} + u^n_{i,j+1} + u^n_{i,j-1} - 4u^n_{i,j})

where S = c·dt/dx is the Courant number.

STABILITY: Requires S ≤ 1/√2 ≈ 0.707 in 2D.

BOUNDARY CONDITIONS
───────────────────
• Dirichlet (fixed): u = 0 (reflecting boundary)
• Neumann (free): ∂u/∂n = 0 (open boundary)
• Absorbing: First-order Mur or PML

WAVE PHENOMENA
──────────────
1. INTERFERENCE (Two-source):
   - Constructive: path difference = nλ
   - Destructive: path difference = (n + 1/2)λ

2. DIFFRACTION (Single slit):
   - Fraunhofer pattern: I(θ) ∝ sinc²(πa·sinθ/λ)
   
3. DOUBLE SLIT:
   - Combined interference and diffraction
   - I(θ) ∝ cos²(πd·sinθ/λ) · sinc²(πa·sinθ/λ)

SPECIFIC TASKS
──────────────
1. Implement 2D wave equation solver.

2. Simulate point source creating circular waves.

3. Two-source interference pattern.

4. Single slit diffraction (verify Fraunhofer pattern).

5. Double slit interference.

6. Reflection from boundaries.

DELIVERABLES
────────────
• Wave propagation animations
• Interference patterns
• Diffraction intensity profiles
• Comparison with analytical predictions
"""
    
    def initialize_fields(
        self, nx: int, ny: int
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """Initialize current, previous, and next field arrays."""
        u_current = np.zeros((ny, nx))
        u_previous = np.zeros((ny, nx))
        u_next = np.zeros((ny, nx))
        return u_current, u_previous, u_next
    
    def gaussian_source(
        self, t: float, t0: float, tau: float, frequency: float = None
    ) -> float:
        """Gaussian pulse, optionally modulated."""
        envelope = np.exp(-((t - t0) / tau) ** 2)
        if frequency is not None:
            return envelope * np.sin(2 * np.pi * frequency * t)
        return envelope
    
    def sine_source(self, t: float, frequency: float) -> float:
        """Continuous sinusoidal source."""
        return np.sin(2 * np.pi * frequency * t)
    
    def update_wave(
        self,
        u_current: NDArray,
        u_previous: NDArray,
        courant: float,
        boundary_mask: NDArray = None
    ) -> NDArray:
        """
        Update wave field using explicit finite differences.
        
        Central difference in time and space (CTCS scheme).
        """
        S2 = courant ** 2
        ny, nx = u_current.shape
        
        # Laplacian using 5-point stencil
        laplacian = (
            np.roll(u_current, 1, axis=0) +  # up
            np.roll(u_current, -1, axis=0) + # down
            np.roll(u_current, 1, axis=1) +  # left
            np.roll(u_current, -1, axis=1) - # right
            4 * u_current
        )
        
        # Time stepping
        u_next = 2 * u_current - u_previous + S2 * laplacian
        
        # Apply boundary mask (obstacles)
        if boundary_mask is not None:
            u_next[boundary_mask] = 0
        
        # Dirichlet boundary conditions (edges)
        u_next[0, :] = 0
        u_next[-1, :] = 0
        u_next[:, 0] = 0
        u_next[:, -1] = 0
        
        return u_next
    
    def create_slit_mask(
        self,
        nx: int,
        ny: int,
        slit_x: int,
        slit_width: int,
        slit_y_center: int = None,
        n_slits: int = 1,
        slit_separation: int = None
    ) -> NDArray:
        """Create barrier with slits for diffraction studies."""
        mask = np.zeros((ny, nx), dtype=bool)
        
        if slit_y_center is None:
            slit_y_center = ny // 2
        
        # Create barrier at slit_x
        mask[:, slit_x-2:slit_x+2] = True
        
        # Create slit opening(s)
        if n_slits == 1:
            y_start = slit_y_center - slit_width // 2
            y_end = slit_y_center + slit_width // 2
            mask[y_start:y_end, slit_x-2:slit_x+2] = False
        
        elif n_slits == 2:
            if slit_separation is None:
                slit_separation = 3 * slit_width
            
            # Upper slit
            y1_center = slit_y_center - slit_separation // 2
            mask[y1_center - slit_width//2:y1_center + slit_width//2, slit_x-2:slit_x+2] = False
            
            # Lower slit
            y2_center = slit_y_center + slit_separation // 2
            mask[y2_center - slit_width//2:y2_center + slit_width//2, slit_x-2:slit_x+2] = False
        
        return mask
    
    def simulate(
        self,
        nx: int = 200,
        ny: int = 200,
        n_steps: int = 500,
        courant: float = 0.5,
        source_type: str = "point",
        source_positions: list = None,
        frequency: float = 0.05,
        pulse_width: float = 20.0,
        slit_config: Dict = None
    ) -> Dict[str, NDArray]:
        """
        Run 2D wave simulation.
        
        Args:
            nx, ny: Grid dimensions
            n_steps: Time steps
            courant: Courant number (≤ 1/√2 for stability)
            source_type: "point", "line", "pulse"
            source_positions: List of (x, y) source locations
            frequency: Source frequency
            slit_config: Configuration for slits/barriers
        """
        # Initialize
        u_current, u_previous, u_next = self.initialize_fields(nx, ny)
        
        # Default source position
        if source_positions is None:
            source_positions = [(nx // 4, ny // 2)]
        
        # Create barrier mask
        boundary_mask = None
        if slit_config is not None:
            boundary_mask = self.create_slit_mask(
                nx, ny,
                slit_config.get("x", nx // 2),
                slit_config.get("width", 10),
                slit_config.get("y_center", ny // 2),
                slit_config.get("n_slits", 1),
                slit_config.get("separation", 30)
            )
        
        # Storage
        store_interval = max(1, n_steps // 100)
        n_stored = n_steps // store_interval + 1
        u_history = np.zeros((n_stored, ny, nx))
        times = np.zeros(n_stored)
        
        t0 = pulse_width * 3
        store_idx = 0
        
        for step in range(n_steps):
            # Update wave
            u_next = self.update_wave(u_current, u_previous, courant, boundary_mask)
            
            # Add source
            t = step
            if source_type == "pulse":
                source_val = self.gaussian_source(t, t0, pulse_width)
            else:
                source_val = self.sine_source(t, frequency)
            
            for sx, sy in source_positions:
                u_next[sy, sx] += source_val
            
            # Cycle arrays
            u_previous = u_current.copy()
            u_current = u_next.copy()
            
            # Store
            if step % store_interval == 0:
                u_history[store_idx] = u_current
                times[store_idx] = step
                store_idx += 1
        
        return {
            "u_history": u_history[:store_idx],
            "times": times[:store_idx],
            "nx": nx,
            "ny": ny,
            "boundary_mask": boundary_mask,
            "source_positions": source_positions,
        }
    
    def compute_intensity_profile(
        self,
        u_history: NDArray,
        x_slice: int
    ) -> NDArray:
        """Compute time-averaged intensity at a given x position."""
        # Use late-time data
        n_times = u_history.shape[0]
        late_data = u_history[n_times//2:]
        
        # Intensity ~ u² averaged over time
        intensity = np.mean(late_data[:, :, x_slice]**2, axis=0)
        
        return intensity
    
    def solve(
        self,
        scenario: str = "point_source",
        nx: int = 200,
        ny: int = 200,
        n_steps: int = 500,
        frequency: float = 0.05,
        slit_width: int = 15,
        slit_separation: int = 40,
        **kwargs
    ) -> SolutionResult:
        """
        Solve wave equation for various scenarios.
        
        Args:
            scenario: "point_source", "two_source", "single_slit", "double_slit"
            nx, ny: Grid dimensions
            n_steps: Simulation steps
            frequency: Wave frequency
            slit_width: Width of slit openings
            slit_separation: Distance between slits (for double slit)
        """
        if scenario == "point_source":
            results = self.simulate(
                nx, ny, n_steps,
                source_type="sine",
                source_positions=[(nx // 4, ny // 2)],
                frequency=frequency
            )
        
        elif scenario == "two_source":
            # Two coherent sources
            sep = ny // 4
            results = self.simulate(
                nx, ny, n_steps,
                source_type="sine",
                source_positions=[
                    (nx // 4, ny // 2 - sep // 2),
                    (nx // 4, ny // 2 + sep // 2)
                ],
                frequency=frequency
            )
            results["source_separation"] = sep
        
        elif scenario == "single_slit":
            results = self.simulate(
                nx, ny, n_steps,
                source_type="sine",
                source_positions=[(nx // 4, ny // 2)],
                frequency=frequency,
                slit_config={
                    "x": nx // 2,
                    "width": slit_width,
                    "n_slits": 1
                }
            )
            results["slit_width"] = slit_width
        
        elif scenario == "double_slit":
            results = self.simulate(
                nx, ny, n_steps,
                source_type="sine",
                source_positions=[(nx // 4, ny // 2)],
                frequency=frequency,
                slit_config={
                    "x": nx // 2,
                    "width": slit_width,
                    "n_slits": 2,
                    "separation": slit_separation
                }
            )
            results["slit_width"] = slit_width
            results["slit_separation"] = slit_separation
        
        else:
            raise ValueError(f"Unknown scenario: {scenario}")
        
        results["scenario"] = scenario
        results["frequency"] = frequency
        
        return SolutionResult(
            data=results,
            metadata={"scenario": scenario, "frequency": frequency}
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize wave simulation results."""
        u_history = result.data["u_history"]
        nx = result.data["nx"]
        ny = result.data["ny"]
        scenario = result.data["scenario"]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Color normalization
        vmax = np.max(np.abs(u_history)) * 0.8
        
        # Plot 1: Early time snapshot
        ax1 = axes[0, 0]
        n_times = len(u_history)
        im1 = ax1.imshow(u_history[n_times//4], cmap='RdBu_r',
                        vmin=-vmax, vmax=vmax, origin='lower')
        
        if result.data["boundary_mask"] is not None:
            mask = result.data["boundary_mask"]
            ax1.contour(mask, levels=[0.5], colors='black', linewidths=2)
        
        ax1.set_xlabel('x', fontsize=12)
        ax1.set_ylabel('y', fontsize=12)
        ax1.set_title('Wave Field (Early)', fontsize=14)
        plt.colorbar(im1, ax=ax1)
        
        # Plot 2: Late time snapshot
        ax2 = axes[0, 1]
        im2 = ax2.imshow(u_history[-1], cmap='RdBu_r',
                        vmin=-vmax, vmax=vmax, origin='lower')
        
        if result.data["boundary_mask"] is not None:
            ax2.contour(result.data["boundary_mask"], levels=[0.5], 
                       colors='black', linewidths=2)
        
        ax2.set_xlabel('x', fontsize=12)
        ax2.set_ylabel('y', fontsize=12)
        ax2.set_title('Wave Field (Late)', fontsize=14)
        plt.colorbar(im2, ax=ax2)
        
        # Plot 3: Time-averaged intensity
        ax3 = axes[1, 0]
        intensity = np.mean(u_history[n_times//2:]**2, axis=0)
        im3 = ax3.imshow(intensity, cmap='hot', origin='lower')
        ax3.set_xlabel('x', fontsize=12)
        ax3.set_ylabel('y', fontsize=12)
        ax3.set_title('Time-Averaged Intensity', fontsize=14)
        plt.colorbar(im3, ax=ax3)
        
        # Plot 4: Intensity profile (for slit scenarios)
        ax4 = axes[1, 1]
        
        # Take intensity profile at 3/4 of the way across
        x_profile = 3 * nx // 4
        I_profile = self.compute_intensity_profile(u_history, x_profile)
        y = np.arange(ny)
        
        ax4.plot(y, I_profile / np.max(I_profile), 'b-', linewidth=2)
        ax4.set_xlabel('y position', fontsize=12)
        ax4.set_ylabel('Normalized Intensity', fontsize=12)
        ax4.set_title(f'Intensity Profile at x = {x_profile}', fontsize=14)
        ax4.grid(True, alpha=0.3)
        
        # Add scenario info
        fig.suptitle(f'2D Wave Equation: {scenario.replace("_", " ").title()}',
                    fontsize=16, y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of 2D wave equation solver."""
    problem = WaveEquation2D()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("2D WAVE EQUATION SIMULATION")
    print("=" * 60)
    
    # Double slit demonstration
    print("\nSimulating double slit interference...")
    result = problem.solve(
        scenario="double_slit",
        nx=300,
        ny=200,
        n_steps=600,
        frequency=0.08,
        slit_width=10,
        slit_separation=40
    )
    
    print(f"\nGrid: {result.data['nx']} × {result.data['ny']}")
    print(f"Time steps: {len(result.data['times'])}")
    print(f"Frequency: {result.data['frequency']}")
    
    if "slit_separation" in result.data:
        print(f"Slit separation: {result.data['slit_separation']} cells")
        print(f"Slit width: {result.data['slit_width']} cells")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

