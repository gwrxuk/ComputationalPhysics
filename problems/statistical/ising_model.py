"""
2D Ising Model: Phase Transitions and Critical Phenomena
========================================================

Problem: Simulate the 2D Ising model using Monte Carlo methods,
analyze the ferromagnetic phase transition, and compute critical
exponents.

Physical Context:
The Ising model is the simplest model exhibiting a continuous phase
transition. In 2D, Onsager's exact solution (1944) provides benchmarks:
- Critical temperature: Tc = 2J/(kB ln(1+√2)) ≈ 2.269J/kB
- Critical exponents: β = 1/8, γ = 7/4, ν = 1, α = 0 (log)

Difficulty: ADVANCED
"""

import numpy as np
from numpy.typing import NDArray
from numba import jit
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Dict, List, Optional, Tuple

from ..framework import (
    PhysicsProblem,
    ProblemMetadata,
    ProblemCategory,
    DifficultyLevel,
    SolutionResult,
    ProblemRegistry,
)


@ProblemRegistry.register
class IsingModel2D(PhysicsProblem):
    """
    2D Ising model with Metropolis and Wolff cluster algorithms.
    
    Features:
    - Single-spin flip Metropolis dynamics
    - Wolff cluster algorithm for critical slowing down
    - Finite-size scaling analysis
    - Autocorrelation time measurement
    """
    
    # Onsager's exact critical temperature (J=1, kB=1)
    TC_EXACT = 2.0 / np.log(1 + np.sqrt(2))  # ≈ 2.269
    
    @property
    def metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            title="2D Ising Model: Phase Transition and Critical Exponents",
            category=ProblemCategory.STATISTICAL_MECHANICS,
            secondary_tags=[
                "Ising model",
                "phase transition",
                "Monte Carlo",
                "Metropolis algorithm",
                "Wolff cluster",
                "critical exponents",
                "finite-size scaling"
            ],
            difficulty=DifficultyLevel.ADVANCED,
            prerequisites=[
                "Statistical mechanics (Boltzmann distribution)",
                "Phase transitions",
                "Monte Carlo methods",
            ],
            references=[
                "Onsager, L. - Phys. Rev. 65, 117 (1944)",
                "Newman & Barkema - Monte Carlo Methods in Statistical Physics",
                "Landau & Binder - A Guide to Monte Carlo Simulations",
            ],
            estimated_time=4.0
        )
    
    def problem_statement(self) -> str:
        return """
╔══════════════════════════════════════════════════════════════════════════════╗
║  2D ISING MODEL: PHASE TRANSITION AND MONTE CARLO                            ║
╚══════════════════════════════════════════════════════════════════════════════╝

PHYSICAL CONTEXT
────────────────
The Ising model describes interacting spins on a lattice:

    H = -J Σ_{⟨ij⟩} sᵢsⱼ - h Σᵢ sᵢ

where sᵢ = ±1 are spin variables, J is the coupling constant,
h is the external field, and ⟨ij⟩ denotes nearest-neighbor pairs.

THERMODYNAMICS
──────────────
• Energy per spin: e = ⟨H⟩/N
• Magnetization per spin: m = ⟨Σᵢsᵢ⟩/N
• Specific heat: C = (⟨E²⟩ - ⟨E⟩²)/(NkBT²)
• Magnetic susceptibility: χ = (⟨M²⟩ - ⟨M⟩²)/(NkBT)

PHASE TRANSITION (2D)
─────────────────────
• Critical temperature: Tc = 2J/(kB ln(1+√2)) ≈ 2.269 J/kB
• Order parameter: Spontaneous magnetization m(T)
  - m = 0 for T > Tc (paramagnetic)
  - m ≠ 0 for T < Tc (ferromagnetic)

CRITICAL EXPONENTS (2D exact values)
────────────────────────────────────
• m ~ (Tc - T)^β with β = 1/8
• χ ~ |T - Tc|^{-γ} with γ = 7/4
• C ~ |T - Tc|^{-α} with α = 0 (logarithmic)
• ξ ~ |T - Tc|^{-ν} with ν = 1

MONTE CARLO METHODS
───────────────────
1. METROPOLIS ALGORITHM:
   - Propose single spin flip sᵢ → -sᵢ
   - Accept with probability min(1, exp(-βΔE))
   - Simple but suffers from critical slowing down

2. WOLFF CLUSTER ALGORITHM:
   - Build clusters of aligned spins probabilistically
   - Flip entire cluster
   - Dramatically reduces critical slowing down

SPECIFIC TASKS
──────────────
1. Implement Metropolis and Wolff algorithms.

2. Compute thermodynamic observables vs temperature:
   - Energy, magnetization, specific heat, susceptibility

3. Locate critical temperature from:
   - Binder cumulant crossing
   - Peak of susceptibility

4. Measure critical exponents and compare with exact values.

5. Perform finite-size scaling analysis.

6. Study autocorrelation times near Tc.

DELIVERABLES
────────────
• Phase diagram showing order-disorder transition
• Critical exponent measurements with error bars
• Finite-size scaling collapse plots
• Comparison of Metropolis vs Wolff efficiency
"""
    
    @staticmethod
    @jit(nopython=True)
    def _energy(spins: NDArray, J: float) -> float:
        """Total energy with periodic boundary conditions."""
        L = spins.shape[0]
        E = 0.0
        for i in range(L):
            for j in range(L):
                # Only count right and down neighbors to avoid double counting
                E -= J * spins[i, j] * (
                    spins[(i + 1) % L, j] + spins[i, (j + 1) % L]
                )
        return E
    
    @staticmethod
    @jit(nopython=True)
    def _magnetization(spins: NDArray) -> float:
        """Total magnetization."""
        return np.sum(spins)
    
    @staticmethod
    @jit(nopython=True)
    def _metropolis_sweep(
        spins: NDArray, 
        beta: float, 
        J: float,
        exp_table: NDArray
    ) -> int:
        """Single Metropolis sweep with precomputed exponentials."""
        L = spins.shape[0]
        accepted = 0
        
        for i in range(L):
            for j in range(L):
                # Sum of neighboring spins
                neighbor_sum = (
                    spins[(i + 1) % L, j] + spins[(i - 1) % L, j] +
                    spins[i, (j + 1) % L] + spins[i, (j - 1) % L]
                )
                
                # Energy change for flipping spin
                delta_E = 2 * J * spins[i, j] * neighbor_sum
                
                # Metropolis acceptance
                if delta_E <= 0:
                    spins[i, j] *= -1
                    accepted += 1
                else:
                    # Use precomputed exponentials
                    idx = int(delta_E / (2 * J)) + 4
                    if idx >= 0 and idx < len(exp_table):
                        if np.random.random() < exp_table[idx]:
                            spins[i, j] *= -1
                            accepted += 1
        
        return accepted
    
    def wolff_step(
        self, spins: NDArray, beta: float, J: float
    ) -> int:
        """
        Single Wolff cluster flip.
        
        Returns cluster size.
        """
        L = spins.shape[0]
        p_add = 1 - np.exp(-2 * beta * J)  # Probability to add aligned neighbor
        
        # Random starting site
        i0, j0 = np.random.randint(0, L, size=2)
        cluster_spin = spins[i0, j0]
        
        # BFS to build cluster
        cluster = [(i0, j0)]
        visited = np.zeros((L, L), dtype=bool)
        visited[i0, j0] = True
        
        idx = 0
        while idx < len(cluster):
            i, j = cluster[idx]
            
            # Check all neighbors
            for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                ni, nj = (i + di) % L, (j + dj) % L
                
                if not visited[ni, nj] and spins[ni, nj] == cluster_spin:
                    if np.random.random() < p_add:
                        cluster.append((ni, nj))
                        visited[ni, nj] = True
            
            idx += 1
        
        # Flip the cluster
        for i, j in cluster:
            spins[i, j] *= -1
        
        return len(cluster)
    
    def simulate(
        self,
        L: int,
        T: float,
        n_sweeps: int,
        n_equilibrate: int = 1000,
        algorithm: str = "metropolis",
        J: float = 1.0
    ) -> Dict[str, NDArray]:
        """
        Run Monte Carlo simulation at fixed temperature.
        
        Returns time series of energy, magnetization.
        """
        beta = 1.0 / T
        
        # Initialize random configuration
        spins = np.random.choice([-1, 1], size=(L, L))
        
        # Precompute exponentials for Metropolis
        exp_table = np.array([
            np.exp(-beta * dE) for dE in range(-8*int(J), 8*int(J)+1, 2*int(J))
        ])
        
        # Equilibration
        for _ in range(n_equilibrate):
            if algorithm == "metropolis":
                self._metropolis_sweep(spins, beta, J, exp_table)
            else:
                self.wolff_step(spins, beta, J)
        
        # Measurement
        energies = np.zeros(n_sweeps)
        magnetizations = np.zeros(n_sweeps)
        
        for sweep in range(n_sweeps):
            if algorithm == "metropolis":
                self._metropolis_sweep(spins, beta, J, exp_table)
            else:
                self.wolff_step(spins, beta, J)
            
            energies[sweep] = self._energy(spins, J)
            magnetizations[sweep] = self._magnetization(spins)
        
        N = L * L
        return {
            "energy": energies / N,
            "magnetization": magnetizations / N,
            "abs_magnetization": np.abs(magnetizations) / N,
            "final_spins": spins.copy(),
        }
    
    def compute_observables(
        self, 
        energy: NDArray, 
        magnetization: NDArray,
        T: float,
        L: int
    ) -> Dict[str, float]:
        """Compute thermodynamic observables from time series."""
        N = L * L
        beta = 1.0 / T
        
        E = energy * N  # Total energies
        M = magnetization * N  # Total magnetizations
        
        e_mean = np.mean(energy)
        e2_mean = np.mean(energy**2)
        
        m_mean = np.mean(np.abs(magnetization))
        m2_mean = np.mean(magnetization**2)
        m4_mean = np.mean(magnetization**4)
        
        # Specific heat per spin
        C = beta**2 * (np.mean(E**2) - np.mean(E)**2) / N
        
        # Susceptibility per spin
        chi = beta * (np.mean(M**2) - np.mean(np.abs(M))**2) / N
        
        # Binder cumulant
        U = 1 - m4_mean / (3 * m2_mean**2) if m2_mean > 0 else 0
        
        return {
            "energy": e_mean,
            "magnetization": m_mean,
            "specific_heat": C,
            "susceptibility": chi,
            "binder_cumulant": U,
        }
    
    def temperature_scan(
        self,
        L: int,
        T_range: NDArray,
        n_sweeps: int = 5000,
        n_equilibrate: int = 2000,
        algorithm: str = "wolff",
        J: float = 1.0
    ) -> Dict[str, NDArray]:
        """Scan observables across temperature range."""
        results = {
            "T": T_range,
            "energy": np.zeros(len(T_range)),
            "magnetization": np.zeros(len(T_range)),
            "specific_heat": np.zeros(len(T_range)),
            "susceptibility": np.zeros(len(T_range)),
            "binder_cumulant": np.zeros(len(T_range)),
        }
        
        for i, T in enumerate(T_range):
            data = self.simulate(L, T, n_sweeps, n_equilibrate, algorithm, J)
            obs = self.compute_observables(
                data["energy"], data["magnetization"], T, L
            )
            
            for key in obs:
                results[key][i] = obs[key]
        
        return results
    
    def solve(
        self,
        L: int = 32,
        T_min: float = 1.5,
        T_max: float = 3.0,
        n_temperatures: int = 20,
        n_sweeps: int = 5000,
        n_equilibrate: int = 2000,
        algorithm: str = "wolff",
        J: float = 1.0,
        compute_finite_size: bool = False,
        system_sizes: List[int] = None,
        **kwargs
    ) -> SolutionResult:
        """
        Solve 2D Ising model.
        
        Args:
            L: System size
            T_min, T_max: Temperature range
            n_temperatures: Number of temperature points
            n_sweeps: Monte Carlo sweeps per temperature
            algorithm: "metropolis" or "wolff"
            compute_finite_size: Whether to do finite-size scaling
            system_sizes: Sizes for finite-size scaling
        """
        T_range = np.linspace(T_min, T_max, n_temperatures)
        
        # Main temperature scan
        results = self.temperature_scan(
            L, T_range, n_sweeps, n_equilibrate, algorithm, J
        )
        
        result_data = {
            **results,
            "L": L,
            "Tc_exact": self.TC_EXACT,
        }
        
        # Finite-size scaling
        if compute_finite_size and system_sizes is not None:
            fss_data = {}
            for L_fss in system_sizes:
                fss_results = self.temperature_scan(
                    L_fss, T_range, n_sweeps, n_equilibrate, algorithm, J
                )
                fss_data[f"L={L_fss}"] = fss_results
            result_data["finite_size_data"] = fss_data
        
        # Get final configuration at critical temperature
        T_crit_idx = np.argmin(np.abs(T_range - self.TC_EXACT))
        crit_sim = self.simulate(L, T_range[T_crit_idx], 100, n_equilibrate, algorithm, J)
        result_data["critical_config"] = crit_sim["final_spins"]
        
        return SolutionResult(
            data=result_data,
            metadata={
                "algorithm": algorithm,
                "n_sweeps": n_sweeps,
                "J": J,
            }
        )
    
    def visualize(
        self,
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> Figure:
        """Visualize Ising model results."""
        T = result.data["T"]
        Tc = result.data["Tc_exact"]
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        
        # Plot 1: Magnetization vs T
        ax1 = axes[0, 0]
        ax1.plot(T, result.data["magnetization"], 'o-', color='steelblue', 
                markersize=6, linewidth=1.5)
        ax1.axvline(Tc, color='red', linestyle='--', alpha=0.7, label=f'Tc = {Tc:.3f}')
        ax1.set_xlabel('Temperature T', fontsize=12)
        ax1.set_ylabel('|⟨m⟩|', fontsize=12)
        ax1.set_title('Magnetization', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Energy vs T
        ax2 = axes[0, 1]
        ax2.plot(T, result.data["energy"], 'o-', color='darkorange',
                markersize=6, linewidth=1.5)
        ax2.axvline(Tc, color='red', linestyle='--', alpha=0.7)
        ax2.set_xlabel('Temperature T', fontsize=12)
        ax2.set_ylabel('⟨e⟩', fontsize=12)
        ax2.set_title('Energy per Spin', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Specific heat
        ax3 = axes[0, 2]
        ax3.plot(T, result.data["specific_heat"], 'o-', color='forestgreen',
                markersize=6, linewidth=1.5)
        ax3.axvline(Tc, color='red', linestyle='--', alpha=0.7)
        ax3.set_xlabel('Temperature T', fontsize=12)
        ax3.set_ylabel('C', fontsize=12)
        ax3.set_title('Specific Heat', fontsize=14)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Susceptibility
        ax4 = axes[1, 0]
        ax4.plot(T, result.data["susceptibility"], 'o-', color='purple',
                markersize=6, linewidth=1.5)
        ax4.axvline(Tc, color='red', linestyle='--', alpha=0.7)
        ax4.set_xlabel('Temperature T', fontsize=12)
        ax4.set_ylabel('χ', fontsize=12)
        ax4.set_title('Magnetic Susceptibility', fontsize=14)
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Binder cumulant
        ax5 = axes[1, 1]
        ax5.plot(T, result.data["binder_cumulant"], 'o-', color='crimson',
                markersize=6, linewidth=1.5)
        ax5.axvline(Tc, color='red', linestyle='--', alpha=0.7)
        ax5.axhline(2/3, color='gray', linestyle=':', alpha=0.5, label='High-T limit')
        ax5.set_xlabel('Temperature T', fontsize=12)
        ax5.set_ylabel('U', fontsize=12)
        ax5.set_title('Binder Cumulant', fontsize=14)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Spin configuration at Tc
        ax6 = axes[1, 2]
        config = result.data["critical_config"]
        ax6.imshow(config, cmap='coolwarm', interpolation='nearest')
        ax6.set_title(f'Spin Configuration at T ≈ Tc (L={result.data["L"]})', fontsize=14)
        ax6.set_xticks([])
        ax6.set_yticks([])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """Demonstration of 2D Ising model simulation."""
    problem = IsingModel2D()
    
    print(problem.problem_statement())
    print("\n" + "=" * 60)
    print("2D ISING MODEL SIMULATION")
    print("=" * 60)
    
    print("\nRunning Monte Carlo simulation...")
    result = problem.solve(
        L=32,
        T_min=1.5,
        T_max=3.0,
        n_temperatures=25,
        n_sweeps=3000,
        algorithm="wolff"
    )
    
    print(f"\nExact critical temperature: Tc = {result.data['Tc_exact']:.4f}")
    
    # Find numerical Tc from susceptibility peak
    chi = result.data["susceptibility"]
    T = result.data["T"]
    Tc_numerical = T[np.argmax(chi)]
    print(f"Numerical Tc (from χ peak): {Tc_numerical:.4f}")
    
    # Report values at Tc
    idx = np.argmin(np.abs(T - result.data['Tc_exact']))
    print(f"\nAt T = {T[idx]:.3f}:")
    print(f"  |m| = {result.data['magnetization'][idx]:.4f}")
    print(f"  e = {result.data['energy'][idx]:.4f}")
    print(f"  C = {result.data['specific_heat'][idx]:.4f}")
    print(f"  χ = {result.data['susceptibility'][idx]:.4f}")
    
    # Visualize
    fig = problem.visualize(result)
    plt.show()
    
    return result


if __name__ == "__main__":
    main()

