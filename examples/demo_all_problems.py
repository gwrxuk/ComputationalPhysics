#!/usr/bin/env python3
"""
Comprehensive Demonstration of Computational Physics Problems
=============================================================

This script demonstrates all implemented physics problems with
representative examples from each domain.

Run with: python examples/demo_all_problems.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from problems.quantum import (
    SchrodingerEquation1D,
    QuantumTunneling,
    HydrogenAtomRadial,
    DoubleWellPotential,
)
from problems.classical import (
    NBodyGravitation,
    DoublePendulum,
    LorenzAttractor,
)
from problems.statistical import IsingModel2D, LennardJonesMD
from problems.electrodynamics import FDTD1D, WaveEquation2D


def demo_quantum_mechanics():
    """Demonstrate quantum mechanics problems."""
    print("\n" + "=" * 70)
    print("QUANTUM MECHANICS DEMONSTRATIONS")
    print("=" * 70)
    
    # 1. Schrödinger Equation
    print("\n1. One-Dimensional Schrödinger Equation")
    print("-" * 50)
    
    schrodinger = SchrodingerEquation1D()
    result = schrodinger.solve(
        potential_type="harmonic",
        method="matrix",
        n_states=6
    )
    
    print("Harmonic Oscillator Eigenvalues (E_n = ℏω(n + 1/2)):")
    for n, (E_num, E_exact) in enumerate(zip(
        result.data["energies"], 
        result.analytical["energies"]
    )):
        print(f"  n={n}: E_numerical = {E_num:.6f}, E_exact = {E_exact:.6f}")
    
    # 2. Quantum Tunneling
    print("\n2. Quantum Tunneling Through Barrier")
    print("-" * 50)
    
    tunneling = QuantumTunneling()
    result_tunnel = tunneling.solve(
        barrier_type="single",
        analysis_type="spectrum",
        V0=5.0,
        barrier_width=2.0
    )
    
    E = result_tunnel.data["E"]
    T = result_tunnel.data["T"]
    print(f"Barrier height V₀ = 5.0")
    print(f"Transmission at E = 2.5 (below barrier): T = {T[np.argmin(np.abs(E-2.5))]:.4e}")
    print(f"Transmission at E = 7.5 (above barrier): T = {T[np.argmin(np.abs(E-7.5))]:.4f}")
    
    # 3. Double Well
    print("\n3. Double Well Tunneling Splitting")
    print("-" * 50)
    
    double_well = DoubleWellPotential()
    result_dw = double_well.solve(a=1.0, lmbda=2.0, compute_dynamics=False)
    
    print(f"Barrier height: {result_dw.data['barrier_height']:.4f}")
    print(f"Tunneling splitting Δ = E₁ - E₀ = {result_dw.data['delta_numerical']:.6f}")
    print(f"WKB prediction: {result_dw.data['delta_wkb']:.6f}")


def demo_classical_mechanics():
    """Demonstrate classical mechanics problems."""
    print("\n" + "=" * 70)
    print("CLASSICAL MECHANICS DEMONSTRATIONS")
    print("=" * 70)
    
    # 1. N-Body Problem
    print("\n1. N-Body Gravitational Dynamics (Kepler Problem)")
    print("-" * 50)
    
    nbody = NBodyGravitation()
    result_kepler = nbody.solve(
        system="kepler",
        dt=0.001,
        n_orbits=3,
        eccentricity=0.5
    )
    
    max_E_error = np.max(np.abs(result_kepler.data["energy_error"]))
    max_L_error = np.max(np.abs(result_kepler.data["angular_momentum_error"]))
    print(f"Integration: 3 orbits with dt = 0.001")
    print(f"Maximum energy error: {max_E_error:.2e}")
    print(f"Maximum angular momentum error: {max_L_error:.2e}")
    
    # 2. Double Pendulum
    print("\n2. Double Pendulum Chaos")
    print("-" * 50)
    
    pendulum = DoublePendulum()
    result_pend = pendulum.solve(
        theta1_init=np.pi * 0.8,
        theta2_init=np.pi * 0.8,
        t_max=20.0,
        compute_lyapunov=True
    )
    
    print(f"Initial angles: θ₁ = θ₂ = 0.8π (high energy, chaotic)")
    if "lyapunov_exponent" in result_pend.data:
        print(f"Lyapunov exponent λ = {result_pend.data['lyapunov_exponent']:.4f} s⁻¹")
        print("(λ > 0 indicates chaotic motion)")
    
    # 3. Lorenz Attractor
    print("\n3. Lorenz Attractor")
    print("-" * 50)
    
    lorenz = LorenzAttractor()
    result_lorenz = lorenz.solve(
        sigma=10.0, rho=28.0, beta=8/3,
        compute_lyapunov=True
    )
    
    if "lyapunov_exponents" in result_lorenz.data:
        lyaps = result_lorenz.data["lyapunov_exponents"]
        print(f"Lyapunov exponents: λ₁ = {lyaps[0]:.3f}, λ₂ = {lyaps[1]:.3f}, λ₃ = {lyaps[2]:.3f}")
        D_KY = 2 + lyaps[0] / abs(lyaps[2])
        print(f"Kaplan-Yorke dimension: D_KY = {D_KY:.3f}")


def demo_statistical_mechanics():
    """Demonstrate statistical mechanics problems."""
    print("\n" + "=" * 70)
    print("STATISTICAL MECHANICS DEMONSTRATIONS")
    print("=" * 70)
    
    # 1. Ising Model
    print("\n1. 2D Ising Model Phase Transition")
    print("-" * 50)
    
    ising = IsingModel2D()
    print(f"Exact critical temperature: Tc = {ising.TC_EXACT:.4f}")
    
    # Simulate at different temperatures
    for T, phase in [(1.5, "Ordered"), (2.27, "Critical"), (3.5, "Disordered")]:
        data = ising.simulate(L=16, T=T, n_sweeps=1000, n_equilibrate=500)
        m = np.mean(data["abs_magnetization"])
        print(f"  T = {T:.2f} ({phase}): ⟨|m|⟩ = {m:.4f}")
    
    # 2. Molecular Dynamics
    print("\n2. Lennard-Jones Molecular Dynamics")
    print("-" * 50)
    
    md = LennardJonesMD()
    result_md = md.solve(
        n_cells=2,
        density=0.8,
        temperature=1.0,
        n_steps=2000,
        ensemble="NVT"
    )
    
    print(f"System: {result_md.data['N']} particles, density = 0.8 σ⁻³")
    print(f"Average temperature: ⟨T⟩ = {np.mean(result_md.data['temperatures']):.4f} ε/kB")
    print(f"Average pressure: ⟨P⟩ = {np.mean(result_md.data['pressures']):.4f} ε/σ³")


def demo_electrodynamics():
    """Demonstrate electrodynamics problems."""
    print("\n" + "=" * 70)
    print("ELECTRODYNAMICS DEMONSTRATIONS")
    print("=" * 70)
    
    # 1. FDTD
    print("\n1. 1D FDTD: Reflection at Dielectric Interface")
    print("-" * 50)
    
    fdtd = FDTD1D()
    result_fdtd = fdtd.solve(
        n_cells=400,
        n_steps=600,
        dielectric_eps_r=4.0
    )
    
    if "fresnel_analytical" in result_fdtd.data:
        fresnel = result_fdtd.data["fresnel_analytical"]
        print(f"Dielectric: εr = 4.0 (n = 2)")
        print(f"Analytical Fresnel coefficients:")
        print(f"  Power reflection R = {fresnel['R']:.4f}")
        print(f"  Power transmission T = {fresnel['T']:.4f}")
    
    # 2. Wave Equation
    print("\n2. 2D Wave Equation: Double Slit Interference")
    print("-" * 50)
    
    wave = WaveEquation2D()
    result_wave = wave.solve(
        scenario="double_slit",
        nx=200,
        ny=150,
        n_steps=400,
        frequency=0.08
    )
    
    print(f"Grid: {result_wave.data['nx']} × {result_wave.data['ny']}")
    print(f"Slit separation: {result_wave.data.get('slit_separation', 'N/A')} cells")
    print(f"Slit width: {result_wave.data.get('slit_width', 'N/A')} cells")


def main():
    """Run all demonstrations."""
    print("╔" + "═" * 68 + "╗")
    print("║" + " COMPUTATIONAL PHYSICS PROBLEMS DEMONSTRATION ".center(68) + "║")
    print("║" + " Research-Grade Problems with Python Solutions ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    demo_quantum_mechanics()
    demo_classical_mechanics()
    demo_statistical_mechanics()
    demo_electrodynamics()
    
    print("\n" + "=" * 70)
    print("ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print("\nTo generate visualizations, run individual problem scripts or use:")
    print("  problem.visualize(result)")
    print("\nFor full problem statements, use:")
    print("  print(problem.problem_statement())")


if __name__ == "__main__":
    main()

