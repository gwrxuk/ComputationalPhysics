"""
Tests for Quantum Mechanics Problems
====================================
"""

import numpy as np
import pytest

from problems.quantum import (
    SchrodingerEquation1D,
    QuantumTunneling,
    HydrogenAtomRadial,
    DoubleWellPotential,
)


class TestSchrodingerEquation1D:
    """Test suite for 1D Schrödinger equation solver."""
    
    @pytest.fixture
    def solver(self):
        return SchrodingerEquation1D()
    
    def test_harmonic_oscillator_energies(self, solver):
        """Test that harmonic oscillator energies match analytical values."""
        result = solver.solve(
            potential_type="harmonic",
            method="matrix",
            n_points=500,
            n_states=5,
            omega=1.0
        )
        
        # Analytical: E_n = ℏω(n + 1/2)
        E_numerical = result.data["energies"]
        E_analytical = result.analytical["energies"]
        
        # Check accuracy
        for n in range(min(5, len(E_numerical))):
            assert abs(E_numerical[n] - E_analytical[n]) < 0.01, \
                f"Energy E_{n} mismatch: {E_numerical[n]} vs {E_analytical[n]}"
    
    def test_energy_ordering(self, solver):
        """Test that energies are properly ordered."""
        result = solver.solve(potential_type="harmonic", n_states=10)
        energies = result.data["energies"]
        
        # Energies should be monotonically increasing
        for i in range(len(energies) - 1):
            assert energies[i] < energies[i+1], "Energies not properly ordered"
    
    def test_wavefunction_normalization(self, solver):
        """Test that wavefunctions are normalized."""
        result = solver.solve(n_states=5, n_points=500)
        x = result.data["x"]
        wavefunctions = result.data["wavefunctions"]
        
        for n in range(wavefunctions.shape[1]):
            psi = wavefunctions[:, n]
            norm = np.trapz(psi**2, x)
            assert abs(norm - 1.0) < 0.01, f"Wavefunction {n} not normalized: {norm}"


class TestQuantumTunneling:
    """Test suite for quantum tunneling."""
    
    @pytest.fixture
    def tunneling(self):
        return QuantumTunneling()
    
    def test_transmission_below_barrier(self, tunneling):
        """Test that transmission is small below barrier."""
        result = tunneling.solve(
            barrier_type="single",
            analysis_type="spectrum",
            V0=5.0,
            barrier_width=2.0
        )
        
        E = result.data["E"]
        T = result.data["T"]
        
        # Below barrier, transmission should be small
        below_barrier = E < 5.0 * 0.8
        T_below = T[below_barrier]
        
        assert np.all(T_below < 0.5), "Transmission too high below barrier"
    
    def test_transmission_above_barrier(self, tunneling):
        """Test transmission approaches unity above barrier."""
        result = tunneling.solve(
            barrier_type="single",
            analysis_type="spectrum",
            V0=5.0
        )
        
        E = result.data["E"]
        T = result.data["T"]
        
        # Well above barrier
        high_energy_idx = E > 8.0
        if np.any(high_energy_idx):
            T_high = T[high_energy_idx]
            assert np.mean(T_high) > 0.5, "Transmission should be significant above barrier"


class TestHydrogenAtom:
    """Test suite for hydrogen atom solver."""
    
    @pytest.fixture
    def hydrogen(self):
        return HydrogenAtomRadial()
    
    def test_ground_state_energy(self, hydrogen):
        """Test hydrogen ground state energy."""
        result = hydrogen.solve(l_max=0, n_states_per_l=3, n_points=800)
        
        # Ground state: E_1 = -0.5 Hartree
        E_1s = result.data["l=0"]["energies"][0]
        E_exact = -0.5
        
        assert abs(E_1s - E_exact) < 0.01, \
            f"Ground state energy error: {E_1s} vs {E_exact}"
    
    def test_energy_degeneracy(self, hydrogen):
        """Test that states with same n but different l have similar energies."""
        result = hydrogen.solve(l_max=2, n_states_per_l=3, n_points=800)
        
        # 2s and 2p should have same energy (in hydrogen)
        if len(result.data["l=0"]["energies"]) > 1:
            E_2s = result.data["l=0"]["energies"][1]
            E_2p = result.data["l=1"]["energies"][0]
            
            # Allow numerical tolerance
            assert abs(E_2s - E_2p) < 0.1, \
                f"Degeneracy broken: E_2s={E_2s}, E_2p={E_2p}"


class TestDoubleWell:
    """Test suite for double well potential."""
    
    @pytest.fixture
    def double_well(self):
        return DoubleWellPotential()
    
    def test_tunneling_splitting_exists(self, double_well):
        """Test that tunneling splitting is computed."""
        result = double_well.solve(a=1.0, lmbda=2.0)
        
        delta = result.data["delta_numerical"]
        assert delta > 0, "Tunneling splitting should be positive"
        assert delta < 1, "Tunneling splitting should be small"
    
    def test_ground_states_nearly_degenerate(self, double_well):
        """Test that lowest two states form a tunneling doublet."""
        result = double_well.solve(a=1.0, lmbda=2.0)
        
        energies = result.data["energies"]
        if len(energies) >= 2:
            delta = energies[1] - energies[0]
            E_avg = (energies[0] + energies[1]) / 2
            
            # Splitting should be small compared to energy
            assert delta / abs(E_avg) < 0.5, "Ground state doublet not well-separated"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

