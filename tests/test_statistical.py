"""
Tests for Statistical Mechanics Problems
========================================
"""

import numpy as np
import pytest

from problems.statistical import IsingModel2D, LennardJonesMD


class TestIsingModel:
    """Test suite for 2D Ising model."""
    
    @pytest.fixture
    def ising(self):
        return IsingModel2D()
    
    def test_critical_temperature(self, ising):
        """Test that Tc is correctly stored."""
        Tc_exact = 2.0 / np.log(1 + np.sqrt(2))
        assert abs(ising.TC_EXACT - Tc_exact) < 1e-10
    
    def test_magnetization_phases(self, ising):
        """Test high and low temperature magnetization."""
        # This is a quick test - real simulations would need more sweeps
        
        # Low temperature: should be magnetized
        data_low = ising.simulate(L=16, T=1.5, n_sweeps=500, n_equilibrate=200)
        m_low = np.mean(data_low["abs_magnetization"])
        
        # High temperature: should be disordered
        data_high = ising.simulate(L=16, T=4.0, n_sweeps=500, n_equilibrate=200)
        m_high = np.mean(data_high["abs_magnetization"])
        
        assert m_low > m_high, "Magnetization should be higher at low T"
    
    def test_energy_bounds(self, ising):
        """Test that energy stays within physical bounds."""
        data = ising.simulate(L=8, T=2.0, n_sweeps=100)
        
        # Energy per spin should be between -2J and 0
        e = data["energy"]
        assert np.all(e >= -2), "Energy below ground state"
        assert np.all(e <= 0), "Energy above maximum"


class TestLennardJonesMD:
    """Test suite for Lennard-Jones molecular dynamics."""
    
    @pytest.fixture
    def md(self):
        return LennardJonesMD()
    
    def test_fcc_initialization(self, md):
        """Test FCC lattice has correct particle count."""
        positions, box_size = md.initialize_fcc(n_cells=3, density=0.8)
        
        # FCC has 4 atoms per unit cell
        expected_N = 4 * 3**3  # = 108
        assert len(positions) == expected_N
    
    def test_velocity_distribution(self, md):
        """Test initial velocities are Maxwell-Boltzmann."""
        N = 100
        T_target = 1.0
        velocities = md.initialize_velocities(N, T_target)
        
        # Zero center of mass velocity
        com_vel = np.mean(velocities, axis=0)
        assert np.allclose(com_vel, 0, atol=1e-10), "COM velocity not zero"
        
        # Temperature close to target
        T_actual = md.temperature(velocities)
        assert abs(T_actual - T_target) < 0.1 * T_target
    
    def test_nve_energy_conservation(self, md):
        """Test energy conservation in NVE ensemble."""
        result = md.simulate(
            n_cells=2,
            density=0.5,
            target_T=1.0,
            n_steps=1000,
            n_equilibrate=200,
            use_thermostat=False  # NVE
        )
        
        energies = result["energies"]
        E_mean = np.mean(energies)
        E_std = np.std(energies)
        
        # Energy fluctuations should be small
        assert E_std / abs(E_mean) < 0.05, "Energy fluctuations too large in NVE"
    
    def test_nvt_temperature_control(self, md):
        """Test temperature stays near target in NVT."""
        T_target = 1.0
        result = md.simulate(
            n_cells=2,
            density=0.8,
            target_T=T_target,
            n_steps=1000,
            use_thermostat=True
        )
        
        T_avg = np.mean(result["temperatures"])
        assert abs(T_avg - T_target) < 0.2 * T_target, \
            f"Temperature {T_avg} far from target {T_target}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

