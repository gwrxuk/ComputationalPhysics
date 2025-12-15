"""
Tests for Classical Mechanics Problems
======================================
"""

import numpy as np
import pytest

from problems.classical import (
    NBodyGravitation,
    DoublePendulum,
    LorenzAttractor,
)


class TestNBodyGravitation:
    """Test suite for N-body gravitational simulation."""
    
    @pytest.fixture
    def nbody(self):
        return NBodyGravitation()
    
    def test_energy_conservation_kepler(self, nbody):
        """Test energy conservation in Kepler problem."""
        result = nbody.solve(
            system="kepler",
            dt=0.001,
            n_orbits=5,
            eccentricity=0.5
        )
        
        energy_error = result.data["energy_error"]
        max_error = np.max(np.abs(energy_error))
        
        # Symplectic integrator should preserve energy well
        assert max_error < 1e-4, f"Energy error too large: {max_error}"
    
    def test_angular_momentum_conservation(self, nbody):
        """Test angular momentum conservation."""
        result = nbody.solve(system="kepler", dt=0.001, n_orbits=3)
        
        L_error = result.data["angular_momentum_error"]
        max_error = np.max(np.abs(L_error))
        
        assert max_error < 1e-6, f"Angular momentum error: {max_error}"
    
    def test_figure_eight_stability(self, nbody):
        """Test figure-8 choreography maintains bounded energy."""
        result = nbody.solve(system="figure8", dt=0.001, n_orbits=2)
        
        energy_error = result.data["energy_error"]
        assert np.all(np.abs(energy_error) < 1e-3), "Figure-8 energy drift too large"


class TestDoublePendulum:
    """Test suite for double pendulum simulation."""
    
    @pytest.fixture
    def pendulum(self):
        return DoublePendulum()
    
    def test_energy_conservation_small_angle(self, pendulum):
        """Test energy conservation for small oscillations."""
        result = pendulum.solve(
            theta1_init=0.1,  # Small angle
            theta2_init=0.1,
            t_max=10.0,
            compute_lyapunov=False,
            compare_perturbation=False
        )
        
        energies = result.data["energy"]
        E0 = energies[0]
        energy_drift = np.abs(energies - E0) / np.abs(E0)
        
        assert np.max(energy_drift) < 0.01, "Energy drift too large"
    
    def test_lyapunov_positive_for_chaos(self, pendulum):
        """Test that Lyapunov exponent is positive for chaotic motion."""
        result = pendulum.solve(
            theta1_init=np.pi * 0.9,  # High energy → chaos
            theta2_init=np.pi * 0.9,
            t_max=30.0,
            compute_lyapunov=True
        )
        
        if "lyapunov_exponent" in result.data:
            lyap = result.data["lyapunov_exponent"]
            assert lyap > 0, "Lyapunov exponent should be positive for chaos"
    
    def test_sensitive_dependence(self, pendulum):
        """Test that trajectories diverge exponentially."""
        result = pendulum.solve(
            theta1_init=np.pi * 0.8,
            theta2_init=np.pi * 0.8,
            t_max=20.0,
            compare_perturbation=True,
            perturbation=1e-9
        )
        
        separation = result.data["separation"]
        # Should grow significantly
        assert separation[-1] > separation[0] * 1e3, \
            "Trajectories should diverge exponentially"


class TestLorenzAttractor:
    """Test suite for Lorenz attractor."""
    
    @pytest.fixture
    def lorenz(self):
        return LorenzAttractor()
    
    def test_fixed_points_correct(self, lorenz):
        """Test that fixed points are computed correctly."""
        result = lorenz.solve(sigma=10, rho=28, beta=8/3)
        
        fps = result.data["fixed_points"]
        
        # Origin should always be a fixed point
        assert "origin" in fps
        assert np.allclose(fps["origin"], [0, 0, 0])
        
        # For rho > 1, should have C+ and C-
        assert "C+" in fps
        assert "C-" in fps
    
    def test_lyapunov_positive(self, lorenz):
        """Test that largest Lyapunov exponent is positive."""
        result = lorenz.solve(compute_lyapunov=True, t_max=50)
        
        if "lyapunov_exponents" in result.data:
            lyaps = result.data["lyapunov_exponents"]
            # Largest should be positive (chaos)
            assert lyaps[0] > 0, "Largest Lyapunov exponent should be positive"
            # Smallest should be negative (dissipation)
            assert lyaps[2] < 0, "Smallest exponent should be negative"
    
    def test_attractor_boundedness(self, lorenz):
        """Test that trajectory remains bounded."""
        result = lorenz.solve(t_max=100)
        
        x = result.data["x"]
        y = result.data["y"]
        z = result.data["z"]
        
        # Should stay within reasonable bounds
        assert np.max(np.abs(x)) < 50
        assert np.max(np.abs(y)) < 50
        assert np.max(z) < 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

