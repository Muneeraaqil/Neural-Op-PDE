import unittest

import numpy as np

from neuralop_pde.data import sample_field
from neuralop_pde.physics import solve_advection, solve_burgers, solve_heat
from neuralop_pde.spectral import fourier_resample, subsample


class PhysicsTests(unittest.TestCase):
    def test_heat_damps_high_modes_more(self):
        n = 256
        x = np.arange(n) / n
        low = np.cos(2 * np.pi * 2 * x)
        high = np.cos(2 * np.pi * 40 * x)
        low_out = solve_heat(low)
        high_out = solve_heat(high)
        self.assertGreater(np.linalg.norm(low_out), np.linalg.norm(high_out))
        self.assertLess(np.linalg.norm(high_out) / np.linalg.norm(high), 1e-3)

    def test_advection_translates_a_cosine(self):
        n = 256
        x = np.arange(n) / n
        u0 = np.cos(2 * np.pi * 3 * x)
        evolved = solve_advection(u0)
        expected = np.cos(2 * np.pi * 3 * (x - 0.173))
        np.testing.assert_allclose(evolved, expected, atol=1e-12)

    def test_burgers_is_finite_and_resolution_stable(self):
        rng = np.random.default_rng(0)
        u0 = sample_field(rng, 1024, 1, 24)
        sol = solve_burgers(u0)
        self.assertTrue(np.isfinite(sol).all())
        fine = fourier_resample(u0, 2048)
        sol_fine = subsample(solve_burgers(fine), 1024)
        rel = np.linalg.norm(sol - sol_fine) / np.linalg.norm(sol_fine)
        self.assertLess(rel, 1e-10)

    def test_zero_field_is_a_fixed_point(self):
        z = np.zeros(128)
        np.testing.assert_allclose(solve_heat(z), 0.0)
        np.testing.assert_allclose(solve_advection(z), 0.0)
        np.testing.assert_allclose(solve_burgers(z), 0.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
