import unittest

import numpy as np

from neuralop_pde.spectral import fourier_resample, project_below


class SpectralTests(unittest.TestCase):
    def test_upsample_then_downsample_recovers_bandlimited_field(self):
        n = 64
        x = np.arange(n) / n
        u = np.cos(2 * np.pi * 5 * x) + 0.3 * np.sin(2 * np.pi * 11 * x)
        fine = fourier_resample(u, 256)
        back = fourier_resample(fine, 64)
        np.testing.assert_allclose(back, u, atol=1e-12)

    def test_nyquist_split_preserves_a_nyquist_cosine(self):
        n = 64
        u = np.cos(2 * np.pi * 32 * np.arange(n) / n)
        fine = fourier_resample(u, 256)
        expected = np.cos(2 * np.pi * 32 * np.arange(256) / 256)
        np.testing.assert_allclose(fine, expected, atol=1e-12)

    def test_projection_drops_nyquist_and_higher_modes(self):
        n = 256
        x = np.arange(n) / n
        u = np.cos(2 * np.pi * 8 * x) + np.cos(2 * np.pi * 32 * x) + np.cos(2 * np.pi * 40 * x)
        filtered = project_below(u, 32)
        expected = np.cos(2 * np.pi * 8 * x)
        np.testing.assert_allclose(filtered, expected, atol=1e-12)

    def test_aliasing_identity_on_64_points(self):
        x = np.arange(64) / 64
        a = np.cos(2 * np.pi * 59 * x)
        b = np.cos(2 * np.pi * 5 * x)
        np.testing.assert_allclose(a, b, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
