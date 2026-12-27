import unittest

import numpy as np

from neuralop_pde.config import FIELD_RMS, NOISE_STD, QUICK, REFERENCE_GRID
from neuralop_pde.data import build_split, cosine_fields, generate_dataset, sample_field, sample_fields
from neuralop_pde.spectral import rms


class DataGenerationTests(unittest.TestCase):
    def test_field_is_zero_mean_and_rms_normalised(self):
        rng = np.random.default_rng(0)
        field = sample_field(rng, 256, 1, 24)
        self.assertEqual(field.shape, (256,))
        self.assertAlmostEqual(float(field.mean()), 0.0, places=12)
        self.assertAlmostEqual(float(rms(field)), FIELD_RMS, places=12)

    def test_frequency_support(self):
        rng = np.random.default_rng(1)
        field = sample_field(rng, 512, 1, 12)
        spec = np.fft.rfft(field)
        freqs = np.fft.rfftfreq(512, d=1.0 / 512)
        self.assertLess(np.max(np.abs(spec[freqs > 12])), 1e-10)
        self.assertGreater(np.max(np.abs(spec[(freqs >= 1) & (freqs <= 12)])), 0.0)

    def test_generator_is_deterministic(self):
        a = sample_fields(np.random.default_rng(7), 4, 128, 1, 24)
        b = sample_fields(np.random.default_rng(7), 4, 128, 1, 24)
        np.testing.assert_allclose(a, b)

    def test_noisy_split_perturbs_inputs_only(self):
        clean = build_split("heat", 32, 1, 24, seed=3, noisy=False)
        noisy = build_split("heat", 32, 1, 24, seed=3, noisy=True)
        np.testing.assert_allclose(clean["targets_ref"], noisy["targets_ref"])
        residual = noisy["inputs_ref"] - noisy["clean_inputs_ref"]
        self.assertGreater(float(np.std(residual)), 0.5 * NOISE_STD)
        self.assertLess(float(np.std(residual)), 1.5 * NOISE_STD)

    def test_quick_dataset_keys_and_shapes(self):
        data = generate_dataset(QUICK)
        self.assertIn("heat/train/inputs_ref", data)
        self.assertEqual(data["heat/train/inputs_ref"].shape, (QUICK.n_train, REFERENCE_GRID))
        self.assertEqual(data["burgers/test-rough/targets_ref"].shape, (QUICK.n_test, REFERENCE_GRID))

    def test_cosine_fields_have_requested_frequency(self):
        rng = np.random.default_rng(4)
        fields = cosine_fields(rng, 5, 256, frequency=40, amplitude=0.25)
        self.assertEqual(fields.shape, (5, 256))
        spec = np.abs(np.fft.rfft(fields[0]))
        self.assertEqual(int(np.argmax(spec)), 40)


if __name__ == "__main__":
    unittest.main()
