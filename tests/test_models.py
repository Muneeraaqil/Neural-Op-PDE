import unittest

import numpy as np
import torch

from neuralop_pde.models import (
    IdentityModel,
    PeriodicCNN,
    build_neural_model,
    count_parameters,
    fit_linear_spectral,
)
from neuralop_pde.routes import prepare_route, score_prediction


class ModelShapeTests(unittest.TestCase):
    def test_fno_and_cnn_run_at_multiple_resolutions(self):
        models = {
            "fno12": build_neural_model("fno12"),
            "fno24": build_neural_model("fno24"),
            "cnn": PeriodicCNN(),
        }
        for name, model in models.items():
            model.eval()
            for n in (64, 128, 256, 512):
                u = torch.randn(3, n)
                with torch.no_grad():
                    y = model(u)
                self.assertEqual(tuple(y.shape), (3, n), msg=f"{name} failed at n={n}")
                self.assertTrue(torch.isfinite(y).all())

    def test_fno_mode_counts(self):
        fno12 = build_neural_model("fno12")
        fno24 = build_neural_model("fno24")
        self.assertEqual(fno12.modes, 13)
        self.assertEqual(fno24.modes, 25)
        self.assertGreater(count_parameters(fno24), count_parameters(fno12))

    def test_cnn_is_periodic(self):
        model = PeriodicCNN()
        model.eval()
        u = torch.randn(1, 64)
        rolled = torch.roll(u, shifts=5, dims=-1)
        with torch.no_grad():
            y = model(u)
            y_rolled = model(rolled)
        torch.testing.assert_close(y_rolled, torch.roll(y, shifts=5, dims=-1), atol=1e-5, rtol=1e-5)

    def test_linear_parameter_count_and_heat_fit(self):
        rng = np.random.default_rng(0)
        n = 64
        x = np.arange(n) / n
        inputs = []
        targets = []
        for k in range(1, 8):
            field = np.cos(2 * np.pi * k * x)
            inputs.append(field)
            damp = np.exp(-0.00018 * (2 * np.pi * k) ** 2)
            targets.append(damp * field)
        model = fit_linear_spectral(np.stack(inputs), np.stack(targets))
        self.assertEqual(model.n_params, 48)
        pred = model.predict(inputs[2])
        rel = np.linalg.norm(pred - targets[2]) / np.linalg.norm(targets[2])
        self.assertLess(rel, 1e-10)

    def test_identity_copies_input(self):
        u = np.linspace(-1, 1, 32)
        np.testing.assert_array_equal(IdentityModel().predict(u), u)


class RouteResolutionTests(unittest.TestCase):
    def test_routes_produce_expected_model_grids(self):
        u = np.random.default_rng(0).normal(size=256)
        expected = {
            "stride": 64,
            "filtered": 64,
            "lifted": 256,
            "matched": 256,
            "native": 256,
        }
        for route, n_model in expected.items():
            prepared, grid = prepare_route(u, route)
            self.assertEqual(grid, n_model)
            self.assertEqual(prepared.shape[-1], n_model)

    def test_coarse_predictions_upsample_to_score_grid(self):
        pred64 = np.sin(2 * np.pi * np.arange(64) / 64)
        scored = score_prediction(pred64, "filtered", 256)
        self.assertEqual(scored.shape, (256,))


if __name__ == "__main__":
    unittest.main()
