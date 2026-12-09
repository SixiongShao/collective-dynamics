"""Regression and initial randomization checks for the planar experiment."""

import unittest

import numpy as np

from collective_dynamics.moving_2d import N, fit_kernel, model, physical_inputs
from collective_dynamics.mixed_rotor import initial_moments, overlap, permuted_positions


class TestMovingPopulations2D(unittest.TestCase):
    def test_kernel_fit_recovers_free_and_shared_direction_fields(self):
        rng = np.random.default_rng(6127)
        pairs = 9
        design = rng.normal(size=(5, 90, pairs, 2))
        amplitude = rng.uniform(-3., 3., pairs)
        direction = np.array([np.cos(1.13), np.sin(1.13)])
        cases = {"shared": amplitude[:, None] * direction,
                 "free": rng.normal(size=(pairs, 2))}
        for name, truth in cases.items():
            with self.subTest(model=name):
                response = np.einsum("nrmc,mc->nr", design, truth)
                weights, diagnostics = fit_kernel(design, response)
                self.assertEqual(weights.shape, truth.shape)
                relative_error = np.linalg.norm(weights - truth) / np.linalg.norm(truth)
                self.assertLess(relative_error, 1e-3)
                if name == "shared":
                    # The free family can also fit a shared direction. Check
                    # that the constrained fit itself predicts each held-out path.
                    validation = min(row["validation_mse"] for row in diagnostics["candidates"]
                                     if row["family"] == "common_angle")
                    self.assertLess(validation / np.mean(response**2), 1e-8)
                else:
                    self.assertEqual(diagnostics["family"], "pairwise")

    def test_mixed_start_preserves_aggregate_and_changes_type_composition(self):
        seed = 981200
        original = physical_inputs(model("p3_rotor"), seed, "test", 0)["initial_positions"]
        mixed = permuted_positions(original, seed)
        self.assertEqual(len(mixed), N)
        before, after = initial_moments(original), initial_moments(mixed)
        np.testing.assert_allclose(before.sum(axis=0), after.sum(axis=0), atol=1e-14)
        self.assertGreater(overlap(after), .90)
        self.assertGreater(overlap(after), overlap(before) + .50)
