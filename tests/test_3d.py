"""Check the seven-type bracket inversion and shared-pattern regression."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from collective_dynamics.directional_mixtures import block_moments
from collective_dynamics.fit_3d import fit_grid
from collective_dynamics.three_dimensional import MODES, diffusion_setup


class TestThreeDimensional(unittest.TestCase):
    def test_exact_seven_type_brackets(self):
        # Use symmetric deterministic innovations so their empirical bracket
        # equals the tensor bracket at these particle locations exactly.
        rng = np.random.default_rng(590)
        labels = np.repeat(np.arange(7), np.arange(1, 8))
        n = len(labels)
        masses = np.bincount(labels) / n
        tensors = diffusion_setup(7)
        tensors[5, 0, 2] = tensors[5, 2, 0] = -0.11
        positions = rng.uniform(-np.pi, np.pi, (n, 3))
        phases = np.exp(-1j * positions @ MODES.T)
        gradients = np.einsum("ki,nij->njk", MODES, np.linalg.cholesky(2 * tensors)[labels])
        increments = ((-1j / n) * phases[:, None, :] * gradients).reshape(3 * n, -1)
        steps, dt = 6 * n, 1e-5
        delta = np.vstack([increments, -increments]) * np.sqrt(dt * (steps - 1) / 2)
        signal = np.vstack([np.zeros(len(MODES)), np.cumsum(delta, axis=0)])
        signal += phases.mean(axis=0) - ((signal[1:] + signal[:-1]) / 2).mean(axis=0)
        _, recovered, total = block_moments(
            dt * np.arange(steps + 1), signal, MODES, MODES, masses, tensors, n, dt * steps,
        )
        truth = np.stack([phases[labels == a].sum(axis=0) / n for a in range(7)])
        assert_allclose(recovered[0], truth, atol=3e-12)
        assert_allclose(recovered.sum(axis=1), total, atol=3e-14)

    def test_target_gram_fits(self):
        rng = np.random.default_rng(433)
        design = rng.normal(size=(3, 70, 12))
        truth = rng.normal(size=(3, 12))
        response = (design @ truth[..., None])[:, :, 0]
        transpose = design.transpose(0, 2, 1)
        stats = transpose @ design, (transpose @ response[..., None])[:, :, 0], np.sum(response**2)
        fitted = fit_grid(stats, "ridge", [0.0], (9, 4))[0]
        assert_allclose(fitted, truth, atol=1e-11)

        # With an identity design, singular-value thresholding is the exact
        # minimizer for the nine-pair, four-coefficient-per-pair representation.
        identity = np.broadcast_to(np.eye(12), (3, 12, 12))
        u, singular, vh = np.linalg.svd(truth.reshape(9, 4), full_matrices=False)
        expected = (u * np.maximum(singular - 0.1 * singular.max(), 0)) @ vh
        fitted = fit_grid((identity, truth, 0.0), "shared_patterns", [0.1], (9, 4))[0]
        assert_allclose(fitted.reshape(9, 4), expected, atol=1e-13)
