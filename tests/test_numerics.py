"""Numerical checks for fluctuation separation, Fourier regression and transport."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from collective_dynamics.directional_mixtures import block_moments, mixing_matrix, weak_system
from collective_dynamics.inverse_populations import (
    oracle_window_averages, reconstruct_windows, simulate_moments, toy_parameters,
)
from collective_dynamics.inverse_populations_nd import integer_grid, weak_features_nd
from collective_dynamics.periodic_wasserstein import labeled_wasserstein1


WAVES = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])


def _empirical_moments(positions, labels, modes):
    fourier = np.exp(-1j * positions @ modes.T)
    return np.stack([fourier[labels == a].sum(axis=0) / len(labels) for a in (0, 1)])


class NumericalInvariants(unittest.TestCase):
    def test_pure_diffusion_bracket_separates_types(self):
        fractions, diffusivities, kernels, phases = toy_parameters()
        paths = simulate_moments(
            n_particles=128,
            final_time=0.4,
            dt=0.0001,
            max_mode=4,
            fractions=fractions,
            diffusivities=diffusivities,
            kernel_coefficients=np.zeros_like(kernels),
            phases=phases,
            seed=941,
        )
        recovered = reconstruct_windows(
            paths.times,
            paths.total,
            paths.n_particles,
            diffusivities,
            fractions,
            spatial_modes=3,
            window_steps=2000,
            stride_steps=2000,
        )
        oracle = oracle_window_averages(paths, spatial_modes=3, window_steps=2000, stride_steps=2000)
        oracle_weighted = np.einsum("a,wak->wk", diffusivities, oracle)
        self.assertLess(np.sqrt(np.mean(np.abs(recovered.weighted - oracle_weighted) ** 2)), 0.006)
        self.assertLess(np.sqrt(np.mean(np.abs(recovered.types[:, :, 1:] - oracle[:, :, 1:]) ** 2)), 0.09)
        self.assertTrue(np.allclose(recovered.types[:, :, 0], fractions))

    def test_four_types_from_exact_full_tensor_brackets(self):
        rng = np.random.default_rng(85)
        labels = np.repeat(np.arange(4), [2,3,4,5])
        n_particles = len(labels)
        masses = np.bincount(labels) / n_particles
        tensors = np.array([[[.03,0],[0,.03]], [[.27,0],[0,.06]],
                            [[.30,0],[0,.30]], [[.18,-.12],[-.12,.18]]])
        measured, modes = integer_grid(2,3), integer_grid(2,2)
        points = rng.uniform(-np.pi, np.pi, (n_particles,2))
        fourier = np.exp(-1j * points @ measured.T)
        gradient = np.einsum("ki,nij->njk", measured, np.linalg.cholesky(2*tensors)[labels])
        gradient = (-1j/n_particles * fourier[:,None,:] * gradient).reshape(2*n_particles,-1)
        dt, n = 1e-5, 4*n_particles
        increments = np.vstack([gradient,-gradient]) * np.sqrt(dt*(n-1)/2)
        signals = np.vstack([np.zeros(len(measured)),np.cumsum(increments,axis=0)])
        signals += fourier.mean(axis=0) - ((signals[:-1]+signals[1:])/2).mean(axis=0)
        _, estimate, total = block_moments(dt*np.arange(n+1), signals, measured, modes,
                                           masses, tensors, n_particles, n*dt)
        empirical = np.exp(-1j*points@modes.T)
        truth = np.stack([empirical[labels==a].sum(axis=0)/n_particles for a in range(4)])
        assert_allclose(estimate[0], truth, atol=5e-13)
        assert_allclose(estimate.sum(axis=1), total, atol=5e-15)
        self.assertEqual(np.linalg.matrix_rank(mixing_matrix(tensors)), 4)
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            mixing_matrix(np.diagonal(tensors, axis1=1, axis2=2))
        for bad in ([[.18,.12],[0,.18]], [[.18,.19],[.19,.18]]):
            tensors[-1] = bad
            with self.assertRaises(ValueError):
                mixing_matrix(tensors)

    def test_xy_term_in_weak_diffusion_rate(self):
        step = .001
        times = (np.arange(500) + .5) * step
        modes = integer_grid(2,2)
        tensors = np.array([[[.1,0],[0,.15]], [[.25,.12],[.12,.21]],
                            [[.3,-.09],[-.09,.13]], [[.13,.045],[.045,.22]]])
        kx,ky = modes.T
        rates = (tensors[:,0,0,None]*kx**2 + 2*tensors[:,0,1,None]*kx*ky
                 + tensors[:,1,1,None]*ky**2)
        states = np.exp(-times[:,None,None]*rates)/4
        _, target = weak_system(times,states,modes,tensors,np.array([[1,1],[1,-1]]),WAVES)
        assert_allclose(target,0,atol=1e-6)

    def test_vector_weak_features_match_direct_particle_pairs(self):
        positions = np.array([[0.12, 1.3], [1.05, 2.1], [2.7, 0.4], [3.61, 4.2], [5.2, 2.3]])
        labels = np.array([0, 0, 1, 1, 1])
        modes = integer_grid(2, 3)
        test = np.array([[1, 0], [0, 1], [1, 1], [1, -1], [2, 1]])
        force = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])
        moments = _empirical_moments(positions, labels, modes)[None]
        features = weak_features_nd(moments, modes, test, force)
        self.assertEqual(features.shape, (1, 2, len(test), 2, len(force), 2))
        for a in (0, 1):
            for b in (0, 1):
                for j_index, j in enumerate(test):
                    for q_index, q in enumerate(force):
                        direct = sum(
                            1j * j * np.exp(1j * np.dot(j, x)) * np.sin(np.dot(q, x - y)) / len(labels) ** 2
                            for x in positions[labels == a]
                            for y in positions[labels == b]
                        )
                        np.testing.assert_allclose(features[0, a, j_index, b, q_index], direct, atol=2e-15)

    def test_euclidean_wrap_on_both_axes(self):
        truth = np.zeros((1, 8, 8))
        estimate = np.zeros_like(truth)
        truth[0, 0, 0] = estimate[0, 7, 6] = 1
        expected = np.hypot(1, 2) * (2 * np.pi / 8)
        self.assertAlmostEqual(labeled_wasserstein1(truth, estimate, 8), expected)
        self.assertEqual(labeled_wasserstein1(truth, truth, 8), 0)

    def test_labels_cannot_cancel_and_reference_masses_weight_the_cost(self):
        truth = np.zeros((2, 4, 4))
        truth[0, 0, 0] = truth[1, 0, 1] = 1
        swapped = truth[::-1].copy()
        np.testing.assert_array_equal(truth.sum(axis=0), swapped.sum(axis=0))
        self.assertAlmostEqual(labeled_wasserstein1(truth, swapped, 4), np.pi / 2)
        truth[1] *= 3
        estimate = truth.copy()
        estimate[1] = np.roll(truth[1], 1, axis=0)
        self.assertAlmostEqual(labeled_wasserstein1(truth, estimate, 4), .75 * np.pi / 2)
