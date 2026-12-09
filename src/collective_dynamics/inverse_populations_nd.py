"""Particle simulation, Fourier moments and weak features on a d-dimensional torus.

The simulator retains labeled moments for evaluation. Reconstruction receives
only total moments m_k = <mu, exp(-i k.x)> and known masses/diffusivities.
K_ab(r) = sum_q c_abq sin(q.r), where each c_abq is a full d-vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .inverse_populations import TWO_PI, _trapezoid_average


@dataclass
class MomentPathsND:
    times: np.ndarray
    total: np.ndarray                 # (frames, Fourier modes)
    oracle_types: np.ndarray          # (frames, types, Fourier modes)
    modes: np.ndarray                 # (Fourier modes, dimension)
    n_particles: int


def integer_grid(d: int, K: int) -> np.ndarray:
    """All signed integer vectors in [-K,K]^d, in lexicographic order."""
    if int(d) != d or d < 1 or int(K) != K or K < 0:
        raise ValueError("Dimension must be a positive integer; K must be nonnegative")
    return np.asarray(list(product(range(-int(K), int(K) + 1), repeat=int(d))), dtype=int)


def _validate_modes(modes: np.ndarray, name: str = "modes") -> np.ndarray:
    values = np.asarray(modes)
    if values.ndim != 2 or min(values.shape) < 1 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a nonempty finite matrix")
    if not np.all(values == np.rint(values)):
        raise ValueError(f"{name} must contain integer wavevectors")
    values = values.astype(int)
    if len({tuple(k) for k in values}) != len(values):
        raise ValueError(f"{name} contains duplicate wavevectors")
    return values


def _mode_index(modes: np.ndarray) -> dict[tuple[int, ...], int]:
    return {tuple(k): i for i, k in enumerate(modes)}


def _indices(available: np.ndarray, requested: np.ndarray) -> np.ndarray:
    if available.shape[1] != requested.shape[1]:
        raise ValueError("Wavevector dimensions do not match")
    lookup = _mode_index(available)
    try:
        return np.asarray([lookup[tuple(k)] for k in requested], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Required Fourier mode {exc.args[0]} is unavailable") from None


def _uniform_dt(times: np.ndarray) -> float:
    if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)):
        raise ValueError("Need at least two finite observation times")
    dt = float(times[1] - times[0])
    if dt <= 0 or not np.allclose(np.diff(times), dt, rtol=0, atol=dt * 1e-6):
        raise ValueError("Observation times must be uniformly spaced and increasing")
    return dt


def diffusion_tensors(diffusivities, populations, dimension):
    """Canonical symmetric positive definite tensors, accepting scalar/diagonal inputs."""
    values = np.asarray(diffusivities, dtype=float)
    if values.shape == (populations,):
        values = values[:, None] * np.ones((1, dimension))
    if values.shape == (populations, dimension):
        values = values[:, :, None] * np.eye(dimension)
    if values.shape != (populations, dimension, dimension) or not np.all(np.isfinite(values)):
        raise ValueError("Supply a finite scalar, diagonal or full diffusion tensor for every type")
    transposed = values.swapaxes(-2, -1)
    if not np.allclose(values, transposed, rtol=1e-12, atol=1e-14):
        raise ValueError("Diffusion tensors must be symmetric")
    values = (values + transposed) / 2
    if np.any(np.linalg.eigvalsh(values) <= 0):
        raise ValueError("Diffusion tensors must be positive definite")
    return values


def simulate_moments_nd(
    *,
    n_particles: int,
    final_time: float,
    dt: float,
    modes: np.ndarray,
    fractions: np.ndarray,
    diffusivities: np.ndarray,
    kernel_coefficients: np.ndarray,
    force_wavevectors: np.ndarray,
    phases: np.ndarray,
    seed: int,
    initial_concentration: float = 1.2,
    initial_positions: np.ndarray | None = None,
) -> MomentPathsND:
    """Euler-Maruyama particles with smooth product von Mises initial laws.

    Each coordinate has concentration 1.2 by default; phases are passed by the
    caller and can vary between experiments. Fourier moments are permutation
    invariant, so no particle identities are conveyed by the observations.
    Coordinate exponential powers and conjugacy avoid N-by-N interactions and
    an expensive exponential for every particle/mode pair.
    Optional initial_positions supplies a sampled multimodal law in contiguous
    type order; it is copied before integration and is not supplied to inference.
    Diffusivities may be scalars, diagonals or full positive definite tensors per type.
    """
    modes = _validate_modes(modes)
    q = _validate_modes(force_wavevectors, "force_wavevectors")
    d = modes.shape[1]
    fractions = np.asarray(fractions, dtype=float)
    nu = np.asarray(diffusivities, dtype=float)
    coefficients = np.asarray(kernel_coefficients, dtype=float)
    phases = np.asarray(phases, dtype=float)
    populations = len(fractions)
    if int(n_particles) != n_particles or n_particles < 2 or dt <= 0 or final_time <= 0:
        raise ValueError("Invalid particle count, dt, or final_time")
    if not np.isfinite(dt + final_time + initial_concentration) or initial_concentration < 0:
        raise ValueError("Times and initial concentration must be finite and valid")
    if fractions.ndim != 1 or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1):
        raise ValueError("Fractions must be positive and sum to one")
    tensors = diffusion_tensors(nu, populations, d)
    if q.shape[1] != d or np.any(np.all(q == 0, axis=1)):
        raise ValueError("Force wavevectors must be nonzero and match spatial dimension")
    if coefficients.shape != (populations, populations, len(q), d) or not np.all(np.isfinite(coefficients)):
        raise ValueError("Coefficients must have shape (types, types, force modes, dimension)")
    if phases.shape != (populations, d) or not np.all(np.isfinite(phases)):
        raise ValueError("Initial phases must have shape (types, dimension)")
    counts = np.rint(n_particles * fractions).astype(int)
    if counts.sum() != n_particles or np.any(counts < 1) or not np.allclose(counts / n_particles, fractions):
        raise ValueError("Every particle count must be a positive integer matching the fractions")
    steps = int(round(final_time / dt))
    if steps < 1 or not np.isclose(steps * dt, final_time):
        raise ValueError("final_time must be an integer multiple of dt")
    force_indices = _indices(modes, q)
    reverse = _indices(modes, -modes)
    zero_index = _indices(modes, np.zeros((1, d), dtype=int))[0]
    # One representative per conjugate pair, plus zero.
    representatives = np.asarray([i for i in range(len(modes)) if i <= reverse[i]], dtype=int)
    representative_modes = modes[representatives]
    maxima = np.max(np.abs(modes), axis=0)
    labels = np.repeat(np.arange(populations), counts)
    boundaries = np.r_[0, np.cumsum(counts)]
    rng = np.random.default_rng(seed)
    if initial_positions is None:
        positions = rng.vonmises(phases[labels], initial_concentration) % TWO_PI
    else:
        positions = np.asarray(initial_positions, dtype=float)
        if positions.shape != (n_particles, d) or not np.all(np.isfinite(positions)):
            raise ValueError("Initial positions must be a finite (n_particles, dimension) array")
        positions = positions.copy() % TWO_PI
    times = dt * np.arange(steps + 1)
    oracle = np.empty((steps + 1, populations, len(modes)), dtype=complex)
    total = np.empty((steps + 1, len(modes)), dtype=complex)
    diagonal = np.diagonal(tensors, axis1=1, axis2=2)
    noise_scales = np.sqrt(2.0 * diagonal[labels] * dt)
    correlated = np.any(tensors != diagonal[:, :, None] * np.eye(d))
    if correlated:
        factors = (np.sqrt(2.0 * dt) * np.linalg.cholesky(tensors))[labels]
    for step in range(steps + 1):
        powers = []
        for axis, maximum in enumerate(maxima):
            positive = np.empty((n_particles, maximum + 1), dtype=complex)
            positive[:, 0] = 1.0
            fundamental = np.exp(-1j * positions[:, axis])
            for order in range(1, maximum + 1):
                positive[:, order] = positive[:, order - 1] * fundamental
            powers.append(np.concatenate([np.conj(positive[:, 1:][:, ::-1]), positive], axis=1))
        values = np.ones((n_particles, len(representatives)), dtype=complex)
        for axis in range(d):
            values *= powers[axis][:, representative_modes[:, axis] + maxima[axis]]
        for a in range(populations):
            averaged = values[boundaries[a]:boundaries[a + 1]].sum(axis=0) / n_particles
            oracle[step, a, representatives] = averaged
            oracle[step, a, reverse[representatives]] = np.conj(averaged)
        oracle[step, :, zero_index] = fractions
        total[step] = oracle[step].sum(axis=0)
        if step == steps:
            break
        source = oracle[step][:, force_indices]
        force_values = np.ones((n_particles, len(q)), dtype=complex)
        for axis in range(d):
            force_values *= powers[axis][:, q[:, axis] + maxima[axis]]
        source_cosine = source.real
        source_sine = -source.imag
        sine_weights = np.einsum("abql,bq->aql", coefficients, source_cosine)
        cosine_weights = np.einsum("abql,bq->aql", coefficients, source_sine)
        drift = np.einsum("nql,nq->nl", sine_weights[labels], -force_values.imag)
        drift -= np.einsum("nql,nq->nl", cosine_weights[labels], force_values.real)
        normal = rng.standard_normal((n_particles, d))
        noise = np.einsum("nij,nj->ni", factors, normal) if correlated else noise_scales * normal
        positions = (positions + dt * drift + noise) % TWO_PI
    return MomentPathsND(times, total, oracle, modes, n_particles)


def oracle_window_averages_nd(
    paths: MomentPathsND, *, spatial_modes: np.ndarray, window_steps: int, stride_steps: int
) -> np.ndarray:
    """Evaluation-only labeled moments averaged over the same observation windows."""
    spatial = _validate_modes(spatial_modes, "spatial_modes")
    indices = _indices(paths.modes, spatial)
    if not (2 <= window_steps <= len(paths.times) - 1) or stride_steps < 1:
        raise ValueError("Invalid window width or stride")
    starts = np.arange(0, len(paths.times) - window_steps, stride_steps)
    return np.stack([_trapezoid_average(paths.oracle_types, start, start + window_steps)[:, indices] for start in starts])


def weak_features_nd(
    type_moments: np.ndarray, modes: np.ndarray, test_wavevectors: np.ndarray, force_wavevectors: np.ndarray
) -> np.ndarray:
    """Weak drift features for exp(i j.x), with axes (time,a,j,b,q,component).

    Each component is j_l/2 times
    [m_b(q)m_a(-j-q) - m_b(-q)m_a(q-j)].
    Products of window averages approximate instantaneous products and can
    introduce smoothing bias, which should be evaluated with labeled oracles.
    """
    modes = _validate_modes(modes)
    tests = _validate_modes(test_wavevectors, "test_wavevectors")
    forces = _validate_modes(force_wavevectors, "force_wavevectors")
    moments = np.asarray(type_moments, dtype=complex)
    if moments.ndim != 3 or moments.shape[-1] != len(modes):
        raise ValueError("Type moments must have shape (times, types, Fourier modes)")
    if tests.shape[1] != modes.shape[1] or forces.shape[1] != modes.shape[1]:
        raise ValueError("All wavevectors must have the same dimension")
    if np.any(np.all(tests == 0, axis=1)) or np.any(np.all(forces == 0, axis=1)):
        raise ValueError("Test and force wavevectors must be nonzero")
    source_plus = moments[:, :, _indices(modes, forces)]
    source_minus = moments[:, :, _indices(modes, -forces)]
    nt, populations, _ = moments.shape
    result = np.empty((nt, populations, len(tests), populations, len(forces), modes.shape[1]), dtype=complex)
    for ji, j in enumerate(tests):
        target_plus = moments[:, :, _indices(modes, -j - forces)]
        target_minus = moments[:, :, _indices(modes, forces - j)]
        products = target_plus[:, :, None, :] * source_plus[:, None, :, :]
        products -= target_minus[:, :, None, :] * source_minus[:, None, :, :]
        result[:, :, ji] = 0.5 * products[..., None] * j
    return result


def fejer_density_nd(moments: np.ndarray, modes: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Tensor-product Fejer density; points have shape (..., dimension).

    Uses all signed modes in a full rectangular Fourier grid. Identical
    truncation and weights must be used for learned and true density plots.
    No clipping or positivity projection is applied to reconstructed moments.
    """
    modes = _validate_modes(modes)
    moments = np.asarray(moments, dtype=complex)
    points = np.asarray(points, dtype=float)
    if moments.ndim < 1 or moments.shape[-1] != len(modes) or points.ndim < 1 or points.shape[-1] != modes.shape[1]:
        raise ValueError("Moment and point shapes must match the Fourier modes")
    maxima = np.max(np.abs(modes), axis=0)
    if len(modes) != int(np.prod(2 * maxima + 1)):
        raise ValueError("Fejer reconstruction requires a complete signed rectangular grid")
    weights = np.prod(1.0 - np.abs(modes) / (maxima + 1.0), axis=1)
    basis = np.exp(1j * (points.reshape(-1, modes.shape[1]) @ modes.T))
    density = np.tensordot(moments * weights, basis.T, axes=(-1, 0)).real / TWO_PI ** modes.shape[1]
    return density.reshape(moments.shape[:-1] + points.shape[:-1])


def evaluate_kernels(coefficients: np.ndarray, force_wavevectors: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Evaluate vector K_ab at displacement points; output shape (a,b,...,d)."""
    coefficients = np.asarray(coefficients, dtype=float)
    q = _validate_modes(force_wavevectors, "force_wavevectors")
    points = np.asarray(points, dtype=float)
    if coefficients.ndim != 4 or coefficients.shape[-2:] != q.shape:
        raise ValueError("Kernel coefficients and force wavevector shapes do not match")
    if points.ndim < 1 or points.shape[-1] != q.shape[1]:
        raise ValueError("Points must have shape (..., dimension)")
    basis = np.sin(points.reshape(-1, q.shape[1]) @ q.T)
    values = np.einsum("abql,pq->abpl", coefficients, basis)
    return values.reshape(coefficients.shape[:2] + points.shape[:-1] + (q.shape[1],))
