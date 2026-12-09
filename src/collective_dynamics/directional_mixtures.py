"""Direct 2D/3D fluctuation inversion with known type-specific diffusion tensors."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .inverse_populations_nd import (
    _indices, _uniform_dt, _validate_modes, diffusion_tensors, weak_features_nd,
)


def null_basis(populations):
    """Orthonormal columns spanning the zero-sum space of type contrasts."""
    ones = np.ones((1, populations))
    return np.linalg.svd(ones, full_matrices=True)[2][1:].T


def mixing_matrix(diagonal):
    """Total, diagonal diffusion entries, then cross entries in lexicographic order."""
    diagonal = np.asarray(diagonal, dtype=float)
    if diagonal.ndim not in (2,3) or diagonal.shape[1] not in (2,3) or len(diagonal) < 2:
        raise ValueError("Need known 2D or 3D diffusion diagonals or tensors for multiple types")
    dimension = diagonal.shape[1]
    tensors = diffusion_tensors(diagonal, len(diagonal), dimension)
    entries = [tensors[:,i,i] for i in range(dimension)]
    if diagonal.ndim == 3:
        entries.extend(tensors[:,i,j] for i,j in combinations(range(dimension),2))
    matrix = np.vstack([np.ones(len(tensors)), np.stack(entries) / np.max(np.diagonal(tensors, axis1=1, axis2=2))])
    if np.linalg.matrix_rank(matrix) < len(tensors):
        raise ValueError("Directional diffusion signatures are collinear or otherwise rank deficient")
    return matrix


def axis_pairs(k, axis, observed):
    """Use axial q and p=k+q. Drop pairs giving exactly the same fine product."""
    lookup = {tuple(v): i for i, v in enumerate(observed)}
    seen = set()
    pairs = []
    for iq, q in enumerate(observed):
        if q[axis] == 0 or q[1 - axis] != 0:
            continue
        p = k + q
        ip = lookup.get(tuple(p))
        if ip is None or p[axis] == 0:
            continue
        identity = tuple(sorted(((tuple(p), tuple(q)), (tuple(-q), tuple(-p)))))
        if identity in seen:
            continue
        seen.add(identity)
        product = p[axis] * q[axis]
        weight = p[axis] ** 2 / (p @ p)
        pairs.append((ip, iq, product, weight))
    if not pairs:
        raise ValueError(f"No directional pair for {tuple(k)}, axis {axis}")
    return pairs


def tensor_pair_geometry(k, observed):
    """For p-q=k give the normalized diagonal and cross weights in mixing_matrix order."""
    lookup = {tuple(p): i for i, p in enumerate(observed)}
    pairs, weights, scales = [], [], []
    seen = set()
    for iq, q in enumerate(observed):
        p = k + q
        ip = lookup.get(tuple(p))
        if ip is None or not np.any(p) or not np.any(q):
            continue
        # (p,q) and (-q,-p) yield the same product for a real density.
        key = min((tuple(p),tuple(q)), (tuple(-q),tuple(-p)))
        if key in seen:
            continue
        seen.add(key)
        scale = np.linalg.norm(p) * np.linalg.norm(q)
        row = list(p*q)
        row.extend(p[i]*q[j]+p[j]*q[i] for i,j in combinations(range(len(k)),2))
        weights.append(row)
        pairs.append((ip, iq))
        scales.append(scale)
    if not pairs:
        raise ValueError(f"No observed tensor brackets for mode {tuple(k)}")
    return pairs, np.asarray(weights) / np.asarray(scales)[:, None], np.asarray(scales)


def tensor_mode(k, observed, increments, mean, masses, signatures, contrasts, scale):
    """Recover one complex type moment in every block, enforcing the observed total.

    Write the unknown as masses * mean + contrasts @ coordinates. The basis
    columns sum to zero, so a least-squares solve for coordinates can change
    the type allocation without changing the measured sum.
    """
    pairs, geometry, normalizers = tensor_pair_geometry(k, observed)
    design = geometry[:, :len(signatures)] @ signatures
    reduced = design @ contrasts
    if np.linalg.matrix_rank(reduced) < len(masses) - 1:
        raise ValueError(f"Observed pairs do not separate all types at mode {tuple(k)}")
    products = np.stack([
        np.einsum("bn,bn->b", increments[ip], increments[iq].conj())
        for ip, iq in pairs
    ])
    target = products * (scale / normalizers)[:, None]
    target -= (design @ masses)[:, None] * mean
    coords = np.linalg.lstsq(reduced, target, rcond=None)[0]
    return mean[:, None] * masses + coords.T @ contrasts.T


def block_moments(times, total, observed, modes, masses, diagonal, n_particles, width):
    """Demix nonoverlapping block averages from aggregate observations alone.

    Each row of `total` contains the complex pooled Fourier moments at one
    frame, with columns in `observed` order. Supply equally spaced times,
    known masses and diffusion `diagonal` of shape (types, dim) or
    (types, dim, dim), and a desired signed grid of reconstruction `modes`.
    The block width is in physical time units. Returns midpoint times, type
    moments (blocks, types, modes), and measured totals (blocks, modes).

    Three rows of 2D diagonal entries retain the axial-pair estimator. Full
    tensors and other configurations use all distinct Fourier pairs. Both
    estimators enforce the measured total at every retained frequency.
    """
    matrix = mixing_matrix(diagonal)
    observed = _validate_modes(observed)
    modes = _validate_modes(modes)
    times = np.asarray(times, float)
    masses = np.asarray(masses, float)
    populations = matrix.shape[1]
    if masses.shape != (populations,) or np.any(masses <= 0) or not np.isclose(masses.sum(), 1.):
        raise ValueError("Need one positive known mass per type, summing to one")
    dimension = np.shape(diagonal)[1]
    if observed.shape[1] != dimension or modes.shape[1] != dimension or n_particles < populations or int(n_particles) != n_particles:
        raise ValueError("Fourier modes and diffusion axes must agree, with at least one particle per type")
    dt = _uniform_dt(times)
    n = round(width / dt)
    if n < 2 or not np.isclose(n * dt, width) or (len(times) - 1) % n:
        raise ValueError("Need a whole number of blocks and at least two increments per block")
    if total.shape != (len(times), len(observed)) or not np.all(np.isfinite(total)):
        raise ValueError("Aggregate observations must match the times and Fourier modes")
    # Each block has a trapezoidal total and a locally centered first bracket.
    selected = _indices(observed, modes)
    left = total[:-1, selected].reshape(-1, n, len(modes))
    right_end = total[n::n, :][:, selected]
    means = left.mean(axis=1) + (right_end - left[:, 0]) / (2 * n)
    centered = np.diff(total, axis=0).reshape(-1, n, len(observed))
    centered -= centered.mean(axis=1, keepdims=True)
    tensors = diffusion_tensors(diagonal, populations, dimension)
    scale = n_particles / (2 * dt * (n - 1) * np.diagonal(tensors, axis1=1, axis2=2).max())
    use_tensor_pairs = np.ndim(diagonal) == 3 or dimension != 2 or populations != 3
    if use_tensor_pairs:
        increments = np.ascontiguousarray(centered.transpose(2, 0, 1))
        contrasts = null_basis(populations)
    reverse = _indices(modes, -modes)
    states = np.empty((len(means), populations, len(modes)), complex)
    for j, k in enumerate(modes):
        if j > reverse[j]:
            continue
        if not np.any(k):
            states[:, :, j] = masses
            continue
        if use_tensor_pairs:
            values = tensor_mode(k, observed, increments, means[:,j], masses, matrix[1:], contrasts, scale)
            states[:, :, j] = values
            states[:, :, reverse[j]] = values.conj()
            continue
        rows = [means[:, j]]
        for axis in range(2):
            pairs = axis_pairs(k, axis, observed)
            bracket = np.zeros(len(means), complex)
            for ip, iq, product, weight in pairs:
                cross = np.einsum("bn,bn->b", centered[:, :, ip], centered[:, :, iq].conj())
                bracket += (weight / product) * cross
            rows.append(bracket * (scale / sum(pair[3] for pair in pairs)))
        values = np.linalg.solve(matrix, np.stack(rows)).T
        states[:, :, j] = values
        states[:, :, reverse[j]] = values.conj()
    return (times[:-1:n] + width / 2), states, means


def weak_system(times, states, modes, diagonal, tests, waves, duration=.5, stride=.25, *, by_target=False):
    """Build a real linear system for the coefficients of directed sine forces.

    `states` are block-averaged type moments from `block_moments`. Integrate
    each test over a sine-squared window of physical width `duration`, then
    advance by `stride`. Real and imaginary parts give separate rows. The
    flattened columns index target, source, force wave, and vector component.
    With `by_target=True`, return one reduced design and response per target.
    """
    step = _uniform_dt(times)
    length, jump = round(duration / step), round(stride / step)
    if length < 3 or jump < 1 or length > len(times) or not np.allclose(
            [length * step, jump * step], [duration, stride]):
        raise ValueError("Weak windows must align with the block grid")
    phase = (np.arange(length) + .5) / length
    phi = np.sin(np.pi * phase) ** 2
    derivative = (np.pi / duration) * np.sin(2 * np.pi * phase)
    tensors = diffusion_tensors(diagonal, states.shape[1], modes.shape[1])
    rates = np.einsum("ki,aij,kj->ak", tests, tensors, tests)
    features = weak_features_nd(states, modes, tests, waves)
    moments = states[:, :, _indices(modes, -tests)]
    rows, responses = [], []
    populations = len(diagonal)
    local = populations * len(waves) * modes.shape[1]
    for start in range(0, len(times) - length + 1, jump):
        window = slice(start, start + length)
        design = step * np.tensordot(phi, features[window], axes=1)
        target = step * (rates * np.tensordot(phi, moments[window], axes=1)
                         - np.tensordot(derivative, moments[window], axes=1))
        if by_target:
            x = design.reshape(populations, len(tests), local)
            rows.extend((x.real, x.imag))
            responses.extend((target.real, target.imag))
            continue
        block = np.zeros((populations, len(tests), populations, local), complex)
        for a in range(populations):
            block[a, :, a] = design[a].reshape(len(tests), local)
        x = block.reshape(populations * len(tests), populations * local)
        rows.extend((x.real, x.imag))
        responses.extend((target.real.ravel(), target.imag.ravel()))
    if by_target:
        return np.concatenate(rows, axis=1), np.concatenate(responses, axis=1)
    return np.vstack(rows), np.concatenate(responses)
