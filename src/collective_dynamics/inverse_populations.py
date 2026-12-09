"""One-dimensional fluctuation-assisted inference for two hidden populations.

The observation passed to the inverse routine is a path of *total* Fourier
moments. Type labels and particle trajectories are used only by the simulator
and by oracle diagnostics. Fourier moments use m(k) = <mu, exp(-i k x)>.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


TWO_PI = 2.0 * np.pi


@dataclass
class MomentPaths:
    times: np.ndarray                  # (frames,)
    total: np.ndarray                  # (frames, modes + 1), unlabeled observations
    oracle_types: np.ndarray           # (frames, types, modes + 1), evaluation only
    n_particles: int


@dataclass
class WindowReconstruction:
    times: np.ndarray                  # window centers
    total: np.ndarray                  # (windows, modes + 1)
    weighted: np.ndarray               # estimated nu_1 mu_1 + nu_2 mu_2
    types: np.ndarray                  # estimated type moments


@dataclass
class RidgeResult:
    coefficients: np.ndarray           # (types, types, force modes)
    normalized_singular_values: np.ndarray
    numerical_rank: int
    condition_number: float
    relative_residual: float


def toy_parameters() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (fractions, diffusivities, sine coefficients, initial phases)."""
    fractions = np.array([0.5, 0.5])
    diffusivities = np.array([0.03, 0.09])
    coefficients = np.stack(
        [
            np.array([[-0.4, -0.2], [-0.3, -0.5]]),
            np.array([[0.10, -0.05], [0.04, 0.08]]),
        ],
        axis=-1,
    )
    phases = np.array([-np.pi / 3.0, np.pi / 3.0])
    return fractions, diffusivities, coefficients, phases


def _sample_initial_positions(
    counts: np.ndarray, phases: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sample the proposal's positive, overlapping initial type laws."""
    positions = []
    for count, phase in zip(counts, phases, strict=True):
        accepted: list[np.ndarray] = []
        remaining = int(count)
        while remaining:
            candidate = rng.uniform(0.0, TWO_PI, size=max(32, 2 * remaining))
            envelope = 1.0 + 0.3 * np.cos(candidate - phase) + 0.15 * np.sin(2 * candidate)
            draw = candidate[rng.random(candidate.size) < envelope / 1.45][:remaining]
            accepted.append(draw)
            remaining -= draw.size
        positions.append(np.concatenate(accepted))
    return np.concatenate(positions)


def simulate_moments(
    *,
    n_particles: int,
    final_time: float,
    dt: float,
    max_mode: int,
    fractions: np.ndarray,
    diffusivities: np.ndarray,
    kernel_coefficients: np.ndarray,
    phases: np.ndarray,
    seed: int,
) -> MomentPaths:
    """Euler-Maruyama simulation; return only unordered total moments to inference.

    The drift uses population Fourier sums, avoiding an N-by-N force matrix.
    An independent random permutation is applied at every observed frame.
    Oracle moments are retained solely for evaluation.
    """
    fractions = np.asarray(fractions, dtype=float)
    diffusivities = np.asarray(diffusivities, dtype=float)
    kernel_coefficients = np.asarray(kernel_coefficients, dtype=float)
    phases = np.asarray(phases, dtype=float)
    n_types = len(fractions)
    if n_particles < 2 or max_mode < 1 or dt <= 0 or final_time <= 0:
        raise ValueError("Invalid particle count, resolution, or time horizon")
    if not np.isclose(fractions.sum(), 1.0) or np.any(fractions <= 0):
        raise ValueError("Type fractions must be positive and sum to one")
    if np.any(diffusivities <= 0) or len(diffusivities) != n_types:
        raise ValueError("There must be one positive diffusivity per type")
    if kernel_coefficients.ndim != 3 or kernel_coefficients.shape[:2] != (n_types, n_types):
        raise ValueError("Kernel coefficients must have shape (types, types, modes)")
    force_modes = kernel_coefficients.shape[2]
    if force_modes > max_mode or len(phases) != n_types:
        raise ValueError("Need max_mode >= force modes and one initial phase per type")
    counts = np.rint(n_particles * fractions).astype(int)
    if counts.sum() != n_particles or not np.allclose(counts / n_particles, fractions):
        raise ValueError("n_particles times each type fraction must be an integer")
    if np.any(counts < 1):
        raise ValueError("Every type must contain at least one particle")
    steps = int(round(final_time / dt))
    if not np.isclose(steps * dt, final_time):
        raise ValueError("final_time must be an integer multiple of dt")

    rng = np.random.default_rng(seed)
    observation_rng = np.random.default_rng(seed + 1_000_003)
    labels = np.repeat(np.arange(n_types), counts)
    positions = _sample_initial_positions(counts, phases, rng)
    times = dt * np.arange(steps + 1)
    total = np.empty((steps + 1, max_mode + 1), dtype=complex)
    oracle = np.empty((steps + 1, n_types, max_mode + 1), dtype=complex)
    frequencies = np.arange(1, max_mode + 1)[:, None]

    for step in range(steps + 1):
        angles = frequencies * positions[None, :]
        cosines = np.cos(angles)
        sines = np.sin(angles)
        permutation = observation_rng.permutation(n_particles)
        total[step, 0] = 1.0
        total[step, 1:] = (
            cosines[:, permutation].mean(axis=1)
            - 1j * sines[:, permutation].mean(axis=1)
        )
        for population in range(n_types):
            members = labels == population
            oracle[step, population, 0] = counts[population] / n_particles
            oracle[step, population, 1:] = (
                cosines[:, members].sum(axis=1)
                - 1j * sines[:, members].sum(axis=1)
            ) / n_particles
        if step == steps:
            break

        source_cosine = oracle[step, :, 1 : force_modes + 1].real
        source_sine = -oracle[step, :, 1 : force_modes + 1].imag
        sine_weights = np.einsum("abq,bq->aq", kernel_coefficients, source_cosine)
        cosine_weights = np.einsum("abq,bq->aq", kernel_coefficients, source_sine)
        drift = np.sum(
            sine_weights[labels].T * sines[:force_modes]
            - cosine_weights[labels].T * cosines[:force_modes],
            axis=0,
        )
        noise = np.sqrt(2.0 * diffusivities[labels] * dt) * rng.standard_normal(n_particles)
        positions = (positions + dt * drift + noise) % TWO_PI
    return MomentPaths(times, total, oracle, n_particles)


def _trapezoid_average(values: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Average values on grid points start,...,stop over that time window."""
    return (0.5 * values[start] + values[start + 1 : stop].sum(axis=0) + 0.5 * values[stop]) / (stop - start)


def reconstruct_windows(
    times: np.ndarray,
    total_moments: np.ndarray,
    n_particles: int,
    diffusivities: np.ndarray,
    fractions: np.ndarray,
    *,
    spatial_modes: int,
    window_steps: int,
    stride_steps: int,
) -> WindowReconstruction:
    """Estimate window-averaged type Fourier moments by realized covariation.

    Uses the real sine/cosine identities in Appendix A of the proposal.
    The raw weighted zero mode is kept for diagnostics; known type masses set
    the zero modes of the reconstructed populations.
    """
    diffusivities = np.asarray(diffusivities, dtype=float)
    fractions = np.asarray(fractions, dtype=float)
    if len(diffusivities) != 2 or len(fractions) != 2:
        raise ValueError("Current inverse separation requires exactly two populations")
    if np.any(diffusivities <= 0) or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Diffusivities and type fractions must be positive; fractions sum to one")
    gap = diffusivities[1] - diffusivities[0]
    if gap <= 0 or np.isclose(gap, 0.0):
        raise ValueError("Known diffusivities must satisfy nu_1 < nu_2")
    times = np.asarray(times, dtype=float)
    total_moments = np.asarray(total_moments)
    if spatial_modes < 1 or total_moments.shape[1] < spatial_modes + 2:
        raise ValueError("Total moments must include tests through spatial_modes + 1")
    if total_moments.shape[0] != len(times) or n_particles < 2:
        raise ValueError("Time, moment, and particle inputs are inconsistent")
    steps = len(times) - 1
    if window_steps < 2 or window_steps > steps or stride_steps < 1:
        raise ValueError("Invalid window width or stride")
    dt = times[1] - times[0]
    if dt <= 0 or not np.allclose(np.diff(times), dt, rtol=0, atol=dt * 1e-6):
        raise ValueError("Observation times must be uniformly spaced and increasing")
    starts = np.arange(0, steps - window_steps + 1, stride_steps)
    n_windows = len(starts)
    mu = np.empty((n_windows, spatial_modes + 1), dtype=complex)
    weighted = np.empty_like(mu)
    delta_sine = -np.diff(total_moments.imag, axis=0)
    delta_cosine = np.diff(total_moments.real, axis=0)
    scale = n_particles / (2.0 * window_steps * dt)

    for w, start in enumerate(starts):
        stop = start + window_steps
        ds = delta_sine[start:stop]
        dc = delta_cosine[start:stop]
        mu[w] = _trapezoid_average(total_moments, start, stop)[: spatial_modes + 1]
        weighted[w, 0] = scale * (np.sum(ds[:, 1] ** 2) + np.sum(dc[:, 1] ** 2))
        for k in range(1, spatial_modes + 1):
            high = k + 1
            cosine_moment = scale * np.sum(ds[:, 1] * ds[:, high] + dc[:, 1] * dc[:, high]) / high
            sine_moment = scale * np.sum(dc[:, 1] * ds[:, high] - ds[:, 1] * dc[:, high]) / high
            weighted[w, k] = cosine_moment - 1j * sine_moment

    types = np.empty((n_windows, 2, spatial_modes + 1), dtype=complex)
    types[:, 0, :] = (diffusivities[1] * mu - weighted) / gap
    types[:, 1, :] = (weighted - diffusivities[0] * mu) / gap
    types[:, :, 0] = fractions[None, :]
    centers = times[starts] + 0.5 * window_steps * dt
    return WindowReconstruction(centers, mu, weighted, types)


def oracle_window_averages(
    paths: MomentPaths, *, spatial_modes: int, window_steps: int, stride_steps: int
) -> np.ndarray:
    """Evaluation-only type moments averaged over the same windows."""
    starts = np.arange(0, len(paths.times) - 1 - window_steps + 1, stride_steps)
    return np.stack(
        [
            _trapezoid_average(paths.oracle_types, int(start), int(start + window_steps))[:, : spatial_modes + 1]
            for start in starts
        ]
    )


def fejer_density(moments: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Nonnegative for exact empirical moments; compare both sides at one resolution."""
    moments = np.asarray(moments)
    modes = moments.shape[-1] - 1
    result = np.broadcast_to(moments[..., 0].real[..., None], moments.shape[:-1] + (len(grid),)).copy()
    for k in range(1, modes + 1):
        multiplier = 1.0 - k / (modes + 1.0)
        result += 2.0 * multiplier * np.real(moments[..., k, None] * np.exp(1j * k * grid))
    return result / TWO_PI


def _signed_moment(moments: np.ndarray, mode: int) -> np.ndarray:
    return moments[..., mode] if mode >= 0 else np.conj(moments[..., -mode])


def weak_features(moments: np.ndarray, test_modes: int, force_modes: int) -> np.ndarray:
    """Complex weak features for psi_j(x)=exp(i j x).

    Output has shape (times, target type, test j, source type, force q).
    Both factors come from the same supplied time point. If ``moments`` are
    local window averages, this approximates the instantaneous product and
    introduces smoothing bias; the benchmark measures it with two oracles.
    """
    moments = np.asarray(moments)
    times, populations, available = moments.shape
    if test_modes < 1 or force_modes < 1 or available <= test_modes + force_modes:
        raise ValueError("Need type moments through test_modes + force_modes")
    result = np.empty((times, populations, test_modes, populations, force_modes), dtype=complex)
    for a in range(populations):
        for j in range(1, test_modes + 1):
            for b in range(populations):
                for q in range(1, force_modes + 1):
                    result[:, a, j - 1, b, q - 1] = 0.5 * j * (
                        moments[:, b, q] * _signed_moment(moments[:, a], -j - q)
                        - np.conj(moments[:, b, q]) * _signed_moment(moments[:, a], q - j)
                    )
    return result


def _integrate_uniform(values: np.ndarray, dt: float, start: int, stop: int) -> np.ndarray:
    return dt * (0.5 * values[start] + values[start + 1 : stop].sum(axis=0) + 0.5 * values[stop])


def build_weak_system(
    times: np.ndarray,
    type_moments: np.ndarray,
    diffusivities: np.ndarray,
    intervals: list[tuple[float, float]],
    *,
    test_modes: int,
    force_modes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build real least-squares rows from complex weak Itô equations."""
    times = np.asarray(times, dtype=float)
    type_moments = np.asarray(type_moments)
    diffusivities = np.asarray(diffusivities)
    if len(times) < 2 or type_moments.shape[0] != len(times):
        raise ValueError("Time and moment arrays do not align")
    dt = times[1] - times[0]
    if dt <= 0 or not np.allclose(np.diff(times), dt, rtol=0, atol=dt * 1e-6):
        raise ValueError("Moment times must be uniformly spaced")
    populations = type_moments.shape[1]
    if len(diffusivities) != populations:
        raise ValueError("Diffusivity count does not match type moments")
    features = weak_features(type_moments, test_modes, force_modes)
    rows: list[np.ndarray] = []
    responses: list[float] = []
    parameter_count = populations * populations * force_modes
    for t0, t1 in intervals:
        start = int(round((t0 - times[0]) / dt))
        stop = int(round((t1 - times[0]) / dt))
        if start < 0 or stop >= len(times) or start >= stop:
            raise ValueError("Regression interval is outside moment times")
        if not (np.isclose(times[start], t0, rtol=0, atol=dt * 1e-4) and np.isclose(times[stop], t1, rtol=0, atol=dt * 1e-4)):
            raise ValueError("Regression interval endpoints must be observed times")
        integrated_features = _integrate_uniform(features, dt, start, stop)
        integrated_moments = _integrate_uniform(np.conj(type_moments[:, :, 1 : test_modes + 1]), dt, start, stop)
        for a in range(populations):
            for j in range(1, test_modes + 1):
                response = (
                    np.conj(type_moments[stop, a, j] - type_moments[start, a, j])
                    + diffusivities[a] * j * j * integrated_moments[a, j - 1]
                )
                row = np.zeros(parameter_count, dtype=complex)
                for b in range(populations):
                    for q in range(force_modes):
                        row[(a * populations + b) * force_modes + q] = integrated_features[a, j - 1, b, q]
                rows.extend((row.real, row.imag))
                responses.extend((float(response.real), float(response.imag)))
    return np.asarray(rows), np.asarray(responses)


def fit_ridge(
    design: np.ndarray,
    response: np.ndarray,
    *,
    populations: int,
    force_modes: int,
    relative_penalty: float = 1e-4,
    rank_tolerance: float = 1e-8,
) -> RidgeResult:
    """Column-scaled SVD ridge; penalty is relative to largest singular value."""
    design = np.asarray(design, dtype=float)
    response = np.asarray(response, dtype=float)
    if design.ndim != 2 or response.shape != (design.shape[0],):
        raise ValueError("Incompatible design and response")
    if design.shape[1] != populations * populations * force_modes or relative_penalty < 0:
        raise ValueError("Invalid parameter count or penalty")
    column_norms = np.linalg.norm(design, axis=0)
    scales = np.where(column_norms > 0, column_norms, 1.0)
    normalized = design / scales
    u, singular_values, vt = np.linalg.svd(normalized, full_matrices=False)
    largest = singular_values[0] if singular_values.size else 0.0
    rank = int(np.sum(singular_values > rank_tolerance * largest)) if largest else 0
    condition = float(largest / singular_values[-1]) if rank == design.shape[1] and rank else float("inf")
    penalty = relative_penalty * largest * largest
    weights = np.divide(
        singular_values,
        singular_values * singular_values + penalty,
        out=np.zeros_like(singular_values),
        where=(singular_values > rank_tolerance * largest) & ((singular_values * singular_values + penalty) > 0),
    )
    scaled_coefficients = vt.T @ (weights * (u.T @ response))
    coefficients = (scaled_coefficients / scales).reshape(populations, populations, force_modes)
    residual = float(np.linalg.norm(design @ coefficients.ravel() - response) / max(np.linalg.norm(response), 1e-15))
    return RidgeResult(coefficients, singular_values, rank, condition, residual)


def make_disjoint_intervals(window_times: np.ndarray, steps_per_interval: int) -> list[tuple[float, float]]:
    if steps_per_interval < 1:
        raise ValueError("steps_per_interval must be positive")
    return [
        (float(window_times[start]), float(window_times[start + steps_per_interval]))
        for start in range(0, len(window_times) - steps_per_interval, steps_per_interval)
    ]


def append_systems(systems: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    if not systems:
        raise ValueError("At least one system is needed")
    return np.vstack([item[0] for item in systems]), np.concatenate([item[1] for item in systems])
