"""Fit 3D weak interaction laws using sufficient statistics from whole paths.

The common-shape model fits one strength per ordered pair. Flexible models
fit six vector sine coefficients per pair and can share learned spatial
patterns across pairs using a nuclear-norm penalty.
"""
import numpy as np


RIDGE_GRID = (0.0, 0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0)
NUCLEAR_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0)


def quadratic(gram, weights):
    """Squared fitted response norm across target-specific Gram blocks."""
    predicted = (gram @ weights[..., None])[..., 0]
    return float(np.sum(weights * predicted))


def _shared_patterns(gram, rhs, grid, pair_shape):
    """Accelerated proximal gradient with singular-value soft thresholding."""
    lipschitz = float(np.linalg.eigvalsh(gram)[:, -1].max())
    if lipschitz == 0:
        return [np.zeros_like(rhs) for _ in grid]
    critical = np.linalg.norm(rhs.reshape(pair_shape), 2)
    solutions = []
    for relative_penalty in grid:
        threshold = relative_penalty * critical / lipschitz
        guess = np.zeros_like(rhs)
        previous = guess.copy()
        acceleration = 1.0
        for _ in range(3500):
            gradient = (gram @ guess[..., None])[..., 0] - rhs
            step = (guess - gradient / lipschitz).reshape(pair_shape)
            u, singular, vh = np.linalg.svd(step, full_matrices=False)
            current = ((u * np.maximum(singular - threshold, 0)) @ vh).reshape(rhs.shape)
            delta = current - previous
            if np.linalg.norm(delta) < 1e-8 * max(1.0, np.linalg.norm(current)):
                break
            next_acceleration = (1 + np.sqrt(1 + 4 * acceleration**2)) / 2
            guess = current + (acceleration - 1) / next_acceleration * delta
            previous, acceleration = current, next_acceleration
        solutions.append(current)
    return solutions


def fit_grid(stats, method, grid, pair_shape):
    """Solve all penalties from target-specific (X'X, X'y, y'y)."""
    gram, rhs, _ = stats
    if method == "shared_patterns":
        return _shared_patterns(gram, rhs, grid, pair_shape)
    if method != "ridge":
        raise ValueError(f"Unknown regression method {method}")
    diagonal = np.diagonal(gram, axis1=1, axis2=2)
    scale = np.sqrt(np.where(diagonal > 0, diagonal, 1.0))
    normalized = gram / (scale[:, :, None] * scale[:, None, :])
    values, vectors = np.linalg.eigh(normalized)
    largest = float(values.max())
    keep = values > 1e-12 * largest
    projected = (vectors.swapaxes(1, 2) @ (rhs / scale)[..., None])[..., 0]
    solutions = []
    for penalty in grid:
        weights = np.divide(projected, values + largest * penalty,
                            out=np.zeros_like(rhs), where=keep)
        solutions.append((vectors @ weights[..., None])[..., 0] / scale)
    return solutions


def fit_paths(paths, method, pair_shape):
    """Select a penalty by leaving out each fitting path, then refit all paths."""
    grid = NUCLEAR_GRID if method == "shared_patterns" else RIDGE_GRID
    total = tuple(np.sum(parts, axis=0) for parts in zip(*paths))
    errors = np.zeros(len(grid))
    for holdout in paths:
        remaining = tuple(all_paths - one for all_paths, one in zip(total, holdout))
        gram, rhs, yy = holdout
        for i, weights in enumerate(fit_grid(remaining, method, grid, pair_shape)):
            errors[i] += yy - 2 * np.sum(rhs * weights) + quadratic(gram, weights)
    chosen = int(np.argmin(errors))
    weights = fit_grid(total, method, [grid[chosen]], pair_shape)[0]
    info = dict(relative_penalty=float(grid[chosen]), grid=list(grid),
                validation_sse=errors.tolist())
    if method == "shared_patterns":
        gram, rhs, yy = total
        penalty = grid[chosen] * np.linalg.norm(rhs.reshape(pair_shape), 2)
        gradient = (gram @ weights[..., None])[..., 0] - rhs
        spectral = np.linalg.norm(gradient.reshape(pair_shape), 2)
        shrink = min(1.0, penalty / spectral) if spectral else 1.0
        linear = np.sum(rhs * weights)
        residual_sq = max(float(yy - 2 * linear + quadratic(gram, weights)), 0.0)
        primal = 0.5 * residual_sq + penalty * np.linalg.norm(weights.reshape(pair_shape), "nuc")
        dual = shrink * (yy - linear) - 0.5 * shrink**2 * residual_sq
        info["relative_duality_gap"] = float(max(0.0, primal - dual) / max(primal, 1e-30))
    return weights, info
