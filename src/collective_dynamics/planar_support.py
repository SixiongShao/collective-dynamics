"""Planar observation grid and positive forecast initialization."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .inverse_populations_nd import TWO_PI, integer_grid


DISPLAY_MODES = integer_grid(2, 3)
TESTS = np.array([[1, 0], [0, 1], [1, 1], [1, -1], [2, 0],
                  [0, 2], [2, 1], [1, 2], [2, -1], [1, -2]])


def benchmark_diffusion(populations):
    """The ordered type signatures of the three- and four-type benchmarks."""
    tensors = [np.diag(row) for row in ((.03, .03), (.27, .06), (.30, .30))]
    if populations == 4:
        tensors.append(np.array([[.18, .12], [.12, .18]]))
    elif populations != 3:
        raise ValueError("Expected three or four populations")
    return np.asarray(tensors)


def fit_initial_grid(first_separated, initial_total, masses):
    """Fit a positive grid distribution per type from the early low modes.

    The window estimates give the type contrasts. Allocate the change from the
    window-average total to the t=0 total in proportion to the known masses.
    Fit the resulting conditional low moments on a periodic grid by regularized
    maximum entropy. This avoids both sampling a negative Fourier polynomial and
    applying the display taper twice. No labeled samples or true starting law enter.
    """
    moments = first_separated + masses[:, None] * (initial_total - first_separated.sum(axis=0))
    kx, ky = DISPLAY_MODES.T
    keep = (np.maximum(abs(kx), abs(ky)) <= 2) & ((kx > 0) | ((kx == 0) & (ky > 0)))
    side = 48
    spacing = TWO_PI / side
    axis = (np.arange(side) + 0.5) * spacing
    cells = np.stack(np.meshgrid(axis, axis, indexing="xy"), axis=-1).reshape(-1, 2)
    phase = cells @ DISPLAY_MODES[keep].T
    features = np.column_stack((np.cos(phase), -np.sin(phase)))
    probabilities = []
    for mass, row in zip(masses, moments):
        conditional = row[keep] / mass
        target = np.r_[conditional.real, conditional.imag]

        def objective(theta):
            logits = features @ theta
            normalizer = logsumexp(logits)
            weights = np.exp(logits - normalizer)
            # Soft moment matching remains well defined for noisy, infeasible targets.
            regularization = 0.01
            loss = normalizer - target @ theta + regularization * (theta @ theta) / 2
            return loss, weights @ features - target + regularization * theta

        fitted = minimize(objective, np.zeros_like(target), jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 400})
        if not fitted.success:
            raise RuntimeError(f"Initial density moment fit failed: {fitted.message}")
        logits = features @ fitted.x
        probabilities.append(np.exp(logits - logsumexp(logits)))
    return cells, spacing, np.stack(probabilities)

def movie_density_grid():
    axis = (np.arange(80) + .5) * TWO_PI / 80
    return np.stack(np.meshgrid(axis, axis, indexing="xy"), axis=-1)
