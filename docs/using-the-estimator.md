# Using the estimator with a density movie

Work on a periodic box of side $2\pi$ in each coordinate. Use the same spatial and time units for the diffusion tensors and the observations. The first stage requires consecutive observations of the same finite population at uniform times. A fresh sample of unrelated particles at each time has a different fluctuation law.

## Input arrays

| Name | Shape | Meaning |
|---|---|---|
| `times` | (frames,) | Equally spaced frame times |
| `observed_modes` | (observed frequencies, dimension) | Signed integer wavevectors in the same order as the columns of `total` |
| `total` | (frames, observed frequencies) | Complex empirical Fourier moments of the pooled population, with the zero mode equal to one |
| `fractions` | (types,) | Known positive type fractions summing to one |
| `tensors` | (types, dimension, dimension) | Known symmetric positive semidefinite diffusion tensors |
| `n_particles` | scalar | Number of observed particles |

For unordered positions `points` of shape (particles, dimension) in a frame, its row is `np.exp(-1j * (points @ observed_modes.T)).mean(axis=0)`. Ordering the particles differently leaves that row unchanged. For a density on a grid, compute the same integral using normalized cell **masses** and their positions. Camera noise, changing sample size, and different sampling grids require their own observation model.

## Recover type moments, then form the force equations

This snippet uses the planar rotor's frequency and time settings as an example. Supply the arrays above from your movie. Use at least 0.35 time units of data, with a whole number of 0.025-wide short blocks, for these settings.

~~~python
import numpy as np
from collective_dynamics.directional_mixtures import block_moments, weak_system
from collective_dynamics.inverse_populations_nd import integer_grid, fejer_density_nd

observed_modes = integer_grid(2, 4)  # Must match the order used to build total.
retained = integer_grid(2, 3)
centers, type_moments, block_totals = block_moments(
    times, total, observed_modes, retained, fractions, tensors, n_particles, 0.025,
)
# type_moments[block, type, frequency]; each type's zero mode is its mass.
np.testing.assert_allclose(type_moments.sum(axis=1), block_totals, atol=1e-12)

axis = (np.arange(80) + 0.5) * 2 * np.pi / 80
points = np.stack(np.meshgrid(axis, axis, indexing="xy"), axis=-1)
first_density = fejer_density_nd(type_moments[0], retained, points)

probes = np.array([[1, 0], [0, 1], [1, 1]])
waves = np.array([[1, 0], [0, 1]])
X, y = weak_system(
    centers, type_moments, retained, tensors, probes, waves,
    duration=0.35, stride=0.15,
)
~~~

Each column of `X` represents a sine force at one wavevector, acting in one coordinate from a source type on a target type. The flattened order is **target, source, wave, coordinate**. Real and imaginary measurements occupy separate rows. Use enough observed mode pairs to separate all type contrasts at each retained frequency. The retained grid must also contain the frequencies in the force features, including the sums and differences of probes and force waves.

To fit a free vector coefficient at each wave, stack the rows from independent movies. For a positive penalty $\lambda$, solve the augmented least-squares system:

~~~python
penalty = 1e-4  # Illustrative absolute penalty; select using held-out paths.
p = X.shape[1]
augmented = np.vstack((X, np.sqrt(penalty) * np.eye(p)))
rhs = np.concatenate((y, np.zeros(p)))
c = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
c = c.reshape(len(fractions), len(fractions), len(waves), 2)
~~~

The fitted law is $K_{ab}(r)=\sum_q c_{abq}\sin(q\cdot r)$, with vector coefficients. The published rotor projects these columns onto radial and transverse fields and selects the penalty and sharing constraint by holding out entire paths. Use [the planar implementation](../src/collective_dynamics/moving_2d.py) for that particular model. The [3D implementation](../src/collective_dynamics/fit_3d.py) also supports a shared-pattern estimator for a larger coefficient space.

Choose short blocks long enough to estimate covariance, and short enough to retain the temporal resolution you need. Longer regression windows should capture sustained movement while preserving distinct configurations. Inspect the singular values of the force design: fitting a movie accurately does not by itself identify every pairwise force.
