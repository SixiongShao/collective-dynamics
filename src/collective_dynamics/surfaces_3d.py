"""Build comparable 3D isosurfaces from the benchmark's saved Fourier moments."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .inverse_populations_nd import fejer_density_nd


@dataclass
class DensitySurfaces:
    truth: list[np.ndarray]
    estimate: list[np.ndarray]
    origin: np.ndarray
    level: float
    true_centers: np.ndarray
    estimated_centers: np.ndarray


# Binary corner order (x,y,z). These six tetrahedra share the 000--111
# diagonal and agree on the triangulation of every neighboring cube face.
_CORNERS = np.array(list(product((0, 1), repeat=3)))
_TETS = ((0, 4, 6, 7), (0, 4, 5, 7), (0, 2, 6, 7),
         (0, 2, 3, 7), (0, 1, 5, 7), (0, 1, 3, 7))


def _mesh(volume, level, axis):
    """Linearly interpolate the level within each intersected grid tetrahedron."""
    cells = len(axis) - 1
    values = np.stack([volume[x:x+cells, y:y+cells, z:z+cells]
                       for x, y, z in _CORNERS], axis=-1)
    active = (values.min(axis=-1) < level) & (values.max(axis=-1) >= level)
    indices = np.argwhere(active)
    step = axis[1] - axis[0]
    positions = axis[0] + step * (indices[:, None, :] + _CORNERS)
    values = values[active]
    triangles = []

    for tet in _TETS:
        val = values[:, tet]
        pos = positions[:, tet, :]
        code = (val >= level) @ np.array([1, 2, 4, 8])
        for shape in np.unique(code):
            if shape in (0, 15):
                continue
            mask = (shape & (1 << np.arange(4))) != 0
            inside, outside = np.flatnonzero(mask), np.flatnonzero(~mask)
            v, p = val[code == shape], pos[code == shape]
            outward = p[:, outside].mean(axis=1) - p[:, inside].mean(axis=1)
            if len(inside) == len(outside):
                a, b = inside
                c, d = outside
                edges = [(a, c), (b, c), (b, d), (a, d)]
                faces = ((0, 1, 2), (0, 2, 3))
            else:
                edges = list(product(inside, outside))
                faces = ((0, 1, 2),)

            vertices = []
            for a, b in edges:
                fraction = (level - v[:, a]) / (v[:, b] - v[:, a])
                vertices.append(p[:, a] + fraction[:, None] * (p[:, b] - p[:, a]))
            for face in faces:
                tri = np.stack([vertices[i] for i in face], axis=1)
                normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
                reverse = np.sum(normal*outward, axis=-1) < 0
                tri[reverse] = tri[reverse, ::-1]
                triangles.append(tri[np.linalg.norm(normal, axis=1) > 1e-12*step**2])

    return np.concatenate(triangles) if triangles else np.empty((0, 3, 3))


def density_surfaces(truth, estimate, modes, grid_size=32, peak_fraction=0.4):
    """Mesh one type across all windows using a shared absolute density threshold.

    Inputs are two (windows, modes) arrays of moments of exp(-i k.x).
    The threshold is peak_fraction times the largest density across both movies.
    Triangles and centers use the same local chart [-pi,pi]^3 in every frame.
    Add origin (and reduce modulo 2*pi) to recover physical coordinates.
    Centers are coordinatewise circular means; an undefined component is NaN.
    """
    truth, estimate, modes = np.asarray(truth), np.asarray(estimate), np.asarray(modes)
    if (truth.ndim != 2 or truth.shape != estimate.shape or not len(truth)
            or modes.shape != (truth.shape[-1], 3)):
        raise ValueError("Expected matching (windows, modes) arrays and 3D modes")
    if not (0 < peak_fraction < 1 and grid_size >= 4 and int(grid_size) == grid_size):
        raise ValueError("Use a grid of at least four cells and a fraction between 0 and 1")
    if not (np.isfinite(truth).all() and np.isfinite(estimate).all()):
        raise ValueError("Moments must be finite")
    all_windows = np.concatenate((truth, estimate))
    first_modes = []
    for direction in np.eye(3, dtype=int):
        found = np.flatnonzero((modes == direction).all(axis=1))
        if len(found) != 1:
            raise ValueError("Each positive coordinate unit mode is required")
        first_modes.append(found[0])
    first = all_windows[:, first_modes]
    phase = np.where(np.abs(first) > 1e-14, -np.angle(first), np.nan)
    if not np.isfinite(phase[0]).all():
        raise ValueError("The first truth window must define a circular center")
    origin = np.mod(phase[0], 2*np.pi)
    centers = (phase - origin + np.pi) % (2*np.pi) - np.pi

    axis = np.linspace(-np.pi, np.pi, int(grid_size)+1)
    n = len(axis)
    density = np.empty((len(all_windows), n, n, n))
    # Batch x slices to limit the memory used by the complex Fourier basis.
    for start in range(0, n, 4):
        chunk = slice(start, start+4)
        local = np.stack(np.meshgrid(axis[chunk], axis, axis, indexing="ij"), axis=-1)
        density[:, chunk] = fejer_density_nd(all_windows, modes, local + origin)
    level = float(peak_fraction*density.max())
    meshes = [_mesh(volume, level, axis) for volume in density]
    count = len(truth)
    return DensitySurfaces(meshes[:count], meshes[count:], origin, level,
                           centers[:count], centers[count:])
