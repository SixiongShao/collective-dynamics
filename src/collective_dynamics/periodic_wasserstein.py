"""Label-preserving Wasserstein-1 on a square torus of side 2*pi."""

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix


@lru_cache(maxsize=4)
def _torus_cost(side):
    """Euclidean geodesic distance in radians between all periodic cell centers."""
    y, x = np.indices((side, side)).reshape(2, -1)
    dx = np.abs(x[:, None] - x)
    dy = np.abs(y[:, None] - y)
    return (2 * np.pi / side) * np.hypot(np.minimum(dx, side - dx), np.minimum(dy, side - dy))


def _type_histograms(maps, side):
    """Clip negative cells, pool fine-cell masses, then normalize within type."""
    types, height, width = maps.shape
    if height != width or side < 1 or height % side:
        raise ValueError("The transport grid must evenly divide the square density grid")
    if not np.isfinite(maps).all():
        raise ValueError("Density maps must be finite")
    block = height // side
    # Fine cells have equal area, so their common area cancels on normalization.
    pooled = np.maximum(maps, 0).reshape(types, side, block, side, block).sum(axis=(2, 4))
    pooled = pooled.reshape(types, side * side)
    totals = pooled.sum(axis=1)
    if np.any(totals <= 0):
        raise ValueError("Every labeled density needs positive mass")
    return pooled / totals[:, None], totals


def _transport_cost(first, second, distances):
    # With a metric ground cost, mass shared at a site can stay there at zero
    # cost. Only ship the surplus to the deficit. This is the exact discrete W1.
    difference = first - second
    source = np.flatnonzero(difference > 0)
    target = np.flatnonzero(difference < 0)
    supply, demand = difference[source], -difference[target]
    moved = supply.sum()
    if moved < 10 * np.finfo(float).eps:
        return 0.0
    cost = distances[np.ix_(source, target)]
    ns, nt = cost.shape
    # Each shipment variable occurs in one supply and one demand constraint.
    rows = np.column_stack((np.repeat(np.arange(ns), nt), ns + np.tile(np.arange(nt), ns))).ravel()
    constraints = csc_matrix((np.ones(len(rows)), rows, np.arange(0, len(rows) + 1, 2)),
                             shape=(ns + nt, ns * nt))
    balance = np.r_[supply / moved, demand / demand.sum()]
    result = linprog(cost.ravel(), A_eq=constraints, b_eq=balance, bounds=(0, None),
                     method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                              "dual_feasibility_tolerance": 1e-9})
    if not result.success:
        raise RuntimeError(f"Periodic optimal transport failed: {result.message}")
    return moved * result.fun


def labeled_wasserstein1(truth, estimate, grid_size=20):
    """Minimum average within-type transport distance in radians, for one frame.

    Inputs are (types, y, x) density maps on a uniform periodic grid. W1 is
    computed separately on the conditional distributions, then averaged using
    the reference type masses. The benchmarks enforce those masses exactly.
    The default pools each 4-by-4 block of an 80-by-80 map to its center and
    solves the unregularized transport problem on the resulting 20-by-20 grid.
    """
    truth = np.asarray(truth, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    if truth.ndim != 3 or truth.shape != estimate.shape or truth.shape[0] == 0:
        raise ValueError("Expected matching nonempty (types, y, x) density maps")
    reference, masses = _type_histograms(truth, grid_size)
    candidate, _ = _type_histograms(estimate, grid_size)
    distances = _torus_cost(grid_size)
    by_type = [_transport_cost(a, b, distances) for a, b in zip(reference, candidate)]
    return float(np.average(by_type, weights=masses))
