"""Randomize initial type assignment while retaining every pooled starting position.

Paired against the published rotor with identical diffusion, seeds, force law,
model family, eight fitting paths and three independent test paths.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from .directional_mixtures import block_moments
from .inverse_populations_nd import fejer_density_nd, integer_grid, simulate_moments_nd
from .periodic_wasserstein import labeled_wasserstein1
from .moving_2d import (
    BLOCK, N, fit_fields, model, pair_blocks, physical_inputs, scoring_density_maps,
    weak_design, window_means,
)
from .planar_support import DISPLAY_MODES, movie_density_grid


def permuted_positions(positions, seed):
    """Reuse the same pooled sample with a seeded permutation of type assignments."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2077]))
    return positions[rng.permutation(len(positions))]


def initial_moments(positions):
    phases = positions.reshape(3, N//3, 2) @ DISPLAY_MODES.T
    return np.exp(-1j*phases).sum(axis=1)/N


def overlap(moments):
    density = fejer_density_nd(moments, DISPLAY_MODES, movie_density_grid())
    density = np.maximum(density, 0)
    conditional = density / density.sum(axis=(-1, -2), keepdims=True)
    return float(np.mean([np.minimum(conditional[a], conditional[b]).sum()
                          for a, b in combinations(range(3), 2)]))


def score(truth, estimate):
    errors, baseline = [], []
    for target, fitted in scoring_density_maps(truth, estimate):
        equal_split = np.repeat(target.sum(axis=0, keepdims=True)/3, 3, axis=0)
        errors.append(labeled_wasserstein1(target, fitted))
        baseline.append(labeled_wasserstein1(target, equal_split))
    return dict(separation_w1=errors, equal_split_w1=baseline,
                mean_separation_w1=float(np.mean(errors)), mean_equal_split_w1=float(np.mean(baseline)))


def mixed_path(task):
    split, index, seed = task
    spec = model("p3_rotor")
    args = physical_inputs(spec, seed, split, index)
    start = args["initial_positions"]
    args["initial_positions"] = permuted_positions(start, seed)
    original, randomized = initial_moments(start), initial_moments(args["initial_positions"])
    np.testing.assert_allclose(original.sum(axis=0), randomized.sum(axis=0), atol=1e-14)
    observed = integer_grid(2, 4)
    path = simulate_moments_nd(modes=observed, **args)
    t, recovered, total = block_moments(path.times, path.total, observed, DISPLAY_MODES,
                                       spec["masses"], spec["tensors"], N, BLOCK)
    oracle = window_means(path)
    np.testing.assert_allclose(recovered.sum(axis=1), total, atol=1e-13)
    np.testing.assert_allclose(oracle.sum(axis=1), total, atol=1e-13)
    diagnostics = dict(seed=int(seed), original_overlap=overlap(original), mixed_overlap=overlap(randomized))
    print(f"Computed mixed {split} path {index+1} (seed {seed})", flush=True)
    if split == "fit":
        return diagnostics, weak_design(t, recovered, spec), weak_design(t, oracle, spec)
    return diagnostics, score(pair_blocks(oracle), pair_blocks(recovered))


def evaluate_kernel(x, y):
    spec = model("p3_rotor")
    weights, selected, fitted, kernel_error = fit_fields(np.asarray(x), np.asarray(y), spec)
    true = spec["truth_coefficients"]
    averaged = np.einsum("b,abhd->ahd", spec["masses"], true)
    averaged_error = np.einsum("b,abhd->ahd", spec["masses"], fitted-true)
    sv = np.linalg.svd(np.asarray(x).reshape(-1, 18), compute_uv=False)
    return dict(relative_kernel_error=kernel_error,
                source_averaged_kernel_error=float(np.linalg.norm(averaged_error) / np.linalg.norm(averaged)),
                fit_family=selected["family"], penalty=selected["penalty"],
                weak_design_singular_values=sv.tolist(), fitted_weights=weights.reshape(-1, 2).tolist())


def run(workers, reference):
    archive = reference / "observations.npz"
    with np.load(archive) as z:
        separated_fit = evaluate_kernel(z["design"], z["response"])
        separated_test = [score(truth, estimate) for truth, estimate in zip(z["truth"], z["separated"])]
        tasks = [(split, i, int(v)) for split in ("fit", "test") for i, v in enumerate(z[f"{split}_seeds"])]
    paper = json.loads((archive.parent/"metrics.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(separated_fit["relative_kernel_error"], paper["kernel_relative_l2"], atol=1e-10)
    np.testing.assert_allclose([p["separation_w1"] for p in separated_test],
                               [p["separated_w1"] for p in paper["paths"]], atol=1e-9)
    if workers == 1:
        processed = [mixed_path(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            processed = list(pool.map(mixed_path, tasks))

    fitting = [p for task, p in zip(tasks, processed) if task[0]=="fit"]
    heldout = [p for task, p in zip(tasks, processed) if task[0]=="test"]
    mixed_fit = evaluate_kernel(*zip(*(p[1] for p in fitting)))
    oracle_fit = evaluate_kernel(*zip(*(p[2] for p in fitting)))
    return dict(case="rotor_initial_label_permutation", n_particles=N, dt=.000125, horizon=2.,
                permutation_seed_component=2077, initial_overlap="Mean pairwise overlap of B=3 Fejer-smoothed conditional maps on 80x80 grid",
                density_metric="Mean within-type periodic W1 (radians), 20x20, over eight benchmark checkpoints",
                kernel_metric="Pooled full-domain relative L2",
                fit_diagnostics=[p[0] for p in fitting], test_diagnostics=[p[0] for p in heldout],
                original_fit=separated_fit, mixed_fit=mixed_fit, mixed_labeled_fit=oracle_fit,
                original_tests=separated_test, mixed_tests=[p[1] for p in heldout])


def main(project_root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reference", type=Path, default=project_root / "results" / "2d" / "p3_rotor",
                        help="Folder with original rotor observations.npz and metrics.json")
    parser.add_argument("--output", type=Path, default=project_root / "outputs" / "mixed_rotor" / "metrics.json")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if (args.output.resolve().is_relative_to((project_root / "results").resolve())
            or args.output.resolve().is_relative_to(args.reference.resolve())):
        parser.error("--output must be outside the reference results directory")
    for name in ("observations.npz", "metrics.json"):
        if not (args.reference / name).is_file():
            parser.error(f"Missing {args.reference / name}")
    result = run(args.workers, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for arm, label in (("original", "Original"), ("mixed", "Mixed")):
        error = result[arm+"_fit"]["relative_kernel_error"]
        separation = np.mean([x["mean_separation_w1"] for x in result[arm+"_tests"]])
        print(f"{label}: separation W1 {separation:.4f} rad, relative kernel error {error:.2%}")
    print(args.output.resolve())
