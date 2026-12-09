"""Three-dimensional simulator, directional separation and weak kernel regression."""
import hashlib
import json
import os

import numpy as np

from .directional_mixtures import (
    block_moments, mixing_matrix, null_basis, tensor_pair_geometry, weak_system,
)
from .fit_3d import fit_paths, quadratic
from .inverse_populations_nd import integer_grid, oracle_window_averages_nd, simulate_moments_nd


BOUNDS = np.array([[0.2, 0.6], [0.6, 1.0], [1.0, 1.4], [1.4, 1.8]])
COUNTS = (3, 5, 6, 7)
CASES = ("shared_shape", "vector_mix")
N, DT, HORIZON, BLOCK = 1050, 0.00025, 2.0, 0.025
FIT_SEEDS = tuple(range(3126045, 3126051))
TEST_SEEDS = tuple(range(3226045, 3226049))
MODES = integer_grid(3, 2)
TESTS = np.array([k for k in integer_grid(3, 1) if tuple(k) > tuple(-k)])
WAVES = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, -1]])
WEIGHTS = np.array([1., .9, .8, .5, .45, .4])


def density_metrics(estimate, truth, modes):
    """Relative L2 errors by Parseval's identity after tensor Fejer smoothing."""
    weights = np.prod(1 - np.abs(modes) / (np.max(abs(modes), axis=0) + 1), axis=1)
    nonzero = np.any(modes != 0, axis=1)
    weighted_truth = truth * weights
    error = (estimate - truth) * weights
    return {
        "density_error": float(np.linalg.norm(error) / max(np.linalg.norm(weighted_truth), 1e-15)),
        "nonconstant_density_error": float(np.linalg.norm(error[..., nonzero])
                                          / max(np.linalg.norm(weighted_truth[..., nonzero]), 1e-15)),
        "type_nonzero_moment_rmse": float(np.sqrt(np.mean(abs((estimate-truth)[..., nonzero])**2))),
    }


def diffusion_setup(populations):
    """Known tensors; types 5--7 supply independent xy, xz and yz contrasts."""
    diagonal = ((0.04, 0.04, 0.04), (0.28, 0.06, 0.10),
                (0.10, 0.28, 0.06), (0.06, 0.10, 0.28))
    tensors = [np.diag(values) for values in diagonal]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        tensor = 0.16 * np.eye(3)
        tensor[i, j] = tensor[j, i] = 0.11
        tensors.append(tensor)
    return np.array(tensors[:populations])


def shared_shape():
    """A fixed radial combination of the six vector-valued sine modes."""
    return WEIGHTS[:, None] * WAVES / np.linalg.norm(WAVES, axis=1)[:, None]


def kernel_truth(case, populations):
    """Generating sine coefficients indexed by (target, source, wave, axis)."""
    # Shared seeds keep every smaller population system an exact submatrix.
    rng = np.random.default_rng(3168)
    strength = rng.uniform(0.4, 0.9, (7, 7)) * rng.choice([-1, 1], (7, 7))
    np.fill_diagonal(strength, -1.8)
    strength[:4, :4] = [[-1.8, -0.65, 0.45, -0.50], [0.55, -1.6, -0.85, 0.60],
                        [-0.70, 0.40, -1.9, -0.75], [0.65, -0.45, 0.55, -1.7]]
    strength = strength[:populations, :populations]
    if case == "shared_shape":
        return strength[:, :, None, None] * shared_shape()
    if case != "vector_mix":
        raise ValueError(f"Unknown kernel family: {case}")
    direction = WAVES / np.linalg.norm(WAVES, axis=1)[:, None]
    transverse = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction), axis=1)])
    transverse /= np.linalg.norm(transverse, axis=1)[:, None]
    other = np.cross(direction, transverse)
    a, b, q = np.indices((populations, populations, len(WAVES)))
    amplitude = strength[:, :, None] * WEIGHTS * (1 + 0.25 * np.sin(0.7*a + 1.1*b + 0.8*q))
    return amplitude[..., None] * (
        direction + 0.35 * np.cos(a + 2*b + q)[..., None] * transverse
        + 0.25 * np.sin(2*a - b + 0.7*q)[..., None] * other
    )


def design_audit(tensors):
    """Check that observed Fourier pairs span all type contrasts at every mode."""
    signatures = mixing_matrix(tensors)
    contrast = null_basis(len(tensors))
    conditions = []
    for k in MODES:
        if tuple(k) <= tuple(-k):
            continue
        _, geometry, _ = tensor_pair_geometry(k, MODES)
        design = geometry @ signatures[1:] @ contrast
        if np.linalg.matrix_rank(design) != len(tensors) - 1:
            raise ValueError(f"Insufficient observed pairs at {k}")
        conditions.append(np.linalg.cond(design))
    return dict(signature_rank=int(np.linalg.matrix_rank(signatures)),
                diagonal_rank=int(np.linalg.matrix_rank(signatures[:4])),
                signature_condition=float(np.linalg.cond(signatures)),
                worst_pair_design_condition=float(max(conditions)))


def regression_statistics(times, moments, tensors, case):
    """Compress the weak equations to one Gram block per target type."""
    design, response = weak_system(times, moments, MODES, tensors, TESTS, WAVES, by_target=True)
    if case == "shared_shape":
        count = len(tensors)
        design = design.reshape(count, design.shape[1], count, -1) @ shared_shape().ravel()
    transpose = design.transpose(0, 2, 1)
    return dict(gram=transpose @ design, rhs=(transpose @ response[:, :, None])[:, :, 0],
                yy=np.sum(response * response))


def protocol(case, populations):
    """Record all settings needed to reproduce a seeded simulation."""
    return dict(version=1, case=case, populations=populations, particles=N, dt=DT, horizon=HORIZON,
                block=BLOCK, diffusion=diffusion_setup(populations).tolist(), waves=WAVES.tolist(),
                generating_coefficients=kernel_truth(case,populations).tolist(), bounds=BOUNDS.tolist(),
                tests=TESTS.tolist(), modes=MODES.tolist(), initial_concentration=1.4,
                fit_seeds=FIT_SEEDS, test_seeds=TEST_SEEDS)


def prepare_path(case, populations, seed, folder, fingerprint):
    """Persist weak fit statistics and time-averaged truth/estimate for one path."""
    cache = folder / f"path_{seed}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved["protocol"]) != fingerprint:
                raise ValueError(f"Cached settings do not match at {cache}")
        return
    masses = np.full(populations,1/populations)
    tensors = diffusion_setup(populations)
    phases = np.random.default_rng(seed+2000003).uniform(-np.pi,np.pi,(populations,3))
    paths = simulate_moments_nd(n_particles=N, final_time=HORIZON, dt=DT, modes=MODES,
                                fractions=masses, diffusivities=tensors, kernel_coefficients=kernel_truth(case,populations),
                                force_wavevectors=WAVES, phases=phases, seed=seed, initial_concentration=1.4)
    times, inferred, total = block_moments(paths.times,paths.total,MODES,MODES,masses,tensors,N,BLOCK)
    stats = regression_statistics(times,inferred,tensors,case)
    # Only the validation/control branch has access to the labeled population histories.
    n = round(BLOCK/DT)
    labeled = oracle_window_averages_nd(paths,spatial_modes=MODES,window_steps=n,stride_steps=n)
    oracle = regression_statistics(times,labeled,tensors,case)
    def windows(states):
        return np.stack([states[(times>=lo)&(times<hi)].mean(axis=0) for lo,hi in BOUNDS])
    tmp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, protocol=fingerprint, **stats, **{"oracle_"+k:v for k,v in oracle.items()},
                        estimate=windows(inferred), truth=windows(labeled),
                        total_error=np.max(abs(inferred.sum(axis=1)-total)))
    tmp.replace(cache)


def prepare(case, populations, output):
    """Simulate or reuse each seed with a matching protocol fingerprint."""
    folder = output / f"p{populations}" / case
    folder.mkdir(parents=True, exist_ok=True)
    config = protocol(case,populations)
    fingerprint = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    audit = design_audit(diffusion_setup(populations))
    print(f"{populations} types, {case}: signature rank {audit['signature_rank']}",flush=True)
    for seed in FIT_SEEDS+TEST_SEEDS:
        print(f"  Path {seed}",flush=True)
        prepare_path(case,populations,seed,folder,fingerprint)
    return folder


def evaluate_case(case, populations, folder):
    """Fit observed and oracle controls, then evaluate on held-out paths."""
    def load(seed):
        with np.load(folder / f"path_{seed}.npz") as data:
            return dict(data)

    def statistics(path, prefix=""):
        return tuple(path[prefix+name] for name in ("gram","rhs","yy"))

    fit = [load(seed) for seed in FIT_SEEDS]
    systems = [statistics(path) for path in fit]
    oracle_systems = [statistics(path,"oracle_") for path in fit]
    pair_shape = (populations**2,WAVES.size)
    models = {"ridge":fit_paths(systems,"ridge",pair_shape)}
    if case == "vector_mix":
        models["shared_patterns"] = fit_paths(systems,"shared_patterns",pair_shape)
    oracle = fit_paths(oracle_systems,"ridge",pair_shape)
    oracle_patterns = (fit_paths(oracle_systems,"shared_patterns",pair_shape)
                       if case == "vector_mix" else None)
    test = [load(seed) for seed in TEST_SEEDS]
    true = kernel_truth(case,populations)
    test_gram = sum(path["oracle_gram"] for path in test)
    if case == "shared_shape":
        shape = shared_shape().ravel()
        truth_weights = true.reshape(populations,populations,-1) @ shape / (shape@shape)
    else:
        truth_weights = true.reshape(populations,-1)
    def score(model):
        w, tuning = model
        coeff = w[:,:,None,None]*shared_shape() if case == "shared_shape" else w.reshape(true.shape)
        delta = w-truth_weights
        return dict(kernel_error=float(np.linalg.norm(coeff-true)/np.linalg.norm(true)),
                    heldout_drift_error=float(np.sqrt(quadratic(test_gram,delta)/quadratic(test_gram,truth_weights))),
                    coefficients=coeff.tolist(), tuning=tuning)
    densities = [density_metrics(path["estimate"],path["truth"],MODES) for path in test]
    result = dict(protocol=protocol(case,populations), audit=design_audit(diffusion_setup(populations)),
                  density_by_path=densities, mean_density=float(np.mean([d["density_error"] for d in densities])),
                  nonconstant_density=float(np.mean([d["nonconstant_density_error"] for d in densities])),
                  density_per_type=[float(np.mean([density_metrics(path["estimate"][:,a],path["truth"][:,a],MODES)
                                                    ["density_error"] for path in test])) for a in range(populations)],
                  max_aggregate_error=float(max(path["total_error"] for path in fit+test)),
                  models={name:score(model) for name,model in models.items()}, labeled_ridge=score(oracle))
    if oracle_patterns is not None:
        result["labeled_shared_patterns"] = score(oracle_patterns)
    metrics = folder / "metrics.json"
    staging = metrics.with_suffix(f".{os.getpid()}.tmp")
    staging.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(metrics)
    print(f"  Density {result['mean_density']:.2%}, ridge kernel {result['models']['ridge']['kernel_error']:.2%}",
          flush=True)
    return result
