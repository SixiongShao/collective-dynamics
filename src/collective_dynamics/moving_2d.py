"""Two-stage fit and held-out forecasts for planar interacting populations."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import qmc

from .planar_support import (
    DISPLAY_MODES, TESTS, benchmark_diffusion, fit_initial_grid, movie_density_grid,
)
from .directional_mixtures import block_moments, weak_system
from .inverse_populations_nd import (TWO_PI, fejer_density_nd, integer_grid, oracle_window_averages_nd,
                                   simulate_moments_nd)
from .periodic_wasserstein import labeled_wasserstein1


DT = .000125
BLOCK = .025
WINDOW = 2 * BLOCK
DURATION = 2.
N = 960
TRAIN_PATHS = 8
TEST_PATHS = 3
CASES = ("p2_pursuit", "p3_rotor", "p4_chase", "p4_counterrotation")
WAVES = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])


def model(case):
    """Return generating parameters; the fitter only receives the spatial basis."""
    p = int(case[1])
    mass = np.full(p, 1 / p)
    tensors = (np.array([.06*np.eye(2), .25*np.eye(2)]) if p == 2 else benchmark_diffusion(p))
    harmonics = np.array([1., 1., 0., 0.])
    if case == "p2_pursuit":
        title = "Pursuit across the square"
        centers = np.array([[1.1, 1.6], [2.7, 2.4]])
        strengths = np.array([[-3.2, -3.4], [3., -3.4]])
        radial, turning = np.cos(.25), np.sin(.25)
        kappa = 5.
    elif case == "p3_rotor":
        title = "Three clouds in a vortex"
        phase = .2 + TWO_PI*np.arange(p)/p
        centers = 2.8 + 1.5*np.column_stack((np.cos(phase), np.sin(phase)))
        strengths = 4.5*np.array([[1.1, .85, 1.15], [.95, 1.05, 1.18], [1.1, .90, 1.]])
        radial, turning, kappa = -.22, 1., 6.
    elif case == "p4_chase":
        title = "Four clouds in cyclic pursuit"
        harmonics = np.array([1., .94, .20, .22])
        a = np.arange(p)
        phase = .35 + TWO_PI*a/p
        centers = np.pi + 1.25*np.column_stack((np.cos(phase), np.sin(phase)))
        strengths = -7.2*np.eye(p)
        strengths[a, (a+1) % p] = -4.5*(1+.07*np.sin(1.6*a))
        strengths[a, (a-1) % p] = 4.05
        radial, turning, kappa = 1., 0., 6.
    elif case == "p4_counterrotation":
        title = "Two pairs turning in opposite directions"
        centers = np.array([[1.45, 2.4], [1.45, 4.0], [4.55, 2.4], [4.55, 4.0]])
        strengths = 8.*np.array([[.65, 1.15, .12, -.10], [1.10, .75, -.08, .10],
                                 [.12, -.14, .70, -1.10], [-.12, .09, -1.03, .60]])
        radial, turning, kappa = 0., 1., 6.
    else:
        raise ValueError(f"Unrecognized case {case}")
    s = harmonics[:, None] * WAVES / np.linalg.norm(WAVES, axis=1)[:, None]
    basis = np.stack([s, np.column_stack([-s[:, 1], s[:, 0]])])
    coeff = strengths[:, :, None, None] * (radial*basis[0] + turning*basis[1])
    if case == "p4_counterrotation":
        diagonal = np.arange(p)
        coeff[diagonal, diagonal] = -strengths.diagonal()[:, None, None] * basis[0]
    return dict(title=title, masses=mass, tensors=tensors, centers=centers, kappa=kappa,
                harmonics=harmonics, strengths=strengths, radial=radial, turning=turning,
                truth_coefficients=coeff, basis=basis)


def physical_inputs(spec, seed, split, index):
    """Generate a seeded particle cloud; fitting paths vary centers and widths."""
    p = len(spec["masses"])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 811]))
    centers = spec["centers"].copy()
    if split == "fit":
        centers += rng.normal(0, .72, (p, 2)) + rng.uniform(-1.2, 1.2, 2)
        if index % 2:
            centers = rng.uniform(0, TWO_PI, (p, 2))
        concentration = np.column_stack((rng.uniform(1.4, 3.5, p), rng.uniform(4., 9., p)))
        swap = rng.random(p) < .5
        concentration[swap] = concentration[swap, ::-1]
    else:
        if index:
            centers += rng.normal(0, .24, (p, 2)) + rng.uniform(-.75, .75, 2)
        concentration = np.full((p, 2), spec["kappa"])
    positions = np.concatenate([rng.vonmises(c, k, size=(N//p, 2)) for c, k in zip(centers, concentration)])
    return dict(n_particles=N, final_time=DURATION, dt=DT, fractions=spec["masses"],
                diffusivities=spec["tensors"], force_wavevectors=WAVES, phases=centers,
                initial_positions=positions % TWO_PI, seed=seed, kernel_coefficients=spec["truth_coefficients"])


def window_means(path):
    """Compute labeled block averages for evaluation against separated moments."""
    n = round(BLOCK / DT)
    return oracle_window_averages_nd(path, spatial_modes=DISPLAY_MODES, window_steps=n, stride_steps=n)


def pair_blocks(moments):
    """Combine adjacent 0.025 inference blocks into 0.05 reporting windows."""
    return (moments[::2] + moments[1::2]) / 2


def weak_design(times, moments, spec):
    """Project the windowed vector sine features onto radial and transverse fields."""
    raw, response = weak_system(times, moments, DISPLAY_MODES, spec["tensors"], TESTS, WAVES,
                                duration=.35, stride=.15)
    pairs = len(spec["masses"])**2
    columns = raw.reshape(len(raw), pairs, len(WAVES), 2)
    return np.einsum("nbhd,khd->nbk", columns, spec["basis"]), response


def capture_case(case, folder):
    """Simulate eight fitting paths and three held-out paths into an NPZ archive.

    Fitting rows use only the total observed Fourier modes and known type
    signatures. Labeled held-out moments and the interaction-off control allow
    independent scoring and never enter the estimate of the interaction law.
    """
    spec = model(case)
    observed = integer_grid(2, 4)
    designs, responses, heldout = [], [], []
    # Parameter choices use separate pilot seeds. Fit/test seed ranges never overlap.
    offset = CASES.index(case) * 100
    for split, count, base in (("fit", TRAIN_PATHS, 738100), ("test", TEST_PATHS, 981100)):
        for index in range(count):
            seed = base + offset + index
            inputs = physical_inputs(spec, seed, split, index)
            path = simulate_moments_nd(modes=observed, **inputs)
            times, separated, totals = block_moments(path.times, path.total, observed, DISPLAY_MODES,
                                                      spec["masses"], spec["tensors"], N, BLOCK)
            np.testing.assert_allclose(separated.sum(axis=1), totals, atol=1e-12, rtol=0)
            if split == "fit":
                design, y = weak_design(times, separated, spec)
                designs.append(design)
                responses.append(y)
            else:
                truth = pair_blocks(window_means(path))
                total = pair_blocks(totals)
                np.testing.assert_allclose(truth.sum(axis=1), total, atol=1e-12, rtol=0)
                initial = path.total[0, np.max(abs(observed), axis=1) <= 3]
                heldout.append((pair_blocks(separated), total, truth, initial))
                if index == 0:
                    # Identical initial particle positions and Brownian increments.
                    null_inputs = dict(inputs, kernel_coefficients=np.zeros_like(spec["truth_coefficients"]))
                    null_path = simulate_moments_nd(modes=DISPLAY_MODES, **null_inputs)
                    diffusion_only = pair_blocks(window_means(null_path))
                    del null_path
            del path
            print(f"{case} {split} {index+1}/{count}", flush=True)
    estimate, total, truth, initial = (np.stack(items) for items in zip(*heldout))
    np.savez_compressed(folder / "observations.npz", design=designs, response=responses, separated=estimate,
                        total=total, truth=truth, initial_total=initial, diffusion_control=diffusion_only,
                        fit_seeds=738100+offset+np.arange(TRAIN_PATHS), test_seeds=981100+offset+np.arange(TEST_PATHS))


def _fit_gram(gram, rhs, family, penalty):
    """Fit in the physical (radial, transverse) basis. No true force enters."""
    pairs = len(rhs)//2
    ridge = penalty * np.trace(gram) / len(rhs)
    if family == "pairwise":
        return np.linalg.solve(gram + ridge*np.eye(2*pairs), rhs).reshape(pairs, 2)
    # Profile least squares over one common angle. Pair strengths have either sign,
    # so an angle and its shift by pi describe the same physical kernel family.
    g00, g11 = gram[::2, ::2], gram[1::2, 1::2]
    cross = gram[::2, 1::2] + gram[1::2, ::2]
    rhs0, rhs1 = rhs[::2], rhs[1::2]
    def at_angle(phi):
        c, s = np.cos(phi), np.sin(phi)
        b = c*rhs0 + s*rhs1
        a = np.linalg.solve(c*c*g00 + s*s*g11 + c*s*cross + ridge*np.eye(pairs), b)
        return -float(b @ a), a
    angles = np.arange(36)*np.pi/36
    center = angles[np.argmin([at_angle(v)[0] for v in angles])]
    opt = minimize_scalar(lambda v: at_angle(v)[0], method="bounded",
                          bounds=(center - np.pi/36, center + np.pi/36))
    return at_angle(opt.x)[1][:, None] * np.array([np.cos(opt.x), np.sin(opt.x)])


def fit_kernel(designs, responses):
    """Choose family and penalty by holding out each complete fitting path once."""
    x = designs.reshape(len(designs), designs.shape[1], -1)
    grams = x.transpose(0, 2, 1) @ x
    rhs = np.einsum("ntq,nt->nq", x, responses)
    gram, b = grams.sum(axis=0), rhs.sum(axis=0)
    trials = []
    for family in ("common_angle", "pairwise"):
        for penalty in (1e-6, .0001, .002, .02):
            errors = []
            for j in range(len(x)):
                weights = _fit_gram(gram-grams[j], b-rhs[j], family, penalty)
                errors.append(float(np.mean((x[j] @ weights.ravel() - responses[j])**2)))
            trials.append(dict(family=family, penalty=penalty, validation_mse=float(np.mean(errors))))
    best = min(trials, key=lambda item: item["validation_mse"])
    return _fit_gram(gram, b, best["family"], best["penalty"]), dict(**best, candidates=trials)


def stratified_positions(grid, masses, n, seed):
    """Draw from the inferred 2D grid law using scrambled Sobol points within each type."""
    cells, spacing, probabilities = grid
    side = int(round(TWO_PI / spacing))
    draws = []
    for a, (mass, flat) in enumerate(zip(masses, probabilities)):
        count = round(n*mass)
        child_seed = int(np.random.SeedSequence([seed, a]).generate_state(1)[0])
        u = qmc.Sobol(2, scramble=True, seed=child_seed).random_base2(int(np.ceil(np.log2(count))))[:count]
        joint = flat.reshape(side, side)
        marginal = joint.sum(axis=1)
        cdf = np.r_[0., np.cumsum(marginal)]
        cdf[-1] = 1.
        iy = np.searchsorted(cdf[1:], u[:, 0], side="right")
        fy = (u[:, 0]-cdf[iy])/marginal[iy]
        conditional = joint[iy] / marginal[iy, None]
        xcdf = np.column_stack((np.zeros(count), np.cumsum(conditional, axis=1)))
        xcdf[:, -1] = 1.
        ix = (xcdf[:, 1:] <= u[:, 1, None]).sum(axis=1)
        row = np.arange(count)
        fx = (u[:, 1]-xcdf[row, ix])/conditional[row, ix]
        draws.append(cells[iy*side + ix] + spacing*(np.column_stack([fx, fy])-.5))
    return np.concatenate(draws) % TWO_PI


def centroid_travel(moments, masses):
    """Arc length sampled from first Fourier phases, with torus boundary unwrapping."""
    ids = [np.flatnonzero((DISPLAY_MODES == k).all(axis=1))[0] for k in [(1, 0), (0, 1)]]
    z = moments[:, :, ids] / masses[:, None]
    centers = np.unwrap(-np.angle(z), axis=0)
    return np.linalg.norm(np.diff(centers, axis=0), axis=-1).sum(axis=0), float(abs(z).min())


def pair_turns(moments, pairs):
    """Signed change of pair bearing, lifting the initially shortest torus displacement."""
    ids = [np.flatnonzero((DISPLAY_MODES == k).all(axis=1))[0] for k in [(1, 0), (0, 1)]]
    centers = -np.angle(moments[:, :, ids])
    result = {}
    for a, b in pairs:
        separation = (centers[:, b] - centers[:, a] + np.pi) % TWO_PI - np.pi
        dx, dy = np.unwrap(separation, axis=0).T
        angle = np.unwrap(np.arctan2(dy, dx))
        result[f"{a+1}-{b+1}"] = dict(degrees=float(np.degrees(angle[-1]-angle[0])),
                                      min_separation=float(np.min(np.hypot(dx, dy))))
    return result


def forward(spec, coeff, separated_start, initial_total, seed):
    """Forecast from the first separated window and the observed initial total."""
    grid = fit_initial_grid(separated_start, initial_total, spec["masses"])
    start = stratified_positions(grid, spec["masses"], N, seed+402132)
    path = simulate_moments_nd(n_particles=N, final_time=DURATION, dt=DT, modes=DISPLAY_MODES,
                               fractions=spec["masses"], diffusivities=spec["tensors"],
                               kernel_coefficients=coeff, force_wavevectors=WAVES,
                               phases=np.zeros_like(spec["centers"]), initial_positions=start,
                               seed=seed+1660003)
    return pair_blocks(window_means(path))


def fit_fields(designs, responses, spec):
    """Fit a time-independent kernel and score against simulation truth afterwards."""
    weights, fitting = fit_kernel(designs, responses)
    p = len(spec["masses"])
    weights = weights.reshape(p, p, 2)
    coefficients = np.einsum("abk,khd->abhd", weights, spec["basis"])
    true = spec["truth_coefficients"]
    error = float(np.linalg.norm(coefficients-true) / np.linalg.norm(true))
    return weights, fitting, coefficients, error


def scoring_density_maps(truth, separated):
    """Yield paired Fejér-smoothed maps at the eight post-calibration checkpoints."""
    indices = np.arange(4, len(truth), 5)
    grid = movie_density_grid()
    truth_maps = fejer_density_nd(truth[indices], DISPLAY_MODES, grid)
    estimate_maps = fejer_density_nd(separated[indices], DISPLAY_MODES, grid)
    return zip(truth_maps, estimate_maps)


def refit_case(case, archive, output):
    """Estimate kernels from stored weak rows and score archived held-out separation."""
    spec = model(case)
    with np.load(archive, allow_pickle=False) as data:
        weights, fitting, coefficients, error = fit_fields(data["design"], data["response"], spec)
        paths = []
        for seed, truth, sep in zip(data["test_seeds"], data["truth"], data["separated"]):
            scores = [labeled_wasserstein1(a, b) for a, b in scoring_density_maps(truth, sep)]
            paths.append(dict(seed=int(seed), separated_w1=scores))
        mean_w1 = float(np.mean([path["separated_w1"] for path in paths]))
        result = dict(case=case, fit=fitting, fit_seeds=data["fit_seeds"].tolist(), paths=paths,
                      learned_radial_turning_weights=weights.tolist(), learned_coefficients=coefficients.tolist(),
                      kernel_relative_l2=error, mean_w1={"separated_w1": mean_w1})
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{case}: separation W1 {mean_w1:.4f} rad, relative kernel error {error:.2%}")
    return result


def evaluate_case(case, archive, folder, render=False):
    """Refit from archived rows, forecast held-out paths, and record full metrics."""
    spec = model(case)
    p = len(spec["masses"])
    with np.load(archive, allow_pickle=False) as data:
        weights, fitting, coefficients, kernel_error = fit_fields(data["design"], data["response"], spec)
        true = spec["truth_coefficients"]
        print(f"{case}: {fitting['family']}, kernel error {kernel_error:.1%}", flush=True)
        control, _ = centroid_travel(data["diffusion_control"], spec["masses"])
        pairs = ([(0,1), (2,3)] if case == "p4_counterrotation" else
                 [(a, (a+1)%p) for a in range(p if p > 2 else 1)])
        times = (np.arange(round(DURATION/WINDOW))+.5)*WINDOW
        # Eight evenly spaced, post-initialization scoring windows on every held-out path.
        checkpoints = np.arange(4, len(times), 5)
        records = []
        for index, seed in enumerate(data["test_seeds"].tolist()):
            sep, truth = data["separated"][index], data["truth"][index]
            pred = forward(spec, coefficients, sep[0], data["initial_total"][index], seed)
            moments = np.concatenate([data["total"][index, :, None], truth, sep, pred], axis=1)
            density = fejer_density_nd(moments, DISPLAY_MODES, movie_density_grid())
            panels = np.split(density, [1, 1+p, 1+2*p], axis=1)
            expected_mass = np.r_[1., np.tile(spec["masses"], 3)]
            np.testing.assert_allclose(density.mean(axis=(-2,-1))*TWO_PI**2,
                                       np.broadcast_to(expected_mass, density.shape[:2]), atol=1e-10)
            ids = np.arange(len(times)) if index == 0 else checkpoints
            distances = np.array([[labeled_wasserstein1(panels[1][i], panels[j][i]) for j in (2, 3)]
                                  for i in ids])
            scored = distances[checkpoints] if index == 0 else distances
            frozen = [labeled_wasserstein1(panels[1][i], panels[2][0]) for i in checkpoints]
            travel, resultant = centroid_travel(truth, spec["masses"])
            records.append(dict(seed=seed, center_travel=travel.tolist(), min_axial_resultant=resultant,
                                true_pair_bearings=pair_turns(truth, pairs),
                                forecast_pair_bearings=pair_turns(pred, pairs),
                                score_window_end_times=(times[checkpoints]+WINDOW/2).tolist(),
                                separated_w1=scored[:, 0].tolist(), forward_w1=scored[:, 1].tolist(),
                                frozen_start_w1=frozen, final_separated_w1=float(scored[-1, 0]),
                                final_forward_w1=float(scored[-1, 1])))
            if index == 0:
                if render:
                    from .planar_gif import write_motion_gif
                    write_motion_gif(folder / f"{case}.gif", times, panels, WINDOW, WINDOW,
                                     spec["title"], seed, distances)
                records[-1]["all_movie_w1_separated_forward"] = distances.tolist()
            print(f"{case} held-out {index+1}/{TEST_PATHS}: W1 separation {scored[:,0].mean():.3f}, "
                  f"forward {scored[:,1].mean():.3f}, frozen {np.mean(frozen):.3f}", flush=True)
        metrics = dict(case=case, title=spec["title"], dimension=2, counts=p, particles=N, dt=DT, time=DURATION,
                       window=WINDOW, block=BLOCK, calibration_window=[0., WINDOW], spatial_cutoff=3,
                       transport_grid=20, fit_seeds=data["fit_seeds"].tolist(), fit=fitting,
                       initial_centers=spec["centers"].tolist(), concentration=spec["kappa"],
                       diffusion=spec["tensors"].tolist(), waves=WAVES.tolist(), harmonics=spec["harmonics"].tolist(),
                       true_coefficients=true.tolist(), learned_coefficients=coefficients.tolist(),
                       learned_radial_turning_weights=weights.reshape(p, p, 2).tolist(),
                       kernel_relative_l2=kernel_error, matched_diffusion_only_travel=control.tolist(),
                       diffusion_only_pair_bearings=pair_turns(data["diffusion_control"], pairs),
                       featured_travel_mean=float(np.mean(records[0]["center_travel"])), paths=records,
                       mean_w1={k: float(np.mean([r[k] for r in records]))
                                for k in ("separated_w1", "forward_w1", "frozen_start_w1")})
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main(project_root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=["p3_rotor"])
    parser.add_argument("--stage", choices=("refit", "evaluate", "simulate"), default="refit",
                        help="Refit saved weak equations, add independent forecasts, or simulate everything.")
    parser.add_argument("--results-dir", type=Path, default=project_root / "results" / "2d",
                        help="Directory containing published case archives")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs" / "2d",
                        help="Directory for newly computed results")
    parser.add_argument("--gif", action="store_true", help="Render a four-panel GIF during forecasting")
    args = parser.parse_args()
    if args.gif and args.stage == "refit":
        parser.error("--gif requires --stage evaluate or --stage simulate")
    output_root = args.output_dir.resolve()
    if (output_root.is_relative_to((project_root / "results").resolve())
            or output_root.is_relative_to(args.results_dir.resolve())):
        parser.error("--output-dir must be outside the reference results directory")
    for case in args.cases:
        folder = args.output_dir / case
        archive = args.results_dir / case / "observations.npz"
        if args.stage != "simulate" and not archive.is_file():
            parser.error(f"Missing {archive}. Use --stage simulate to build a new archive.")
        folder.mkdir(parents=True, exist_ok=True)
        if args.stage == "simulate":
            capture_case(case, folder)
            archive = folder / "observations.npz"
        if args.stage == "refit":
            destination = folder / "refit.json"
            refit_case(case, archive, destination)
        else:
            evaluate_case(case, archive, folder, render=args.gif)
            destination = folder / "metrics.json"
        print(destination.resolve())
