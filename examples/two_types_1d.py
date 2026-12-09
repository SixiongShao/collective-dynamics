"""Reproducible synthetic validation of the two-stage inverse algorithm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from collective_dynamics.inverse_populations import (
    append_systems,
    build_weak_system,
    fejer_density,
    fit_ridge,
    make_disjoint_intervals,
    oracle_window_averages,
    reconstruct_windows,
    simulate_moments,
    toy_parameters,
)


def _steps(duration: float, dt: float, name: str) -> int:
    count = int(round(duration / dt))
    if count < 1 or not np.isclose(count * dt, duration, rtol=0, atol=dt * 1e-7):
        raise ValueError(f"{name} must be a positive integer multiple of dt")
    return count


def _diagnostics(reconstruction, oracle_types: np.ndarray, diffusivities: np.ndarray) -> dict[str, float]:
    oracle_weighted = np.einsum("a,wak->wk", diffusivities, oracle_types)
    density_grid = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    estimated_density = fejer_density(reconstruction.types, density_grid)
    oracle_density = fejer_density(oracle_types, density_grid)
    weighted_error = reconstruction.weighted - oracle_weighted
    type_error = reconstruction.types - oracle_types
    return {
        "weighted_zero_mode_mean_error": float(np.mean(weighted_error[:, 0].real)),
        "weighted_zero_mode_rmse": float(np.sqrt(np.mean(np.abs(weighted_error[:, 0]) ** 2))),
        "weighted_nonzero_mode_rmse": float(np.sqrt(np.mean(np.abs(weighted_error[:, 1:]) ** 2))),
        "type_nonzero_mode_rmse": float(np.sqrt(np.mean(np.abs(type_error[:, :, 1:]) ** 2))),
        "fejer_density_relative_l2": float(
            np.linalg.norm(estimated_density - oracle_density) / np.linalg.norm(oracle_density)
        ),
    }


def _summarize_runs(items: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        key: {
            "mean": float(np.mean([item[key] for item in items])),
            "std_across_runs": float(np.std([item[key] for item in items], ddof=1)) if len(items) > 1 else 0.0,
        }
        for key in items[0]
    }


def _fit_summary(result, truth: np.ndarray, heldout: tuple[np.ndarray, np.ndarray]) -> dict:
    heldout_design, heldout_response = heldout
    coefficients = result.coefficients
    truth_vector = truth.ravel()
    estimate_vector = coefficients.ravel()
    truth_signal = heldout_design @ truth_vector
    return {
        "coefficients": coefficients.tolist(),
        "relative_coefficient_error": float(np.linalg.norm(coefficients - truth) / np.linalg.norm(truth)),
        "relative_force_l2_by_pair": (
            np.linalg.norm(coefficients - truth, axis=-1) / np.linalg.norm(truth, axis=-1)
        ).tolist(),
        "normalized_design_singular_values": result.normalized_singular_values.tolist(),
        "numerical_rank": result.numerical_rank,
        "condition_number": result.condition_number if np.isfinite(result.condition_number) else None,
        "training_relative_weak_residual": result.relative_residual,
        "heldout_drift_signal_relative_error": float(
            np.linalg.norm(heldout_design @ (estimate_vector - truth_vector))
            / max(np.linalg.norm(truth_signal), 1e-15)
        ),
        "heldout_relative_weak_residual": float(
            np.linalg.norm(heldout_design @ estimate_vector - heldout_response)
            / max(np.linalg.norm(heldout_response), 1e-15)
        ),
        "heldout_true_kernel_weak_residual": float(
            np.linalg.norm(truth_signal - heldout_response)
            / max(np.linalg.norm(heldout_response), 1e-15)
        ),
    }


def run_benchmark(args: argparse.Namespace) -> dict:
    fractions, diffusivities, truth, phases = toy_parameters()
    if not np.isfinite(args.kernel_scale) or args.kernel_scale <= 0:
        raise ValueError("kernel_scale must be finite and positive")
    truth = args.kernel_scale * truth
    force_modes = truth.shape[-1]
    test_modes = args.test_modes
    spatial_modes = force_modes + test_modes
    observed_max_mode = spatial_modes + 1
    window_steps = _steps(args.window, args.dt, "window")
    stride_steps = _steps(args.stride, args.dt, "stride")
    regression_lag = _steps(args.regression_interval, args.stride, "regression interval")
    _steps(args.final_time, args.dt, "final time")
    if args.runs < 2:
        raise ValueError("Use at least two runs to reserve a held-out run")
    if args.window > args.final_time or args.regression_interval > args.final_time - args.window:
        raise ValueError("Window or regression interval is too wide for the horizon")

    train_exact = []
    train_window_oracle = []
    train_estimated = []
    stage_metrics = []
    heldout = None
    heldout_density_comparison = None
    began = perf_counter()
    for run in range(args.runs):
        paths = simulate_moments(
            n_particles=args.n_particles,
            final_time=args.final_time,
            dt=args.dt,
            max_mode=observed_max_mode,
            fractions=fractions,
            diffusivities=diffusivities,
            kernel_coefficients=truth,
            phases=phases,
            seed=args.seed + run,
        )
        # Inference receives total moments only; hidden labels never enter this call.
        reconstructed = reconstruct_windows(
            paths.times,
            paths.total,
            paths.n_particles,
            diffusivities,
            fractions,
            spatial_modes=spatial_modes,
            window_steps=window_steps,
            stride_steps=stride_steps,
        )
        oracle_windows = oracle_window_averages(
            paths,
            spatial_modes=spatial_modes,
            window_steps=window_steps,
            stride_steps=stride_steps,
        )
        stage_metrics.append(_diagnostics(reconstructed, oracle_windows, diffusivities))
        intervals = make_disjoint_intervals(reconstructed.times, regression_lag)
        if not intervals:
            raise ValueError("No regression intervals; reduce window or interval width")
        exact_system = build_weak_system(
            paths.times,
            paths.oracle_types,
            diffusivities,
            intervals,
            test_modes=test_modes,
            force_modes=force_modes,
        )
        window_oracle_system = build_weak_system(
            reconstructed.times,
            oracle_windows,
            diffusivities,
            intervals,
            test_modes=test_modes,
            force_modes=force_modes,
        )
        estimated_system = build_weak_system(
            reconstructed.times,
            reconstructed.types,
            diffusivities,
            intervals,
            test_modes=test_modes,
            force_modes=force_modes,
        )
        if run == args.runs - 1:
            heldout = exact_system
            selected = [0, int(np.argmin(np.abs(reconstructed.times - args.final_time / 2))), len(reconstructed.times) - 1]
            grid = np.linspace(0, 2 * np.pi, 256, endpoint=False)
            learned = fejer_density(reconstructed.types[selected], grid)
            true_density = fejer_density(oracle_windows[selected], grid)
            heldout_density_comparison = {
                "seed": args.seed + run,
                "grid": grid.tolist(),
                "smoothing": f"Common Fejer smoothing through mode {spatial_modes}",
                "normalization": "Each type density integrates to its fraction of the whole population",
                "windows": [
                    {
                        "stage": stage,
                        "center_time": float(reconstructed.times[index]),
                        "start_time": float(reconstructed.times[index] - args.window / 2),
                        "end_time": float(reconstructed.times[index] + args.window / 2),
                        "true_density": true_density[k].tolist(),
                        "learned_density": learned[k].tolist(),
                        "relative_l2_by_type": (np.linalg.norm(learned[k] - true_density[k], axis=-1) / np.linalg.norm(true_density[k], axis=-1)).tolist(),
                    }
                    for k, (stage, index) in enumerate(zip(("Start", "Middle", "End"), selected))
                ],
            }
        else:
            train_exact.append(exact_system)
            train_window_oracle.append(window_oracle_system)
            train_estimated.append(estimated_system)

    def fit(systems):
        design, response = append_systems(systems)
        return fit_ridge(
            design,
            response,
            populations=2,
            force_modes=force_modes,
            relative_penalty=args.ridge,
        )

    assert heldout is not None
    exact_fit = fit(train_exact)
    window_oracle_fit = fit(train_window_oracle)
    estimated_fit = fit(train_estimated)
    exact_design, exact_response = append_systems(train_exact)
    oracle_signal_norm = float(np.linalg.norm(exact_design @ truth.ravel()))
    oracle_residual_norm = float(np.linalg.norm(exact_response - exact_design @ truth.ravel()))

    pure_metrics = []
    zero_kernel = np.zeros_like(truth)
    pure_horizon = min(args.final_time, 1.0)
    for run in range(min(3, args.runs)):
        paths = simulate_moments(
            n_particles=args.n_particles,
            final_time=pure_horizon,
            dt=args.dt,
            max_mode=observed_max_mode,
            fractions=fractions,
            diffusivities=diffusivities,
            kernel_coefficients=zero_kernel,
            phases=phases,
            seed=args.seed + 10_000 + run,
        )
        reconstructed = reconstruct_windows(
            paths.times,
            paths.total,
            paths.n_particles,
            diffusivities,
            fractions,
            spatial_modes=spatial_modes,
            window_steps=window_steps,
            stride_steps=stride_steps,
        )
        oracle_windows = oracle_window_averages(
            paths,
            spatial_modes=spatial_modes,
            window_steps=window_steps,
            stride_steps=stride_steps,
        )
        pure_metrics.append(_diagnostics(reconstructed, oracle_windows, diffusivities))

    return {
        "description": "Noiseless high-frequency finite-N toy benchmark; final run is held out",
        "parameters": {
            "n_particles": args.n_particles,
            "runs": args.runs,
            "seed": args.seed,
            "dt": args.dt,
            "final_time": args.final_time,
            "window": args.window,
            "stride": args.stride,
            "regression_interval": args.regression_interval,
            "test_modes": test_modes,
            "force_modes": force_modes,
            "spatial_modes": spatial_modes,
            "observed_total_modes": observed_max_mode,
            "ridge_relative_penalty": args.ridge,
            "type_fractions": fractions.tolist(),
            "diffusivities": diffusivities.tolist(),
            "true_kernel_coefficients": truth.tolist(),
            "kernel_scale": args.kernel_scale,
        },
        "pure_diffusion_stage_one": _summarize_runs(pure_metrics),
        "interacting_stage_one": _summarize_runs(stage_metrics),
        "kernel_fits": {
            "exact_type_oracle": _fit_summary(exact_fit, truth, heldout),
            "window_averaged_type_oracle": _fit_summary(window_oracle_fit, truth, heldout),
            "estimated_types": _fit_summary(estimated_fit, truth, heldout),
        },
        "oracle_weak_equation_signal": {
            "drift_signal_norm": oracle_signal_norm,
            "finite_particle_residual_norm": oracle_residual_norm,
            "signal_to_residual_ratio": oracle_signal_norm / max(oracle_residual_norm, 1e-15),
            "training_equations": int(exact_design.shape[0]),
        },
        "heldout_density_comparison": heldout_density_comparison,
        "runtime_seconds": float(perf_counter() - began),
        "notes": [
            "The full fit uses only aggregate moments after simulation; labels enter oracle evaluation only.",
            "Window averages approximate local moment histories; products of local averages cause smoothing bias.",
            "Weak-equation residuals contain finite-particle martingale noise, even with the true kernel.",
            "The normalized design spectrum diagnoses recoverable kernel combinations.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-particles", type=int, default=256)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--dt", type=float, default=0.00025)
    parser.add_argument("--final-time", type=float, default=2.0)
    parser.add_argument("--window", type=float, default=0.2)
    parser.add_argument("--stride", type=float, default=0.05)
    parser.add_argument("--regression-interval", type=float, default=0.25)
    parser.add_argument("--test-modes", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=6045)
    parser.add_argument("--kernel-scale", type=float, default=5.0, help="Multiply every true sine coefficient by this factor")
    parser.add_argument("--plots", action="store_true", help="Write density and kernel figures plus CSV data alongside the metrics")
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON destination (default: outputs/1d/scale<S>/metrics.json in the checkout)",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(__file__).resolve().parents[1] / "outputs" / "1d" / f"scale{args.kernel_scale:g}" / "metrics.json"
    results = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plots:
        from collective_dynamics.plot_1d import write_visualizations
        write_visualizations(results, args.output.parent)
    print(f"Saved {args.output.resolve()}")
    print(f"Pure-diffusion type-moment RMSE: {results['pure_diffusion_stage_one']['type_nonzero_mode_rmse']['mean']:.4g}")
    print(f"Interacting type-moment RMSE: {results['interacting_stage_one']['type_nonzero_mode_rmse']['mean']:.4g}")
    for name, fit in results["kernel_fits"].items():
        print(
            f"{name}: relative coefficient error {fit['relative_coefficient_error']:.3f}, "
            f"rank {fit['numerical_rank']}/{2 * 2 * results['parameters']['force_modes']}"
        )


if __name__ == "__main__":
    main()
