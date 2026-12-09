"""Plot saved population reconstructions and learned kernels; export CSV data."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 1.5,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def _save(fig, output: Path, stem: str) -> None:
    for extension in ("png", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def write_visualizations(results: dict, output: Path) -> None:
    """Use the full inferred fit; hidden truth enters only the comparison curves."""
    _style()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    parameters = results["parameters"]
    scale = parameters.get("kernel_scale", 1.0)
    comparison = results.get("heldout_density_comparison")
    if comparison is None:
        raise ValueError("This metrics file predates density export; rerun run_toy.py")
    x = np.asarray(comparison["grid"])
    windows = comparison["windows"]
    populations = len(parameters["type_fractions"])
    if populations != 2 or len(windows) != 3:
        raise ValueError("This figure layout expects two populations and three time windows")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.12, top=0.75, hspace=0.40, wspace=0.17)
    fig.suptitle(f"Hidden population densities | {scale:g}x interaction strength", y=0.97, fontsize=21)
    fig.text(0.5, 0.917, f"Held-out seed {comparison['seed']} | common Fejer smoothing, K = {parameters['spatial_modes']} | each type has mass 0.5",
             ha="center", fontsize=13, color="#4D4D4D")
    all_densities = np.asarray([w[key] for w in windows for key in ("true_density", "learned_density")])
    lower = min(0.0, float(all_densities.min()))
    upper = float(all_densities.max())
    padding = 0.08 * max(upper - lower, 1e-6)
    for col, window in enumerate(windows):
        for a in range(populations):
            ax = axes[a, col]
            truth = np.asarray(window["true_density"])[a]
            learned = np.asarray(window["learned_density"])[a]
            periodic_x = np.r_[x, 2 * np.pi]
            ax.plot(periodic_x, np.r_[truth, truth[0]], color="#272727", lw=2.5, label="True type density")
            ax.plot(periodic_x, np.r_[learned, learned[0]], color="#0F4D92", lw=2.5, ls="--", label="Reconstructed type density")
            ax.set_ylim(lower - padding if lower < 0 else 0, upper + padding)
            ax.set_xlim(0, 2 * np.pi)
            ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi],
                          ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
            error_title = f"Type {a + 1} | relative L2 error {window['relative_l2_by_type'][a]:.1%}"
            if a == 0:
                ax.set_title(f"{window['stage']} | window [{window['start_time']:.2f}, {window['end_time']:.2f}]\n"
                             f"t = {window['center_time']:.2f} | {error_title}", pad=12, fontsize=12)
            else:
                ax.set_title(error_title, pad=12, fontsize=12)
            if col == 0:
                ax.set_ylabel("Population density")
            if a == 1:
                ax.set_xlabel("Position x")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.878), ncol=2)
    fig.text(0.5, 0.025, "Both curves are averages over the indicated time window. True densities use hidden labels only for evaluation.",
             ha="center", fontsize=12, color="#4D4D4D")
    _save(fig, output, "population_density_comparison")

    truth_coefficients = np.asarray(parameters["true_kernel_coefficients"])
    learned_coefficients = np.asarray(results["kernel_fits"]["estimated_types"]["coefficients"])
    displacement = np.linspace(-np.pi, np.pi, 401)
    sine_basis = np.sin(np.arange(1, truth_coefficients.shape[-1] + 1)[:, None] * displacement)
    truth_kernels = np.einsum("abq,qx->abx", truth_coefficients, sine_basis)
    learned_kernels = np.einsum("abq,qx->abx", learned_coefficients, sine_basis)
    limit = 1.15 * max(float(np.max(np.abs(truth_kernels))), float(np.max(np.abs(learned_kernels))), 1e-6)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.79, hspace=0.38, wspace=0.19)
    fig.suptitle(f"Interaction kernels | {scale:g}x truth versus learned forces", y=0.97, fontsize=20)
    fig.text(0.5, 0.917, f"Full fit from reconstructed populations | {parameters['runs'] - 1} training runs | two sine modes per kernel",
             ha="center", fontsize=13, color="#4D4D4D")
    pair_errors = results["kernel_fits"]["estimated_types"]["relative_force_l2_by_pair"]
    for a in range(populations):
        for b in range(populations):
            ax = axes[a, b]
            ax.axhline(0, color="#CFCECE", lw=1, zorder=0)
            ax.plot(displacement, truth_kernels[a, b], color="#272727", lw=2.5, label="True kernel")
            ax.plot(displacement, learned_kernels[a, b], color="#0F4D92", lw=2.5, ls="--", label="Learned kernel")
            ax.set_title(f"$K_{{{a+1}{b+1}}}$: source {b+1} to target {a+1}\n"
                         f"Relative L2 error: {pair_errors[a][b]:.1%}", pad=10, fontsize=13)
            ax.set_ylim(-limit, limit)
            ax.set_xlim(-np.pi, np.pi)
            ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
                          [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
            if b == 0:
                ax.set_ylabel("Force")
            if a == 1:
                ax.set_xlabel("Periodic displacement r = x - y")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.878), ncol=2)
    fig.text(0.5, 0.025, "All four kernels share the same vertical scale. Coefficients and sampled curves are exported as CSV.",
             ha="center", fontsize=12, color="#4D4D4D")
    _save(fig, output, "interaction_kernel_comparison")

    with (output / "population_density_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stage", "center_time", "window_start", "window_end", "type", "x", "true_density", "learned_density"])
        for window in windows:
            for a in range(populations):
                for i, position in enumerate(x):
                    writer.writerow([window["stage"], window["center_time"], window["start_time"], window["end_time"],
                                     a + 1, position, window["true_density"][a][i], window["learned_density"][a][i]])
    with (output / "interaction_kernels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["displacement"] + [f"K{a+1}{b+1}_{kind}" for a in range(populations) for b in range(populations) for kind in ("true", "learned")])
        for i, r in enumerate(displacement):
            writer.writerow([r] + [values[a, b, i] for a in range(populations) for b in range(populations) for values in (truth_kernels, learned_kernels)])
    with (output / "kernel_coefficients.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target_type", "source_type", "sine_mode", "true_coefficient", "learned_coefficient"])
        for a in range(populations):
            for b in range(populations):
                for q in range(truth_coefficients.shape[-1]):
                    writer.writerow([a + 1, b + 1, q + 1, truth_coefficients[a, b, q], learned_coefficients[a, b, q]])
