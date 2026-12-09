"""Reproduce the three rotor figures in the report from the published fit."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from collective_dynamics.planar_gif import COLORS, MIXED_COLOR, color_field
from collective_dynamics.planar_support import DISPLAY_MODES, movie_density_grid
from collective_dynamics.inverse_populations_nd import TWO_PI, evaluate_kernels, fejer_density_nd
from collective_dynamics.periodic_wasserstein import labeled_wasserstein1
from collective_dynamics.moving_2d import WINDOW, forward, model, physical_inputs
from collective_dynamics.mixed_rotor import initial_moments, permuted_positions


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "figures"
INK, MUTED, BORDER = "#203C45", "#4B626A", "#B8C9CB"


def rotor_density_figure(archive, metrics):
    # The first archived test seed is also the published benchmark movie.
    spec = model("p3_rotor")
    seed = int(archive["test_seeds"][0])
    record = metrics["paths"][0]
    assert seed == record["seed"]
    separated = archive["separated"][0]
    forecast = forward(spec, np.asarray(metrics["learned_coefficients"]), separated[0],
                       archive["initial_total"][0], seed)
    frames = np.array([0, len(forecast) // 2 - 1, len(forecast) - 1])
    methods = [archive["total"][0, :, None], archive["truth"][0], separated, forecast]
    fields = [fejer_density_nd(m[frames], DISPLAY_MODES, movie_density_grid()) for m in methods]
    for values in fields:
        expected = 1. if values.shape[1] == 1 else 1./3
        np.testing.assert_allclose(values.mean(axis=(-2, -1)) * TWO_PI**2, expected, atol=1e-11)
    for values in fields[1:3]:
        np.testing.assert_allclose(values.sum(axis=1), fields[0][:, 0], atol=1e-12)
    distances = [[labeled_wasserstein1(fields[1][i], field[i]) for field in fields[2:]]
                 for i in range(len(frames))]
    np.testing.assert_allclose(distances, np.asarray(record["all_movie_w1_separated_forward"])[frames],
                               rtol=1e-6, atol=1e-7)
    peak = max(np.maximum(values, 0).sum(axis=1).max() for values in fields)

    fig, axes = plt.subplots(3, 4, figsize=(7.2, 4.72))
    fig.subplots_adjust(left=.145, right=.997, bottom=.11, top=.87, hspace=.08, wspace=.09)
    handles = [Line2D([], [], color=color/255, marker="o", ms=5.5, linestyle="none",
                      label=f"Type {i+1}") for i, color in enumerate(COLORS[:3])]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .995), ncol=3,
               frameon=False, handletextpad=.25, columnspacing=2.2, fontsize=9)
    names = ("Observed mixture", "Labeled truth", "Separated", "Forward simulation")
    ticks = [0., np.pi, TWO_PI]
    tick_text = ["0", r"$\pi$", r"$2\pi$"]
    for i, (row, frame) in enumerate(zip(axes, frames)):
        for j, (ax, values, name) in enumerate(zip(row, fields, names)):
            layers = values[i]
            rgb = color_field(layers, MIXED_COLOR if j == 0 else COLORS[:3], peak)
            # color_field reverses the array vertically for its top-origin PIL image.
            ax.imshow(rgb, extent=(0, TWO_PI, 0, TWO_PI), origin="upper", interpolation="bilinear")
            if i == 0:
                ax.set_title(name, fontsize=9.2, color=INK, weight="bold", pad=4)
            ax.set_xticks(ticks, tick_text if i == len(frames)-1 else [])
            ax.set_yticks(ticks, tick_text if j == 0 else [])
            ax.tick_params(length=0, pad=2, labelsize=7, colors=MUTED)
            for spine in ax.spines.values():
                spine.set_color(BORDER)
                spine.set_linewidth(.7)
        center_y = (row[0].get_position().y0 + row[0].get_position().y1)/2
        fig.text(.008, center_y, f"{frame * WINDOW:.2f}–{(frame+1) * WINDOW:.2f}",
                 color=INK, va="center", fontsize=8.5)
    fig.text(.008, .891, "Time interval", color=MUTED, fontsize=8.2, va="center")
    fig.text(.562, .033, "Horizontal position  x", color=MUTED, ha="center", fontsize=8.2)
    fig.savefig(OUTPUT / "rotor_results.pdf", dpi=300)
    plt.close(fig)


def rotor_kernel_figure(metrics):
    wavevectors = np.asarray(metrics["waves"])
    truth, fitted = (np.asarray(metrics[k]) for k in ("true_coefficients", "learned_coefficients"))
    errors = 100 * np.sqrt(np.sum((fitted-truth)**2, axis=(2,3)) / np.sum(truth**2, axis=(2,3)))
    np.testing.assert_allclose(np.linalg.norm(fitted-truth) / np.linalg.norm(truth),
                               metrics["kernel_relative_l2"])
    axis = (np.arange(100)+.5)*TWO_PI/100 - np.pi
    points = np.stack(np.meshgrid(axis, axis), axis=-1)
    arrows = np.linspace(-np.pi, np.pi, 11)
    offsets = np.stack(np.meshgrid(arrows, arrows), axis=-1)
    pair_index = (0, 1)  # source type 2 acts on target type 1
    field_maps = [evaluate_kernels(c, wavevectors, points)[pair_index] for c in (truth, fitted)]
    arrow_maps = [evaluate_kernels(c, wavevectors, offsets)[pair_index] for c in (truth, fitted)]
    norm = Normalize(0, np.ceil(max(np.linalg.norm(field, axis=-1).max() for field in field_maps)))
    speed_cmap = LinearSegmentedColormap.from_list("force_speed", ["#FFFFFF", "#ADD1CD"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.46))
    fig.subplots_adjust(left=.071, right=.983, bottom=.22, top=.86, wspace=.40)
    for ax, field, vectors, title in zip(axes[:2], field_maps, arrow_maps, ("True force", "Learned force")):
        im = ax.imshow(np.linalg.norm(field, axis=-1), extent=(-np.pi,np.pi,-np.pi,np.pi),
                       origin="lower", cmap=speed_cmap, norm=norm, interpolation="bilinear")
        ax.quiver(offsets[..., 0], offsets[..., 1], vectors[..., 0], vectors[..., 1], pivot="mid",
                  angles="xy", scale_units="xy", scale=8.3, width=.0095, color=INK, clip_on=True)
        ax.set_title(title, fontsize=10, weight="bold", color=INK, pad=5)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-np.pi, np.pi)
        for setter in (ax.set_xticks, ax.set_yticks):
            setter([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
        ax.tick_params(length=0, labelsize=7.5, pad=2, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
    axes[0].set_ylabel(r"$r_y$", labelpad=0, fontsize=9, color=MUTED)
    for ax in axes[:2]:
        ax.set_xlabel(r"$r_x$", labelpad=-2, fontsize=9, color=MUTED)
    key = fig.colorbar(im, cax=fig.add_axes([.19, .055, .20, .024]), orientation="horizontal")
    key.set_ticks([0, norm.vmax])
    key.ax.tick_params(length=0, pad=1, labelsize=7.5, colors=MUTED)
    key.outline.set_edgecolor(BORDER)
    fig.text(.411, .067, "Force magnitude", va="center", fontsize=8.3, color=MUTED)

    ax = axes[2]
    error_cmap = LinearSegmentedColormap.from_list("errors", ["#F6F4F8", "#B9A1CA"])
    ax.imshow(errors, cmap=error_cmap, vmin=0, vmax=np.ceil(errors.max()))
    for a in range(3):
        for b in range(3):
            ax.text(b, a, f"{errors[a,b]:.1f}%", ha="center", va="center", fontsize=9, color=INK)
    for setter in (ax.set_xticks, ax.set_yticks):
        setter([0,1,2], ["1","2","3"])
        setter([-.5,.5,1.5,2.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.7)
    ax.tick_params(which="both", length=0, pad=2, labelsize=8, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Source type", labelpad=2, fontsize=8.5, color=MUTED)
    ax.set_ylabel("Target type", labelpad=1, fontsize=8.5, color=MUTED)
    ax.set_title("Relative error by pair", fontsize=10, weight="bold", color=INK, pad=5)
    fig.savefig(OUTPUT / "rotor_kernels.pdf", dpi=300)
    plt.close(fig)


def mixing_figure():
    seed = 981200
    spec = model("p3_rotor")
    start = physical_inputs(spec, seed, "test", 0)["initial_positions"]
    rows = []
    for positions in (start, permuted_positions(start, seed)):
        density = fejer_density_nd(initial_moments(positions), DISPLAY_MODES, movie_density_grid())
        rows.append(np.concatenate((density.sum(axis=0, keepdims=True),
                                    density / spec["masses"][:, None, None])))
    np.testing.assert_allclose(rows[0][0], rows[1][0], atol=1e-14, rtol=0)

    fig, axes = plt.subplots(2, 4, figsize=(7.05, 3.1), layout="constrained")
    vmax = np.max(rows)
    for idx, (maps, name) in enumerate(zip(rows, ("Original", "Mixed"))):
        for column, (ax, grid) in enumerate(zip(axes[idx], maps)):
            image = ax.imshow(grid, origin="lower", cmap="cividis", vmin=0, vmax=vmax,
                              extent=(0, 2*np.pi, 0, 2*np.pi), interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if idx == 0:
                ax.set_title(("Pooled", "Type 1", "Type 2", "Type 3")[column], fontsize=10)
            if column == 0:
                ax.set_ylabel(name, fontsize=10)
    bar = fig.colorbar(image, ax=axes, shrink=.82, aspect=24)
    bar.set_label("Probability density", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    fig.savefig(OUTPUT / "rotor_mixed_starts.pdf")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "axes.linewidth": .7})
    folder = ROOT / "results" / "2d" / "p3_rotor"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mixing_figure()
    rotor_kernel_figure(metrics)
    with np.load(folder / "observations.npz") as archive:
        rotor_density_figure(archive, metrics)


if __name__ == "__main__":
    main()
