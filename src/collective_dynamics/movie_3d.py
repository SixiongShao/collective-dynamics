"""Draw the reference animation of one density and one directed 3D force."""
import json
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from PIL import Image

from .surfaces_3d import density_surfaces
from .gif_utils import save_gif
from .inverse_populations_nd import evaluate_kernels
from .three_dimensional import density_metrics


TRUE, FIT = "#16768A", "#C05A2E"
INK, MUTED, RULE = "#1E3140", "#495E6C", "#CEDADF"
TARGET, SOURCE = 5, 6  # Displayed type numbers are one-based.


def load_case(source):
    folder = source / "p7" / "vector_mix"
    record = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    protocol = record["protocol"]
    seed = protocol["test_seeds"][0]
    with np.load(folder / f"path_{seed}.npz") as path:
        actual, estimated = (path[key][:, TARGET, :] for key in ("truth", "estimate"))
    modes = np.asarray(protocol["modes"])
    surfaces = density_surfaces(actual, estimated, modes, grid_size=28)
    density_errors = [density_metrics(est, ref, modes)["density_error"]
                      for ref, est in zip(actual, estimated)]

    fitted = record["models"]["shared_patterns"]
    pair = [np.asarray(bank)[TARGET:TARGET+1, SOURCE:SOURCE+1]
            for bank in (protocol["generating_coefficients"], fitted["coefficients"])]
    corners = np.asarray(list(product((-1, 1), repeat=3)))
    probes = np.vstack((corners, np.eye(3), -np.eye(3))) * np.pi/2
    fields = [evaluate_kernels(c, np.asarray(protocol["waves"]), probes)[0, 0]
              for c in pair]
    # The distinct sine modes are orthogonal and have equal norm on the torus.
    # The ratios below therefore apply to the full field, beyond the 14 probes.
    true_norm = np.linalg.norm(pair[0])
    pair_error = np.linalg.norm(pair[1] - pair[0]) / true_norm
    strength = np.linalg.norm(pair[1]) / true_norm
    return surfaces, density_errors, protocol["bounds"], probes, fields, pair_error, strength


def cube(ax, extent, labels):
    for bound in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        bound(-extent, extent)
    ax.set_box_aspect((1, 1, 1), zoom=1.04)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    edges = []
    for direction in range(3):
        for signs in product((-extent, extent), repeat=2):
            line = np.empty((2, 3))
            line[:, direction] = (-extent, extent)
            line[:, np.arange(3) != direction] = signs
            edges.append(line)
    ax.add_collection3d(Line3DCollection(edges, colors="#CBD7DB", linewidths=.75, zorder=0))
    for label, coord in zip(labels, [(0, -1.10, -1.06), (1.10, 0, -1.06), (-1.08, -1.08, .15)]):
        ax.text(*(np.asarray(coord)*extent), label, color=MUTED, fontsize=9.2,
                ha="center", va="center", zorder=10)


def lit_mesh(ax, triangles, color):
    # With no polygon outlines or view-dependent lighting, brightness describes
    # 3D surface orientation consistently as the viewing angle changes.
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-14)
    light = np.array([-.48, -.62, .62])
    light /= np.linalg.norm(light)
    shade = .76 + .24*(normal @ light)
    base = np.array(to_rgb(color))
    rgb = np.clip(shade[:, None]*base + np.maximum(shade[:, None]-.76, 0)*.48, 0, 1)
    artist = Poly3DCollection(triangles, facecolors=rgb, edgecolors="none",
                              linewidths=0, antialiaseds=False, zsort="average", zorder=2)
    ax.add_collection3d(artist)
    return artist


def force_arrows(ax, probes, vectors, color):
    """Make solid arrows with shared length scale and origins in both views."""
    all_faces = []
    theta = np.arange(10)*2*np.pi/10
    for start, vector in zip(probes, vectors):
        length = .95*np.linalg.norm(vector)
        if length == 0:
            continue
        direction = vector/np.linalg.norm(vector)
        orth = np.eye(3)[np.argmin(np.abs(direction))]
        u = np.cross(direction, orth)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        ring = np.cos(theta)[:, None]*u + np.sin(theta)[:, None]*v
        tip = start + length*direction
        head = min(.38*length, .21)
        base = tip - head*direction
        head_radius, shaft_radius = .079, .030
        a, b, c = start+shaft_radius*ring, base+shaft_radius*ring, base+head_radius*ring
        for i in range(len(ring)):
            j = (i+1) % len(ring)
            all_faces.extend(((a[i], a[j], b[j]), (a[i], b[j], b[i]),
                              (c[i], c[j], tip), (c[j], c[i], base),
                              (a[j], a[i], start)))
    lit_mesh(ax, np.asarray(all_faces), color)
    ax.scatter(*probes.T, color="#657782", s=5, depthshade=False, zorder=3)


def hline(fig, left, right, y):
    fig.add_artist(Line2D((left, right), (y, y), transform=fig.transFigure,
                          color=RULE, lw=.85))


def build_movie(source, target):
    surfaces, errors, bounds, probes, fields, pair_error, strength = load_case(source)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(14.6, 6.35), dpi=140, facecolor="white")
    axes = [fig.add_axes((x, .150, .234, .506), projection="3d", computed_zorder=False)
            for x in (.018, .25, .523, .755)]
    for ax in axes[:2]:
        cube(ax, 2.15, ("x", "y", "z"))
    for ax, field, color in zip(axes[2:], fields, (TRUE, FIT)):
        cube(ax, 1.67, ("$r_x$", "$r_y$", "$r_z$"))
        force_arrows(ax, probes, field, color)

    fig.text(.034, .917, "Recovering seven hidden types in 3D", fontsize=25, weight="bold")
    hline(fig, .034, .965, .865)
    fig.text(.034, .790, "Density of type 6", fontsize=17, weight="bold")
    fig.text(.532, .790, "Interaction from type 7 to type 6", fontsize=17, weight="bold")
    interval = fig.text(.034, .736, "", fontsize=11.3, color=MUTED)
    fig.text(.532, .736, "Fixed force field  ·  Identical arrow scale", fontsize=11.3, color=MUTED)
    for x, caption, tint in zip((.135, .367, .640, .872),
                                ("True density", "Separated density", "True force", "Learned force"),
                                (TRUE, FIT, TRUE, FIT)):
        fig.text(x, .677, caption, color=tint, ha="center", fontsize=12.4, weight="bold")
    hline(fig, .034, .469, .162)
    hline(fig, .532, .965, .162)
    statistic = fig.text(.034, .098, "", fontsize=14.4, weight="bold")
    fig.text(.532, .098, f"Relative L² kernel error   {pair_error:.1%}", fontsize=14.4, weight="bold")
    fig.text(.034, .047, "Both surfaces mark the same density value.", color=MUTED, fontsize=10.4)
    fig.text(.532, .047, f"Learned force has {strength:.0%} of the true RMS strength.",
             color=MUTED, fontsize=10.4)

    frames, durations, surface_artists = [], [], []
    frames_per_window = 18
    for window, (left, right) in enumerate(bounds):
        for artist in surface_artists:
            artist.remove()
        surface_artists = [lit_mesh(ax, mesh, color) for ax, mesh, color in
                           zip(axes[:2], (surfaces.truth[window], surfaces.estimate[window]), (TRUE, FIT))]
        interval.set_text(f"Window average  ·  t = {left:.1f}–{right:.1f}")
        statistic.set_text(f"Relative L² density error   {errors[window]:.1%}")
        for index in range(frames_per_window):
            phase = 2*np.pi*(window*frames_per_window+index)/(len(bounds)*frames_per_window)
            for ax in axes:
                ax.view_init(elev=19 + 5*np.cos(phase), azim=-53 + 22*np.sin(phase))
            fig.canvas.draw()
            raster = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
            frames.append(raster.convert("RGB").resize((1460, 635), Image.Resampling.LANCZOS))
            durations.append(450 if index == 0 else 120)
    plt.close(fig)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_gif(frames, durations, target)
