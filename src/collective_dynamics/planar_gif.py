"""Render four-panel GIFs of interacting populations on the periodic square."""

from pathlib import Path

import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from .gif_utils import COLORS, save_gif


MIXED_COLOR = np.array([[58, 58, 58]])


TAU = 2 * np.pi
TRAIL_TIME = 0.6


def _centers(layers):
    """Circular means of the displayed positive density, in (x, y) grid radians."""
    positive = np.maximum(layers, 0)
    height, width = positive.shape[-2:]
    ex = np.exp(1j * TAU * (np.arange(width) + .5) / width)
    ey = np.exp(1j * TAU * (np.arange(height) + .5) / height)
    zx = positive.sum(axis=-2) @ ex
    zy = positive.sum(axis=-1) @ ey
    moments = np.stack((zx, zy), axis=-1)
    mass = positive.sum(axis=(-2, -1))
    # Near-uniform marginals have an unstable center even if their angle is finite.
    valid = (mass > 0) & (abs(moments).min(axis=-1) >= .15 * mass)
    return np.where(valid[..., None], np.angle(moments) % TAU, np.nan)


def _periodic_line(draw, start, stop, side, color, strength):
    """Draw a short torus segment, clipping translated copies at map boundaries."""
    delta = (stop - start + np.pi) % TAU - np.pi
    a = start / TAU * side
    b = (start + delta) / TAU * side
    for dx in (-side, 0, side):
        x0, x1 = a[0] + dx, b[0] + dx
        if min(x0, x1) > side or max(x0, x1) < 0:
            continue
        for dy in (-side, 0, side):
            y0, y1 = side - a[1] + dy, side - b[1] + dy
            if min(y0, y1) <= side and max(y0, y1) >= 0:
                line = (x0, y0, x1, y1)
                draw.line(line, fill=(255, 255, 255, int(225 * strength)), width=4)
                draw.line(line, fill=(*color, int(250 * strength)), width=2)


def _draw_trails(tile, centers, times, frame):
    draw = ImageDraw.Draw(tile, "RGBA")
    side = tile.width
    begin = np.searchsorted(times, times[frame] - TRAIL_TIME)
    for a, color in enumerate(COLORS[:centers.shape[1]].tolist()):
        for t in range(begin, frame):
            p, q = centers[t:t + 2, a]
            if np.isfinite([p, q]).all():
                age = (times[frame] - times[t]) / TRAIL_TIME
                _periodic_line(draw, p, q, side, color, 1 - .65 * min(age, 1))
    for a, color in enumerate(COLORS[:centers.shape[1]].tolist()):
        p = centers[frame, a]
        if np.isfinite(p).all():
            x, y = p[0] / TAU * side, (1 - p[1] / TAU) * side
            for dx in (-side, 0, side):
                for dy in (-side, 0, side):
                    cx, cy = x + dx, y + dy
                    if -5 < cx < side + 5 and -5 < cy < side + 5:
                        draw.ellipse((cx-4, cy-4, cx+4, cy+4), fill=tuple(color), outline="white", width=2)


def write_motion_gif(target, times, panels, width, stride, description, seed, scores):
    """Write synchronized aggregate, truth, separated and forward density maps.

    The density scale is fixed across all four panels and all frames. Each type's
    centroid and recent trajectory are computed independently in each labeled
    panel. Both axis resultants must be at least 0.15 for a center to be drawn.
    Scores are periodic label-preserving W1 in radians, with one column each for
    separation and forward prediction. Times are centers of the displayed windows.
    """
    times = np.asarray(times, dtype=float)
    scores = np.asarray(scores, dtype=float)
    panels = [np.asarray(p) for p in panels]
    if (len(panels) != 4 or times.ndim != 1 or len(times) == 0
            or np.any(np.diff(times) <= 0) or width <= 0 or stride <= 0
            or scores.shape != (len(times), 2) or not np.isfinite(scores).all()):
        raise ValueError("Need four density panels, ordered window centers and two finite W1 scores per frame")
    shape = panels[1].shape
    if (len(shape) != 4 or shape[0] != len(times) or shape[1] not in (2, 3, 4)
            or panels[0].shape != (len(times), 1, *shape[-2:])
            or any(p.shape != shape for p in panels[2:]) or shape[-2] != shape[-1]):
        raise ValueError("Expected aligned (time, population, y, x) square maps")
    populations = shape[1]
    peak = max(np.maximum(p, 0).sum(axis=1).max() for p in panels)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Need finite density maps with positive mass")
    tracks = [_centers(p) for p in panels[1:]]

    fonts = Path(get_data_path()) / "fonts" / "ttf"
    def font(size, bold=False):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(fonts / name), size)

    title, heading, body, small = font(26, True), font(17, True), font(14), font(12)
    ink, gray = "#172b36", "#4a5c64"
    template = Image.new("RGB", (710, 817), "white")
    d = ImageDraw.Draw(template)
    d.text((28, 16), f"{populations} interacting populations", font=title, fill=ink)
    d.text((28, 50), str(description), font=body, fill=gray)
    d.text((681, 20), f"Held-out path {seed}", anchor="ra", font=small, fill=gray)
    d.line((28, 77, 681, 77), fill="#ced7d8", width=1)
    side = 247
    locations = ((57, 147), (406, 147), (57, 465), (406, 465))
    labels = ("Observed density", "True labeled density", "Separated density", "Forward reconstruction")
    for (x, y), text in zip(locations, labels):
        d.text((x, y-44), text, font=heading, fill=ink)
        d.rectangle((x-1, y-1, x+side, y+side), outline="#8d9ca1")
        for fraction, mark in ((0, "0"), (.5, "π"), (1, "2π")):
            d.text((x + fraction*side, y+side+4), mark, anchor="mt", font=small, fill=gray)
            d.text((x-6, y + (1-fraction)*side), mark, anchor="rm", font=small, fill=gray)
        d.text((x+side+22, y+side+4), "x", anchor="mt", font=small, fill=gray)
        d.text((x-27, y+side/2), "y", anchor="mm", font=small, fill=gray)
    d.text((57, 126), "All types combined", font=small, fill=gray)
    d.text((406, 126), "Simulation labels", font=small, fill=gray)
    d.line((28, 741, 681, 741), fill="#ced7d8")
    for a, color in enumerate(COLORS[:populations].tolist()):
        x = 29 + 85*a
        d.ellipse((x, 757, x+11, 768), fill=tuple(color))
        d.text((x+16, 752), f"Type {a+1}", font=body, fill=ink)
    d.text((28, 780), "Dots mark circular centers. Tails show the last 0.6 time units.", font=small, fill=gray)
    d.text((403, 751), "Total density (square-root scale)", font=small, fill=gray)
    for dx in range(106):
        pixel = np.rint(255 + (MIXED_COLOR[0] - 255) * np.sqrt(dx / 105)).astype(int)
        d.line((422+dx, 778, 422+dx, 785), fill=tuple(pixel))
    d.text((417, 781), "0", anchor="rm", font=small, fill=gray)
    d.text((534, 781), f"{peak:.3f} per unit area", anchor="lm", font=small, fill=gray)
    frames = []
    for i, center in enumerate(times):
        frame = template.copy()
        draw = ImageDraw.Draw(frame)
        start, end = center-width/2, center+width/2
        draw.text((28, 83), f"Window {max(0.,start):.3f} – {end:.3f}", font=small, fill=ink)
        for j, ((x, y), series) in enumerate(zip(locations, panels)):
            colors = MIXED_COLOR if j == 0 else COLORS[:populations]
            tile = color_field(series[i], colors, peak).resize((side, side), Image.Resampling.BILINEAR)
            if j:
                _draw_trails(tile, tracks[j-1], times, i)
            frame.paste(tile, (x, y))
            if j >= 2:
                method = "From fluctuations" if j == 2 else "Learned-kernel rollout"
                draw.text((x, y-21), f"{method}   |   W₁ {scores[i,j-2]:.3f} rad", font=small, fill=gray)
        frames.append(frame)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_gif(frames, max(10, round(4000 * stride / 10) * 10), target)


def color_field(layers, colors, peak):
    """White denotes zero. Opacity is sqrt(total/peak); hue encodes the type mix."""
    positive = np.maximum(layers, 0)
    total = positive.sum(axis=0)
    # The shared square-root scale makes diffuse populations visible early in time.
    pigment = np.einsum("ayx,ac->yxc", positive, colors - 255)
    denominator = np.sqrt(total * peak)
    rgb = 255 + np.divide(pigment, denominator[..., None], out=np.zeros_like(pigment),
                          where=denominator[..., None] > 0)
    return Image.fromarray(np.rint(np.clip(rgb[::-1], 0, 255)).astype("uint8"))
