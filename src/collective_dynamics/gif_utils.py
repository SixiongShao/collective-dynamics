"""Consistent palette and atomic encoding for diagnostic movies."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image


COLORS = np.array([[30, 99, 192], [213, 89, 24], [13, 133, 93], [157, 52, 153]])


def save_gif(frames, duration, target):
    """Use the same 256 colors in every frame to avoid a flickering palette."""
    # Balance occupied RGB bins so a small, dense patch gets palette entries
    # even when most map pixels in most frames are nearly white.
    samples = np.concatenate([np.asarray(im)[::5, ::5].reshape(-1, 3) for im in frames])
    levels = samples.astype(np.int32) // 8
    bins = levels @ np.array([1024, 32, 1])
    counts = np.bincount(bins, minlength=32768)
    used = counts > 0
    centroids = np.column_stack([np.bincount(bins, weights=c, minlength=32768)[used] / counts[used]
                                 for c in samples.T])
    repeats = np.clip(np.sqrt(counts[used]).astype(int), 1, 8)
    palette_samples = np.repeat(centroids.round().astype(np.uint8), repeats, axis=0)
    atlas = Image.fromarray(palette_samples[None])
    # Reserve exact legend colors and a neutral ramp. The map pixels alone cover
    # mostly light mixtures and otherwise the GIF may remap legend dots to gray.
    neutral = np.repeat(np.linspace(58, 255, 24).round().astype(int)[:, None], 3, axis=1)
    reserved = np.vstack([COLORS, neutral, [[32, 42, 53], [70, 83, 99]]])
    learned_colors = 256 - len(reserved)
    palette = atlas.quantize(colors=learned_colors, method=Image.Quantize.MEDIANCUT)
    palette.putpalette(palette.getpalette()[:3 * learned_colors] + reserved.ravel().tolist())
    indexed = [im.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for im in frames]
    with NamedTemporaryFile(dir=target.parent, prefix=target.stem, suffix=".tmp", delete=False) as temp:
        pending = Path(temp.name)
    try:
        indexed[0].save(pending, format="GIF", save_all=True, append_images=indexed[1:],
                        duration=duration, loop=0, optimize=False, disposal=1)
        with Image.open(pending) as movie:
            if movie.n_frames != len(frames) or movie.info.get("loop") != 0:
                raise RuntimeError("Encoded GIF frame count or looping disagrees with the requested movie")
            movie.seek(movie.n_frames - 1)
            movie.load()
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
