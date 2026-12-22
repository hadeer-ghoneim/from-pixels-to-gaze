"""2D fixation count and density maps in image coordinates (origin top-left)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .fixation_processing import IMAGE_HEIGHT, IMAGE_WIDTH


def _inside(x: np.ndarray, y: np.ndarray, width: int, height: int) -> np.ndarray:
    return (x >= 0) & (x <= width) & (y >= 0) & (y <= height)


def count_map(
    x: Any, y: Any, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT,
    bin_size: int = 10,
) -> np.ndarray:
    """Fixation counts, shape (height/bin_size, width/bin_size).

    Out-of-bounds and non-finite points are not mapped (see `spatial_summary`).
    """
    if bin_size <= 0 or width % bin_size or height % bin_size:
        raise ValueError("bin_size must be positive and divide both image dimensions.")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")
    keep = _inside(x, y, width, height)
    counts, _, _ = np.histogram2d(
        y[keep], x[keep],
        bins=(np.arange(0, height + 1, bin_size), np.arange(0, width + 1, bin_size)),
    )
    return counts


def normalize_map(values: np.ndarray) -> np.ndarray:
    """Scale to sum to 1; an empty map stays all zeros."""
    values = np.asarray(values, dtype=float)
    total = values.sum()
    return values / total if total > 0 else np.zeros_like(values)


def smooth_map(values: np.ndarray, sigma_bins: float) -> np.ndarray:
    """Separable Gaussian smoothing with reflective boundaries (mass preserving)."""
    if sigma_bins < 0:
        raise ValueError("sigma_bins must be non-negative.")
    out = np.asarray(values, dtype=float).copy()
    if sigma_bins == 0:
        return out
    radius = int(np.ceil(3 * sigma_bins))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma_bins) ** 2)
    kernel /= kernel.sum()

    def convolve(vector: np.ndarray) -> np.ndarray:
        return np.convolve(np.pad(vector, radius, mode="symmetric"), kernel, mode="valid")

    for axis in (0, 1):
        out = np.apply_along_axis(convolve, axis, out)
    return out


def density_maps(
    x: Any, y: Any, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT,
    bin_size: int = 10, sigma_px: float = 30.0,
) -> dict[str, np.ndarray]:
    """Return count, normalized density and smoothed density maps."""
    counts = count_map(x, y, width, height, bin_size)
    return {
        "count": counts,
        "density": normalize_map(counts),
        "smoothed": normalize_map(smooth_map(counts, sigma_px / bin_size)),
    }


def spatial_summary(
    x: Any, y: Any, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT,
    bin_size: int = 10,
) -> dict[str, float]:
    """Location, spread and normalized entropy (0 = one bin, 1 = uniform)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = _inside(x, y, width, height)
    density = normalize_map(count_map(x, y, width, height, bin_size))
    p = density[density > 0]
    n = int(keep.sum())

    def stat(func: Any, values: np.ndarray) -> float:
        return float(func(values[keep])) if n else np.nan

    return {
        "n_total": x.size,
        "n_mapped": n,
        "n_excluded_from_map": x.size - n,
        "mean_x": stat(np.mean, x),
        "mean_y": stat(np.mean, y),
        "median_x": stat(np.median, x),
        "median_y": stat(np.median, y),
        "sd_x": stat(np.std, x),
        "sd_y": stat(np.std, y),
        "normalized_entropy": (
            float(-(p * np.log(p)).sum() / np.log(density.size)) if p.size else np.nan
        ),
    }
