"""Luminance conversion and numpy-only filtering primitives.

Coordinate convention used across Part 3 (matches the fixation data):
x indexes columns (right), y indexes rows (down), origin at the top-left
corner of the image. Pixel (row r, col c) covers [c, c+1) x [r, r+1) and its
center is (c + 0.5, r + 0.5). Arrays are indexed [row, col] = [y, x].
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .feature_config import BOUNDARY_MODES, PreprocessingConfig
from .image_loader import load_image


@dataclass(frozen=True)
class PreparedImage:
    """Luminance image (float32, [0, 1], shape (H, W)) at the original size.

    `rgb` (optional) is the original sRGB-encoded image, float32 in [0, 1] with shape
    (H, W, 3), kept so that color features are never derived from the grayscale
    conversion. Gray source images are repeated across the three channels.
    """

    luminance: np.ndarray
    width: int
    height: int
    source_mode: str
    path: Path
    rgb: np.ndarray | None = None


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    """sRGB electro-optical transfer function for values in [0, 1]."""
    values = np.asarray(values, dtype=np.float32)
    return np.where(
        values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4
    ).astype(np.float32)


def to_luminance(
    pixels: np.ndarray,
    weights: tuple[float, float, float] = (0.2126, 0.7152, 0.0722),
    linearize: bool = False,
) -> np.ndarray:
    """Convert (H, W) gray or (H, W, 3) RGB pixels in [0, 1] to luminance (H, W)."""
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.ndim == 3 and pixels.shape[2] == 3:
        if linearize:
            pixels = srgb_to_linear(pixels)
        lum = pixels @ np.asarray(weights, dtype=np.float32)
    elif pixels.ndim == 2:
        lum = srgb_to_linear(pixels) if linearize else pixels.copy()
    else:
        raise ValueError(f"Unsupported pixel array shape {pixels.shape}")
    return np.clip(lum, 0.0, 1.0).astype(np.float32)


def prepare_image(
    path: str | Path, config: PreprocessingConfig, keep_rgb: bool = True
) -> PreparedImage:
    """Load an image once; return its luminance and (optionally) the original RGB.

    The luminance is computed exactly as in `prepare_luminance`. RGB is the
    decoded image before any conversion; gray images are repeated over 3 channels.
    """
    loaded = load_image(path, config.expected_size)
    lum = to_luminance(loaded.pixels, config.luminance_weights, config.linearize_srgb)
    rgb = None
    if keep_rgb:
        pixels = loaded.pixels
        rgb = pixels if pixels.ndim == 3 else np.repeat(pixels[:, :, None], 3, axis=2)
    return PreparedImage(lum, loaded.width, loaded.height, loaded.source_mode, loaded.path, rgb)


def prepare_luminance(path: str | Path, config: PreprocessingConfig) -> PreparedImage:
    """Load an image and return its luminance map at the original size."""
    return prepare_image(path, config, keep_rgb=False)


def _check_mode(mode: str) -> None:
    if mode not in BOUNDARY_MODES:
        raise ValueError(f"boundary mode must be one of {BOUNDARY_MODES}")


def gaussian_kernel_1d(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Normalized 1D Gaussian with half-width ceil(truncate * sigma)."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = int(np.ceil(truncate * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def _convolve_axis(arr: np.ndarray, kernel: np.ndarray, axis: int, mode: str) -> np.ndarray:
    radius = kernel.size // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad, mode=mode)
    n = arr.shape[axis]
    kernel = kernel.astype(arr.dtype)
    out = np.zeros_like(arr)
    for i, weight in enumerate(kernel):
        index = [slice(None), slice(None)]
        index[axis] = slice(i, i + n)
        out += weight * padded[tuple(index)]
    return out


def gaussian_filter(arr: np.ndarray, sigma: float, mode: str = "reflect") -> np.ndarray:
    """Separable Gaussian smoothing of a 2D array; output has the input's shape/dtype."""
    _check_mode(mode)
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError("gaussian_filter expects a 2D array")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    kernel = gaussian_kernel_1d(sigma)
    return _convolve_axis(_convolve_axis(arr, kernel, 1, mode), kernel, 0, mode)


def block_grid(size: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) pixel edges of storage cells along one axis.

    The last cell is partial when `stride` does not divide `size`.
    """
    starts = np.arange(0, size, stride)
    ends = np.minimum(starts + stride, size)
    return starts, ends


def block_mean(arr: np.ndarray, stride: int) -> np.ndarray:
    """Average non-overlapping stride x stride blocks over the last two axes."""
    arr = np.asarray(arr)
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if stride == 1:
        return arr.copy()
    h, w = arr.shape[-2:]
    rows, row_end = block_grid(h, stride)
    cols, col_end = block_grid(w, stride)
    summed = np.add.reduceat(arr, rows, axis=-2)
    summed = np.add.reduceat(summed, cols, axis=-1)
    counts = (row_end - rows)[:, None] * (col_end - cols)[None, :]
    return (summed / counts.astype(arr.dtype)).astype(arr.dtype)
