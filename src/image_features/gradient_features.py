"""Sobel image gradients.

* Operator: 3x3 Sobel divided by 8, so gx, gy are approximately the derivative
  of luminance per pixel (a ramp L = col gives gx = 1).
* gx: change along +x (columns); gy: change along +y (rows, downward).
* Orientation = arctan2(gy, gx) in radians, range (-pi, pi]: the direction of
  increasing luminance, measured from +x toward +y (clockwise on screen). The
  edge itself runs perpendicular to it. `undirected=True` folds to [0, pi).
  Orientation is meaningless where the magnitude is ~0.
* Boundary: configured padding mode (reflect gives a zero normal gradient at
  the border; edge replicates the border pixel).
"""
from __future__ import annotations

import numpy as np

from .feature_config import GradientConfig
from .image_preprocessing import _check_mode, block_mean


def sobel_gradients(lum: np.ndarray, boundary: str = "reflect") -> tuple[np.ndarray, np.ndarray]:
    """Return (gx, gy), float32, same shape as `lum`."""
    _check_mode(boundary)
    lum = np.asarray(lum, dtype=np.float32)
    p = np.pad(lum, 1, mode=boundary)
    gx = (
        (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    ) / 8.0
    gy = (
        (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    ) / 8.0
    return gx.astype(np.float32), gy.astype(np.float32)


def gradient_magnitude(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    return np.hypot(gx, gy).astype(np.float32)


def gradient_orientation(gx: np.ndarray, gy: np.ndarray, undirected: bool = False) -> np.ndarray:
    """Gradient direction in radians (see module docstring)."""
    angle = np.arctan2(gy, gx)
    return np.mod(angle, np.pi) if undirected else angle


def extract_gradient_features(
    lum: np.ndarray, config: GradientConfig, boundary: str = "reflect"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars). Orientation is derived from stored gx, gy.

    Block averaging gx and gy (not the angle) keeps orientation well defined;
    it also cancels opposing gradients inside a block.
    """
    gx, gy = sobel_gradients(lum, boundary)
    magnitude = gradient_magnitude(gx, gy)
    maps = {
        "grad_x": block_mean(gx, config.stride),
        "grad_y": block_mean(gy, config.stride),
        "grad_magnitude": block_mean(magnitude, config.stride),
    }
    scalars = {"global_mean_magnitude": np.asarray(magnitude.mean(dtype=np.float64))}
    return maps, scalars
