"""
Virtual gaze generation from integrated saliency maps.

Project defaults:
  saliency maps: outputs/integrated_saliency_pilot_v2/maps/<image_id>/saliency_maps.npz
  map key: integrated_equal_weight
  image coordinate system: 1680 x 1050 pixels

This module does not read validation/test durations. The evaluation script
builds duration/count pools from training records only.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter


def load_integrated_saliency_map(
    npz_path: str,
    key: str = "integrated_equal_weight",
) -> tuple[np.ndarray, int, int]:
    """Load the integrated map and image dimensions from a saved NPZ file."""
    with np.load(npz_path, allow_pickle=False) as data:
        if key not in data.files:
            raise KeyError(
                f"'{key}' not found in {npz_path}. Available keys: {data.files}"
            )

        saliency = np.asarray(data[key], dtype=np.float32)
        image_width = int(np.asarray(data["image_width"]).squeeze()) if "image_width" in data.files else 1680
        image_height = int(np.asarray(data["image_height"]).squeeze()) if "image_height" in data.files else 1050

    if saliency.ndim != 2:
        raise ValueError(f"Expected a 2D saliency map, got shape {saliency.shape}.")
    if not np.all(np.isfinite(saliency)):
        raise ValueError(f"Saliency map contains NaN/Inf values: {npz_path}")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    saliency = np.maximum(saliency, 0.0)
    if float(saliency.max()) <= 0:
        raise ValueError(f"Saliency map has no positive values: {npz_path}")

    return saliency, image_width, image_height


def sample_durations_within_window(
    training_durations_ms: Sequence[float],
    n_fixations: int,
    window_ms: float = 5000.0,
    rng: np.random.Generator | None = None,
) -> list[float]:
    """
    Sample empirical fixation durations from TRAIN only.

    If the sampled sum crosses the presentation window, only the final
    fixation is truncated at the remaining time. If the sum is shorter than
    the window, the unused time is left unused (e.g. saccades/other intervals).
    """
    rng = rng or np.random.default_rng()
    pool = np.asarray(training_durations_ms, dtype=float)
    pool = pool[np.isfinite(pool) & (pool > 0)]

    if pool.size == 0:
        raise ValueError("The training duration pool is empty.")
    if n_fixations <= 0:
        return []
    if window_ms <= 0:
        raise ValueError("window_ms must be positive.")

    sampled = rng.choice(pool, size=n_fixations, replace=True).astype(float)
    fitted: list[float] = []
    elapsed = 0.0

    for duration in sampled:
        remaining = window_ms - elapsed
        if remaining <= 0:
            break
        accepted = min(float(duration), remaining)
        if accepted > 0:
            fitted.append(accepted)
            elapsed += accepted
        if elapsed >= window_ms:
            break

    return fitted


def generate_virtual_scanpath(
    saliency_map: np.ndarray,
    image_width: int,
    image_height: int,
    durations_ms: Sequence[float],
    ior_sigma: float = 3.0,
    ior_strength: float = 0.85,
    smooth_sigma: float = 1.15,
) -> list[dict]:
    """
    Greedy saliency-peak selection with spatial inhibition of return.

    Returns one dictionary per virtual fixation. Coordinates are in image
    pixels. Durations are supplied by the caller and are not invented here.
    """
    saliency = np.asarray(saliency_map, dtype=np.float32)
    if saliency.ndim != 2:
        raise ValueError("saliency_map must be a 2D array.")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    durations = [float(x) for x in durations_ms]
    if not durations:
        return []

    work = np.maximum(saliency, 0.0)
    work = gaussian_filter(work, sigma=smooth_sigma)
    peak = float(work.max())
    if peak <= 0:
        raise ValueError("Cannot generate a scanpath from an all-zero map.")
    work = work / peak

    height, width = work.shape
    scanpath: list[dict] = []
    inhibition = np.zeros_like(work, dtype=np.float32)

    for index, duration in enumerate(durations):
        scores = np.clip(work - inhibition, 0.0, None)
        flat_index = int(np.argmax(scores))
        row, col = np.unravel_index(flat_index, scores.shape)
        strength = float(scores[row, col])

        # Map-cell centers are projected to the original image coordinate system.
        x = (float(col) + 0.5) * image_width / width
        y = (float(row) + 0.5) * image_height / height

        scanpath.append(
            {
                "fixation_index": index,
                "x": float(np.clip(x, 0, image_width - 1)),
                "y": float(np.clip(y, 0, image_height - 1)),
                "map_x": int(col),
                "map_y": int(row),
                "saliency_strength": strength,
                "duration_ms": float(duration),
            }
        )

        impulse = np.zeros_like(work, dtype=np.float32)
        impulse[row, col] = 1.0
        inhibition += (
            float(ior_strength)
            * max(strength, 0.15)
            * gaussian_filter(impulse, sigma=ior_sigma)
        )

    return scanpath
