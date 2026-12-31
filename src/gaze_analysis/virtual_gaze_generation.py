"""Feature-driven ranked virtual scanpaths and relative dwell-time estimates.

This module is deliberately independent of human fixation labels. It consumes
only the integrated image saliency map and optional image-feature maps.
The generated path is a deterministic visual-feature ranking, not a claim to
predict an individual observer's actual gaze order or fixation durations.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter


DURATION_MIN_MS = 180.0
DURATION_MAX_MS = 500.0
DWELL_COMPONENT_WEIGHTS = {
    "saliency_strength": 0.30,
    "peak_prominence": 0.25,
    "local_complexity": 0.20,
    "spatial_frequency_energy": 0.15,
    "peak_isolation": 0.10,
}


def _robust_unit(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.float32)
    lo, hi = np.nanpercentile(arr[finite], [5, 95])
    if hi <= lo + 1e-8:
        lo, hi = float(np.nanmin(arr[finite])), float(np.nanmax(arr[finite]))
    out = np.zeros(arr.shape, dtype=np.float32)
    if hi > lo:
        out[finite] = np.clip((arr[finite] - lo) / (hi - lo), 0.0, 1.0)
    return out

def finite_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Average finite values only, preserving NaN where no valid value exists."""
    array = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(array)
    totals = np.sum(np.where(valid, array, 0.0), axis=axis)
    counts = np.sum(valid, axis=axis)

    result = np.full(totals.shape, np.nan, dtype=np.float32)
    np.divide(totals, counts, out=result, where=counts > 0)
    return result

def _feature_field(feature_maps: Mapping[str, np.ndarray] | None, names: tuple[str, ...], shape: tuple[int, int]) -> np.ndarray | None:
    if not feature_maps:
        return None
    fields = []
    for name in names:
        if name not in feature_maps:
            continue
        value = np.asarray(feature_maps[name], dtype=np.float32)
        if name == "gabor_frequency_energy":
            # Stored Gabor wavelengths are ordered shortest to longest; index 0
            # is therefore the highest spatial-frequency channel.
            if value.ndim == 3:
                value = value[0]
            elif value.ndim > 3:
                value = finite_mean(value.reshape((-1, *value.shape[-3:]))[:, 0], axis=0)
        elif name in ("local_fft_band_fraction", "local_fft_band_rms"):
            # Local FFT bands are ordered low, mid, high; retain the high band.
            if value.ndim == 3 and value.shape[0] == 3:
                value = value[2]
            elif value.ndim == 4 and value.shape[-3] == 3:
                value = finite_mean(value[..., 2, :, :], axis=0)
            elif value.ndim > 2:
                value = finite_mean(value.reshape((-1, *value.shape[-2:])), axis=0)
        elif value.ndim > 2:
            value = finite_mean(value.reshape((-1, *value.shape[-2:])), axis=0)
        if value.ndim != 2:
            continue
        if value.shape != shape:
            # Feature maps are expected to share the image's stored spatial grid.
            # Resampling is intentionally not guessed here.
            continue
        fields.append(_robust_unit(value))
    return np.mean(fields, axis=0) if fields else None


def _local_peak_density(saliency: np.ndarray, radius: int) -> np.ndarray:
    size = max(3, 2 * int(radius) + 1)
    local_max = maximum_filter(saliency, size=size, mode="nearest")
    threshold = max(0.05, float(np.nanpercentile(saliency, 75)))
    peaks = ((saliency >= local_max - 1e-7) & (saliency >= threshold)).astype(np.float32)
    density = uniform_filter(peaks, size=size, mode="nearest")
    return _robust_unit(density)


def estimate_feature_driven_durations(
    saliency_map: np.ndarray,
    points_grid_xy: list[tuple[int, int]],
    *,
    feature_maps: Mapping[str, np.ndarray] | None = None,
    min_duration_ms: float = DURATION_MIN_MS,
    max_duration_ms: float = DURATION_MAX_MS,
    component_weights: Mapping[str, float] | None = None,
) -> list[dict[str, float]]:
    """Estimate relative dwell times from visual features, never human T values.

    The fixed weighted heuristic is an explicit, testable starting hypothesis;
    its coefficients are not fitted to COCO-FreeView. Durations are estimates,
    not measured or validated human dwell times, and are not forced to sum to
    the image-presentation window.
    """
    sal = np.asarray(saliency_map, dtype=np.float32)
    if sal.ndim != 2 or not np.isfinite(sal).any():
        raise ValueError("saliency_map must be a finite 2-D array")
    if not (0 < min_duration_ms <= max_duration_ms):
        raise ValueError("Duration bounds must satisfy 0 < min <= max")

    clean = np.where(np.isfinite(sal), sal, 0.0)
    clean = _robust_unit(clean)
    h, w = clean.shape
    radius = max(2, int(round(min(h, w) * 0.035)))
    local_mean = gaussian_filter(clean, sigma=max(1.0, radius / 2.0))
    prominence = _robust_unit(np.maximum(clean - local_mean, 0.0))

    # Local complexity uses measured feature maps where available; the
    # saliency-gradient term is a fallback and never imports gaze annotations.
    complexity_fields = []
    local_contrast = _feature_field(feature_maps, ("local_contrast",), clean.shape)
    gradient = _feature_field(feature_maps, ("grad_magnitude", "gradient_magnitude"), clean.shape)
    if local_contrast is not None:
        complexity_fields.append(local_contrast)
    if gradient is not None:
        complexity_fields.append(gradient)
    complexity = np.mean(complexity_fields, axis=0) if complexity_fields else np.zeros_like(clean)

    frequency = _feature_field(
        feature_maps,
        ("gabor_frequency_energy", "local_fft_band_fraction", "local_fft_band_rms"),
        clean.shape,
    )
    if frequency is None:
        frequency = np.zeros_like(clean)

    peak_density = _local_peak_density(clean, radius)
    peak_isolation = 1.0 - peak_density
    weights = dict(DWELL_COMPONENT_WEIGHTS if component_weights is None else component_weights)
    if set(weights) != set(DWELL_COMPONENT_WEIGHTS) or any(not np.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError(f"component_weights must contain exactly {tuple(DWELL_COMPONENT_WEIGHTS)} with nonnegative finite values")
    weight_total = float(sum(weights.values()))
    if weight_total <= 0:
        raise ValueError("At least one dwell-time component weight must be positive")
    weights = {key: value / weight_total for key, value in weights.items()}
    composite = (
        weights["saliency_strength"] * clean
        + weights["peak_prominence"] * prominence
        + weights["local_complexity"] * complexity
        + weights["spatial_frequency_energy"] * frequency
        + weights["peak_isolation"] * peak_isolation
    )
    selected = []
    for x, y in points_grid_xy:
        selected.append(float(composite[int(y), int(x)]))
    selected_values = np.asarray(selected, dtype=np.float32)
    if selected_values.size == 1 or float(np.ptp(selected_values)) <= 1e-8:
        # A single/flat set of ranked points has no relative ordering in dwell score.
        scores = np.full(selected_values.shape, 0.5, dtype=np.float32)
    else:
        scores = _robust_unit(selected_values)
    durations = min_duration_ms + scores * (max_duration_ms - min_duration_ms)
    return [
        {
            "estimated_duration_ms": float(round(duration, 1)),
            "dwell_score": float(round(score, 4)),
            "saliency_strength": float(round(float(clean[y, x]), 4)),
            "peak_prominence": float(round(float(prominence[y, x]), 4)),
            "local_complexity": float(round(float(complexity[y, x]), 4)),
            "spatial_frequency_energy": float(round(float(frequency[y, x]), 4)),
            "local_peak_density": float(round(float(peak_density[y, x]), 4)),
        }
        for (x, y), duration, score in zip(points_grid_xy, durations, scores)
    ]


def generate_feature_driven_scanpath(
    saliency_map: np.ndarray,
    image_width: int,
    image_height: int,
    *,
    count: int = 8,
    feature_maps: Mapping[str, np.ndarray] | None = None,
    duration_saliency_map: np.ndarray | None = None,
    smooth_sigma: float = 1.15,
    nms_radius_fraction: float = 0.055,
    min_duration_ms: float = DURATION_MIN_MS,
    max_duration_ms: float = DURATION_MAX_MS,
    component_weights: Mapping[str, float] | None = None,
    candidate_mode: str = "local_maxima",
) -> list[dict]:
    """Select spatially separated points and attach feature-based dwell estimates.

    ``local_maxima`` prioritizes distinct saliency peaks. ``dense`` ranks all
    map locations and applies NMS, which is appropriate for a smooth unimodal
    spatial prior such as a Gaussian center-bias map.
    """
    sal = np.asarray(saliency_map, dtype=np.float32)
    if sal.ndim != 2 or not np.isfinite(sal).any():
        raise ValueError("saliency_map must be a finite 2-D array")
    if image_width <= 0 or image_height <= 0 or count < 1:
        raise ValueError("Image dimensions and count must be positive")
    clean = np.where(np.isfinite(sal), sal, 0.0)
    smooth_raw = gaussian_filter(clean, sigma=smooth_sigma)
    smooth = _robust_unit(smooth_raw)
    h, w = smooth.shape
    radius = max(2, int(round(min(h, w) * nms_radius_fraction)))
    window = 2 * radius + 1
    if not np.any(smooth > 0.05):
        raise ValueError("Integrated saliency map has no meaningful positive peaks")
    if candidate_mode not in {"local_maxima", "dense"}:
        raise ValueError("candidate_mode must be 'local_maxima' or 'dense'")

    flat_values = smooth_raw.ravel()
    if candidate_mode == "local_maxima":
        local_max = maximum_filter(smooth_raw, size=window, mode="nearest")
        tolerance = max(float(np.nanmax(np.abs(smooth_raw))) * 1e-7, 1e-12)
        candidate_mask = (smooth_raw >= local_max - tolerance) & (smooth > 0.05)
        candidates = np.flatnonzero(candidate_mask)
    else:
        # A Gaussian spatial prior has one local maximum by construction.
        # Dense ranking plus NMS yields multiple distinct samples from its
        # high-probability central region without inventing extra local peaks.
        candidates = np.flatnonzero(smooth > 0.0)

    order = candidates[np.argsort(flat_values[candidates], kind="stable")[::-1]]

    selected_grid: list[tuple[int, int, float]] = []

    def add_candidates(candidate_order: np.ndarray, min_distance: float) -> None:
        min_distance2 = float(min_distance * min_distance)
        for flat in candidate_order:
            y, x = np.unravel_index(int(flat), smooth.shape)
            if all((x - sx) ** 2 + (y - sy) ** 2 >= min_distance2
                   for sx, sy, _ in selected_grid):
                selected_grid.append((int(x), int(y), float(smooth[y, x])))
                if len(selected_grid) >= count:
                    return

    add_candidates(order, radius)

    # Some maps contain fewer distinct local maxima than the requested
    # scanpath length. Fill remaining slots from the ranked map, gradually
    # relaxing NMS rather than silently returning an unexpectedly short path.
    if len(selected_grid) < count and candidate_mode == "local_maxima":
        dense_order = np.flatnonzero(smooth > 0.0)
        dense_order = dense_order[np.argsort(flat_values[dense_order], kind="stable")[::-1]]
        for relaxed_radius in (max(1.0, radius * 0.65), max(1.0, radius * 0.4), 1.0, 0.0):
            add_candidates(dense_order, relaxed_radius)
            if len(selected_grid) >= count:
                break
    points_xy = [
        (int(np.clip(round((x + 0.5) * image_width / w), 0, image_width - 1)),
         int(np.clip(round((y + 0.5) * image_height / h), 0, image_height - 1)))
        for x, y, _ in selected_grid
    ]
    # Spatial-prior ablations alter peak selection only. Dwell-time estimates
    # use the feature-only saliency field so center bias cannot directly inflate
    # estimated durations.
    duration_field = clean if duration_saliency_map is None else np.asarray(duration_saliency_map, dtype=np.float32)
    if duration_field.shape != clean.shape or not np.isfinite(duration_field).any():
        raise ValueError("duration_saliency_map must be finite and match saliency_map shape")
    dwell = estimate_feature_driven_durations(
        duration_field, [(gx, gy) for gx, gy, _ in selected_grid], feature_maps=feature_maps,
        min_duration_ms=min_duration_ms, max_duration_ms=max_duration_ms,
        component_weights=component_weights,
    )
    result = []
    for index, ((gx, gy, strength), (x, y), timing) in enumerate(zip(selected_grid, points_xy, dwell), start=1):
        result.append({
            "fixation_index": index - 1,
            "index": index,
            "x": x,
            "y": y,
            "map_x": gx,
            "map_y": gy,
            "saliency_strength": float(round(strength, 4)),
            **timing,
        })
    return result


# Backward-compatible loader retained for existing research utilities.
def load_integrated_saliency_map(npz_path: str, key: str = "integrated_equal_weight") -> tuple[np.ndarray, int, int]:
    with np.load(npz_path, allow_pickle=False) as data:
        if key not in data.files:
            raise KeyError(f"'{key}' not found in {npz_path}. Available keys: {data.files}")
        saliency = np.asarray(data[key], dtype=np.float32)
        image_width = int(np.asarray(data["image_width"]).squeeze()) if "image_width" in data.files else 1680
        image_height = int(np.asarray(data["image_height"]).squeeze()) if "image_height" in data.files else 1050
    if saliency.ndim != 2 or not np.all(np.isfinite(saliency)):
        raise ValueError(f"Expected a finite 2D saliency map: {npz_path}")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")
    return np.maximum(saliency, 0.0), image_width, image_height
