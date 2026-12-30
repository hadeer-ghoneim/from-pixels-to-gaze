"""Spatial scanpath metrics operating on normalized [0, 1] coordinates."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def _path(points) -> np.ndarray:
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("a scanpath must have shape (n_fixations, 2)")
    arr = arr[np.isfinite(arr).all(axis=1)]
    if len(arr) == 0:
        raise ValueError("scanpath contains no finite coordinates")
    return arr


def dtw_distance(path_a, path_b) -> float:
    """Mean-cost Euclidean dynamic time warping distance (normalized units)."""
    a, b = _path(path_a), _path(path_b)
    distances = cdist(a, b, metric="euclidean")
    costs = np.full((len(a) + 1, len(b) + 1), np.inf, dtype=float)
    costs[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            costs[i, j] = distances[i - 1, j - 1] + min(
                costs[i - 1, j], costs[i, j - 1], costs[i - 1, j - 1]
            )
    return float(costs[-1, -1] / (len(a) + len(b)))


def symmetric_chamfer_distance(path_a, path_b) -> float:
    """Symmetric mean nearest-neighbor distance; ignores fixation ordering."""
    a, b = _path(path_a), _path(path_b)
    distances = cdist(a, b, metric="euclidean")
    return float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) / 2.0)


def discrete_frechet_distance(path_a, path_b) -> float:
    """Discrete Fréchet distance, preserving path order and geometry."""
    a, b = _path(path_a), _path(path_b)
    distances = cdist(a, b, metric="euclidean")
    ca = np.full(distances.shape, np.nan, dtype=float)
    for i in range(len(a)):
        for j in range(len(b)):
            if i == 0 and j == 0:
                ca[i, j] = distances[i, j]
            elif i == 0:
                ca[i, j] = max(ca[i, j - 1], distances[i, j])
            elif j == 0:
                ca[i, j] = max(ca[i - 1, j], distances[i, j])
            else:
                ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), distances[i, j])
    return float(ca[-1, -1])


def path_length(path) -> float:
    points = _path(path)
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.0


def compare_scanpaths(path_a, path_b) -> dict[str, float]:
    """Return interpretable spatial metrics; lower distances indicate closer paths."""
    a, b = _path(path_a), _path(path_b)
    return {
        "dtw_mean_distance": dtw_distance(a, b),
        "discrete_frechet_distance": discrete_frechet_distance(a, b),
        "symmetric_chamfer_distance": symmetric_chamfer_distance(a, b),
        "first_fixation_distance": float(np.linalg.norm(a[0] - b[0])),
        "last_fixation_distance": float(np.linalg.norm(a[-1] - b[-1])),
        "fixation_count_a": int(len(a)),
        "fixation_count_b": int(len(b)),
        "fixation_count_abs_error": int(abs(len(a) - len(b))),
        "path_length_a": path_length(a),
        "path_length_b": path_length(b),
    }
