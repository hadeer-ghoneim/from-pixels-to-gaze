"""Distance-to-center and eccentricity analyses."""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

from .fixation_processing import IMAGE_HEIGHT, IMAGE_WIDTH, describe_values

DEFAULT_EDGES = tuple(np.linspace(0.0, 1.0, 11).round(2).tolist())


def add_center_distance(
    fixations: pd.DataFrame, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT
) -> pd.DataFrame:
    """Add distance and eccentricity columns (copy).

    center_dist_norm is distance / half-diagonal (1 at a corner);
    elliptical_ecc scales each axis by its own half-size (1 at an edge midpoint).
    """
    out = fixations.copy()
    dx = out["x"].astype(float) - width / 2
    dy = out["y"].astype(float) - height / 2
    out["center_dist_px"] = np.hypot(dx, dy)
    out["center_dist_norm"] = out["center_dist_px"] / np.hypot(width / 2, height / 2)
    out["ecc_x"] = dx / (width / 2)
    out["ecc_y"] = dy / (height / 2)
    out["elliptical_ecc"] = np.hypot(out["ecc_x"], out["ecc_y"])
    return out


@lru_cache(maxsize=16)
def _area_fractions(width: int, height: int, edges: tuple[float, ...]) -> np.ndarray:
    """Fraction of image pixels falling in each normalized-distance bin."""
    dx = np.arange(width) + 0.5 - width / 2
    dy = np.arange(height) + 0.5 - height / 2
    dist = np.hypot(dx[None, :], dy[:, None]) / np.hypot(width / 2, height / 2)
    return np.histogram(dist, bins=edges)[0] / dist.size


def distance_bins(
    distances_norm: Sequence[float] | pd.Series,
    edges: Sequence[float] = DEFAULT_EDGES,
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
) -> pd.DataFrame:
    """Bin normalized distances.

    relative_density > 1 means more fixations than expected if they were spread
    uniformly over the image area. Proportions use all finite distances.
    """
    edges_arr = np.asarray(edges, dtype=float)
    if edges_arr.size < 2 or np.any(np.diff(edges_arr) <= 0):
        raise ValueError("edges must be strictly increasing with at least two values.")
    values = np.asarray(distances_norm, dtype=float)
    values = values[np.isfinite(values)]
    counts = np.histogram(values, bins=edges_arr)[0]
    proportion = counts / values.size if values.size else np.zeros(counts.size)
    area = _area_fractions(width, height, tuple(edges_arr.tolist()))
    return pd.DataFrame({
        "bin_left": edges_arr[:-1],
        "bin_right": edges_arr[1:],
        "count": counts,
        "proportion": proportion,
        "area_fraction": area,
        "relative_density": np.divide(
            proportion, area, out=np.full(area.size, np.nan), where=area > 0
        ),
        "n_outside_edges": values.size - counts.sum(),
    })


def distance_summary(fixations: pd.DataFrame) -> pd.DataFrame:
    """Overall, initial (index 0) and first non-initial (index 1) distance statistics."""
    groups = {
        "all": fixations,
        "initial_fixation": fixations[fixations["fix_index"] == 0],
        "first_after_initial": fixations[fixations["fix_index"] == 1],
    }
    return pd.DataFrame([
        {"group": name, "measure": column, **describe_values(frame[column])}
        for name, frame in groups.items()
        for column in ("center_dist_px", "center_dist_norm", "elliptical_ecc")
    ])


def participant_center_bias(fixations: pd.DataFrame) -> pd.DataFrame:
    """Per participant: pooled statistics and a trial-weighted mean."""
    pooled = fixations.groupby("participant").agg(
        mean_center_dist=("center_dist_norm", "mean"),
        median_center_dist=("center_dist_norm", "median"),
        sd_center_dist=("center_dist_norm", "std"),
    )
    trial_means = fixations.groupby(["participant", "trial_id"])["center_dist_norm"].mean()
    pooled["trial_weighted_center_dist"] = trial_means.groupby("participant").mean()
    return pooled.reset_index()
