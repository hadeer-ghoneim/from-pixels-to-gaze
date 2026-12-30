"""Compare saliency-driven virtual paths with COCO-FreeView human paths.

Input tables require image_id, fix_index, x, y. Human data should additionally
contain trial_id and participant. All paths are normalized using image dimensions
before comparison, making distances comparable across image sizes.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .scanpath_metrics import compare_scanpaths


def _valid_path(frame: pd.DataFrame, width: int, height: int) -> np.ndarray:
    ordered = frame.sort_values("fix_index")
    xy = ordered[["x", "y"]].to_numpy(dtype=float)
    valid = np.isfinite(xy).all(axis=1)
    xy = xy[valid]
    if len(xy) == 0:
        return np.empty((0, 2), dtype=float)
    xy[:, 0] = np.clip(xy[:, 0] / max(width - 1, 1), 0.0, 1.0)
    xy[:, 1] = np.clip(xy[:, 1] / max(height - 1, 1), 0.0, 1.0)
    return xy


def evaluate_virtual_against_humans(
    human_fixations: pd.DataFrame,
    virtual_fixations: pd.DataFrame,
    *,
    width: int = 1680,
    height: int = 1050,
) -> pd.DataFrame:
    """Compare each image's virtual scanpath with every available human trial."""
    required = {"image_id", "fix_index", "x", "y"}
    for label, frame in (("human_fixations", human_fixations), ("virtual_fixations", virtual_fixations)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
    group_cols = [c for c in ("trial_id", "participant") if c in human_fixations.columns]
    if not group_cols:
        raise ValueError("human_fixations must contain trial_id or participant")

    rows = []
    for image_id, virtual_group in virtual_fixations.groupby("image_id", sort=False):
        virtual_path = _valid_path(virtual_group, width, height)
        if len(virtual_path) == 0:
            continue
        humans = human_fixations[human_fixations["image_id"] == image_id]
        if humans.empty:
            continue
        keys = ["image_id", *group_cols]
        for key, human_group in humans.groupby(keys, sort=False, dropna=False):
            human_path = _valid_path(human_group, width, height)
            if len(human_path) == 0:
                continue
            if not isinstance(key, tuple):
                key = (key,)
            metadata = dict(zip(keys, key))
            rows.append({**metadata, **compare_scanpaths(virtual_path, human_path)})
    return pd.DataFrame(rows)


def human_human_baseline(
    human_fixations: pd.DataFrame,
    *,
    width: int = 1680,
    height: int = 1050,
    max_pairs_per_image: int | None = None,
) -> pd.DataFrame:
    """Pairwise human-human distances for the same image (reference variability)."""
    required = {"image_id", "trial_id", "participant", "fix_index", "x", "y"}
    missing = required - set(human_fixations.columns)
    if missing:
        raise ValueError(f"human_fixations missing columns: {sorted(missing)}")
    rows = []
    for image_id, image_group in human_fixations.groupby("image_id", sort=False):
        paths = []
        for trial_id, trial in image_group.groupby("trial_id", sort=False):
            path = _valid_path(trial, width, height)
            if len(path):
                paths.append((trial_id, trial["participant"].iloc[0], path))
        pairs = list(combinations(paths, 2))
        if max_pairs_per_image is not None:
            pairs = pairs[:max_pairs_per_image]
        for left, right in pairs:
            rows.append({
                "image_id": image_id,
                "trial_id_a": left[0], "participant_a": left[1],
                "trial_id_b": right[0], "participant_b": right[1],
                **compare_scanpaths(left[2], right[2]),
            })
    return pd.DataFrame(rows)


def summarize_evaluation(virtual_human: pd.DataFrame, human_human: pd.DataFrame) -> pd.DataFrame:
    """Summarize metric distributions without treating trials as independent images."""
    metrics = [
        "dtw_mean_distance", "discrete_frechet_distance", "symmetric_chamfer_distance",
        "first_fixation_distance", "last_fixation_distance", "fixation_count_abs_error",
    ]
    rows = []
    for label, frame in (("virtual_vs_human", virtual_human), ("human_vs_human", human_human)):
        for metric in metrics:
            if metric not in frame:
                continue
            values = pd.to_numeric(frame[metric], errors="coerce").dropna()
            rows.append({
                "comparison": label,
                "metric": metric,
                "n_comparisons": int(values.size),
                "mean": float(values.mean()) if len(values) else np.nan,
                "median": float(values.median()) if len(values) else np.nan,
                "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            })
    return pd.DataFrame(rows)
