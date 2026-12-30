"""Spatial scanpath summaries based on fixation order (no timing fields)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def scanpath_summary(fixations: pd.DataFrame) -> pd.DataFrame:
    """One row per trial with ordered locations and spatial path length in pixels."""
    required = {"trial_id", "participant", "image_id", "split", "fix_index", "x", "y"}
    missing = required - set(fixations.columns)
    if missing:
        raise ValueError(f"fixations missing columns: {sorted(missing)}")
    rows: list[dict] = []
    for trial_id, group in fixations.sort_values(["trial_id", "fix_index"]).groupby("trial_id", sort=False):
        g = group.reset_index(drop=True)
        xy = g[["x", "y"]].to_numpy(dtype=float)
        finite = np.isfinite(xy).all(axis=1)
        # Only consecutive original fixation indices form a path segment.
        index = g["fix_index"].to_numpy(dtype=int)
        consecutive = np.diff(index) == 1
        valid_pairs = consecutive & finite[:-1] & finite[1:] if len(g) > 1 else np.array([], dtype=bool)
        steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])) if len(g) > 1 else np.array([])
        steps = steps[valid_pairs]
        valid_xy = xy[finite]
        rows.append({
            "trial_id": trial_id,
            "participant": g["participant"].iloc[0],
            "image_id": g["image_id"].iloc[0],
            "split": g["split"].iloc[0],
            "n_fixations": int(len(g)),
            "n_valid_fixations": int(finite.sum()),
            "n_saccade_steps": int(valid_pairs.sum()),
            "first_x": float(valid_xy[0, 0]) if len(valid_xy) else np.nan,
            "first_y": float(valid_xy[0, 1]) if len(valid_xy) else np.nan,
            "last_x": float(valid_xy[-1, 0]) if len(valid_xy) else np.nan,
            "last_y": float(valid_xy[-1, 1]) if len(valid_xy) else np.nan,
            "path_length_px": float(steps.sum()) if len(steps) else (0.0 if len(g) <= 1 else np.nan),
            "mean_step_px": float(steps.mean()) if len(steps) else np.nan,
            "median_step_px": float(np.median(steps)) if len(steps) else np.nan,
        })
    return pd.DataFrame(rows)


def fixation_order_summary(fixations: pd.DataFrame) -> pd.DataFrame:
    """Spatial coordinate summaries by ordinal fixation index; no time interpretation."""
    return fixations.groupby("fix_index").agg(
        n_trials=("trial_id", "nunique"),
        mean_x=("x", "mean"), mean_y=("y", "mean"),
        sd_x=("x", "std"), sd_y=("y", "std"),
    ).reset_index()
