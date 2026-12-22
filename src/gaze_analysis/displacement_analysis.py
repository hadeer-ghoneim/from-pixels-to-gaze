"""Euclidean displacement between consecutive fixations (no velocities)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fixation_processing import describe_values


def compute_displacements(fixations: pd.DataFrame) -> pd.DataFrame:
    """One row per consecutive pair within a trial.

    Pairs are consecutive only if their original indices differ by 1.
    Pairs with non-finite coordinates are kept as NaN.
    """
    ordered = fixations.sort_values(["trial_id", "fix_index"])
    previous = ordered.groupby("trial_id")[["x", "y", "fix_index"]].shift()
    valid = (ordered["fix_index"] - previous["fix_index"]) == 1
    current, previous = ordered[valid], previous[valid]

    out = current[["trial_id", "participant", "image_id", "split"]].copy()
    out["from_index"] = previous["fix_index"].astype(int)
    out["to_index"] = current["fix_index"].astype(int)
    out["from_initial"] = out["from_index"] == 0
    out["dx"] = current["x"].astype(float) - previous["x"].astype(float)
    out["dy"] = current["y"].astype(float) - previous["y"].astype(float)
    out["displacement_px"] = np.hypot(out["dx"], out["dy"])
    return out.reset_index(drop=True)


def displacement_summary(displacements: pd.DataFrame) -> pd.DataFrame:
    """Overall displacement distribution statistics."""
    return pd.DataFrame([describe_values(displacements["displacement_px"])])


def trial_displacement_summary(
    trials: pd.DataFrame, displacements: pd.DataFrame
) -> pd.DataFrame:
    """One row per trial; trials with no pair get zero pairs and NaN statistics."""
    values = displacements["displacement_px"].astype(float)
    grouped = values.groupby(displacements["trial_id"])
    out = trials[["trial_id", "participant", "image_id", "split"]].copy()
    ids = out["trial_id"]
    out["n_pairs"] = ids.map(grouped.size()).fillna(0).astype(int)
    out["mean_displacement_px"] = ids.map(grouped.mean()).astype(float)
    out["median_displacement_px"] = ids.map(grouped.median()).astype(float)
    out["total_path_px"] = ids.map(grouped.sum(min_count=1)).astype(float)
    return out


def participant_displacement_summary(displacements: pd.DataFrame) -> pd.DataFrame:
    """Pooled displacement statistics per participant."""
    return displacements.groupby("participant").agg(
        n_pairs=("displacement_px", "count"),
        mean_displacement_px=("displacement_px", "mean"),
        median_displacement_px=("displacement_px", "median"),
        sd_displacement_px=("displacement_px", "std"),
    ).reset_index()
