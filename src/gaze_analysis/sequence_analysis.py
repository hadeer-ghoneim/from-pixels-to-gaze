"""Fixation counts, T distributions and order effects.

Functions using `center_dist_norm` expect `add_center_distance` output.
"""
from __future__ import annotations

import pandas as pd

from .fixation_processing import describe_values


def count_distribution(trials: pd.DataFrame) -> pd.DataFrame:
    """Number of trials per fixation count (includes zero-fixation trials)."""
    counts = trials["n_fixations"].value_counts().sort_index()
    return pd.DataFrame({
        "n_fixations": counts.index,
        "n_trials": counts.to_numpy(),
        "proportion": counts.to_numpy() / max(len(trials), 1),
    })


def duration_summary(fixations: pd.DataFrame) -> pd.DataFrame:
    """Statistics of raw T (units unverified)."""
    return pd.DataFrame([describe_values(fixations["t"])])


def order_summary(fixations: pd.DataFrame) -> pd.DataFrame:
    """Statistics by fixation index.

    Later indices include only longer trials, so read them together with n_trials.
    """
    return fixations.groupby("fix_index").agg(
        n_trials=("trial_id", "nunique"),
        mean_x=("x", "mean"),
        mean_y=("y", "mean"),
        sd_x=("x", "std"),
        sd_y=("y", "std"),
        mean_center_dist=("center_dist_norm", "mean"),
        mean_t=("t", "mean"),
        median_t=("t", "median"),
    ).reset_index()


def trial_sequence_summary(
    trials: pd.DataFrame, fixations: pd.DataFrame
) -> pd.DataFrame:
    """One row per trial (all trials kept): start, end and drift from center."""
    ordered = fixations.sort_values(["trial_id", "fix_index"])
    first = ordered.drop_duplicates("trial_id", keep="first").set_index("trial_id")
    last = ordered.drop_duplicates("trial_id", keep="last").set_index("trial_id")
    change = ordered.groupby("trial_id")["center_dist_norm"].diff()

    out = trials[[
        "trial_id", "participant", "image_id", "split", "n_fixations", "t_sum", "t_mean",
    ]].copy()
    ids = out["trial_id"]
    for axis in ("x", "y"):
        out[f"first_{axis}"] = ids.map(first[axis])
        out[f"last_{axis}"] = ids.map(last[axis])
    out["first_center_dist"] = ids.map(first["center_dist_norm"])
    out["last_center_dist"] = ids.map(last["center_dist_norm"])
    out["mean_center_dist"] = ids.map(
        ordered.groupby("trial_id")["center_dist_norm"].mean()
    )
    out["mean_delta_center_dist"] = ids.map(change.groupby(ordered["trial_id"]).mean())
    return out
