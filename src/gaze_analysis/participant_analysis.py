"""Participant statistics, variability and missing observations."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def participant_summary(trials: pd.DataFrame, fixations: pd.DataFrame) -> pd.DataFrame:
    """Per-participant trial, fixation and T statistics."""
    out = trials.groupby("participant").agg(
        n_trials=("trial_id", "size"),
        n_images=("image_id", "nunique"),
        n_fixations=("n_fixations", "sum"),
        mean_fixations=("n_fixations", "mean"),
        median_fixations=("n_fixations", "median"),
        sd_fixations=("n_fixations", "std"),
    )
    t = fixations.groupby("participant")["t"]
    out["mean_t"] = t.mean()
    out["median_t"] = t.median()
    return out.reset_index()


def variability_summary(participant_table: pd.DataFrame) -> pd.DataFrame:
    """Between-participant spread of every numeric participant metric."""
    rows = []
    for column in participant_table.columns.drop("participant"):
        values = participant_table[column].astype(float)
        mean, sd = values.mean(), values.std()
        rows.append({
            "metric": column, "mean": mean, "sd": sd,
            "min": values.min(), "max": values.max(),
            "cv": sd / mean if mean != 0 else np.nan,
        })
    return pd.DataFrame(rows)


def image_centered_comparison(
    trial_table: pd.DataFrame, metrics: Sequence[str]
) -> pd.DataFrame:
    """Mean deviation of each participant from the per-image average.

    Comparing within image limits the effect of participants having seen
    slightly different image sets.
    """
    metrics = list(metrics)
    deviations = trial_table[metrics] - trial_table.groupby("image_id")[metrics].transform("mean")
    deviations["participant"] = trial_table["participant"]
    result = deviations.groupby("participant")[metrics].mean()
    return result.add_suffix("_deviation").reset_index()


def missing_observations(trials: pd.DataFrame) -> pd.DataFrame:
    """Participant-image pairs absent from the data (never counted as zeros)."""
    participants = pd.DataFrame(
        {"participant": sorted(trials["participant"].unique(), key=str)}
    )
    images = trials[["image_id", "split"]].drop_duplicates()
    expected = participants.merge(images, how="cross")
    observed = trials[["participant", "image_id"]].drop_duplicates()
    merged = expected.merge(
        observed, on=["participant", "image_id"], how="left", indicator=True
    )
    return merged.loc[
        merged["_merge"] == "left_only", ["participant", "image_id", "split"]
    ].reset_index(drop=True)


def missing_summary(trials: pd.DataFrame) -> pd.DataFrame:
    """Observed and missing image counts per participant."""
    n_images = trials["image_id"].nunique()
    out = trials.groupby("participant")["image_id"].nunique().rename("n_observed")
    out = out.reset_index()
    out["n_expected"] = n_images
    out["n_missing"] = n_images - out["n_observed"]
    return out


def image_coverage(trials: pd.DataFrame) -> pd.DataFrame:
    """How many images have each number of participants."""
    counts = trials.groupby("image_id")["participant"].nunique()
    coverage = counts.value_counts().sort_index()
    return pd.DataFrame(
        {"n_participants": coverage.index, "n_images": coverage.to_numpy()}
    )
