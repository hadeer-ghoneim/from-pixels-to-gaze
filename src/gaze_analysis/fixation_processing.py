"""Convert COCO-FreeView records into trial- and fixation-level tables.

No observation is dropped: invalid values become NaN and are flagged.
T is kept in its original, unverified units.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

IMAGE_WIDTH = 1680
IMAGE_HEIGHT = 1050

TRIAL_COLUMNS = [
    "trial_id", "participant", "image_id", "split", "condition",
    "n_x", "n_y", "n_t", "declared_length", "arrays_consistent",
]
FIXATION_COLUMNS = [
    "trial_id", "participant", "image_id", "split", "condition",
    "fix_index", "is_initial", "x", "y", "t", "in_bounds",
]
REQUIRED_KEYS = ("name", "subject", "split", "X", "Y", "T")


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Read the raw fixation JSON (read-only)."""
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError("Fixation JSON must contain a list of records.")
    return records


def _to_float_array(values: Any, key: str, trial_id: int) -> np.ndarray:
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError(f"Record {trial_id}: '{key}' must be an array.")
    out = np.full(len(values), np.nan)
    for i, value in enumerate(values):
        try:
            out[i] = float(value)
        except (TypeError, ValueError):
            pass  # kept as NaN, the observation is preserved
    return out


def _pad(values: np.ndarray, size: int) -> np.ndarray:
    out = np.full(size, np.nan)
    out[: values.size] = values
    return out


def records_to_dataframes(
    records: Iterable[Mapping[str, Any]],
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (trials, fixations). `fix_index` is 0-based and preserves order."""
    trial_rows: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []

    for trial_id, record in enumerate(records):
        missing = [key for key in REQUIRED_KEYS if key not in record]
        if missing:
            raise ValueError(f"Record {trial_id} is missing keys: {missing}")

        x = _to_float_array(record["X"], "X", trial_id)
        y = _to_float_array(record["Y"], "Y", trial_id)
        t = _to_float_array(record["T"], "T", trial_id)
        length = record.get("length")
        meta = {
            "trial_id": trial_id,
            "participant": record["subject"],
            "image_id": record["name"],
            "split": record["split"],
            "condition": record.get("condition"),
        }
        consistent = x.size == y.size == t.size and (length is None or length == x.size)
        trial_rows.append({
            **meta, "n_x": x.size, "n_y": y.size, "n_t": t.size,
            "declared_length": length, "arrays_consistent": consistent,
        })

        n = max(x.size, y.size, t.size)
        if n == 0:
            continue
        xs, ys = _pad(x, n), _pad(y, n)
        frames.append(pd.DataFrame({
            **{key: [value] * n for key, value in meta.items()},
            "fix_index": np.arange(n),
            "is_initial": np.arange(n) == 0,
            "x": xs,
            "y": ys,
            "t": _pad(t, n),
            "in_bounds": (xs >= 0) & (xs <= width) & (ys >= 0) & (ys <= height),
        }))

    trials = pd.DataFrame(trial_rows, columns=TRIAL_COLUMNS)
    fixations = (
        pd.concat(frames, ignore_index=True) if frames
        else pd.DataFrame(columns=FIXATION_COLUMNS)
    )
    return recompute_trial_statistics(trials, fixations), fixations


def recompute_trial_statistics(
    trials: pd.DataFrame, fixations: pd.DataFrame
) -> pd.DataFrame:
    """Attach counts and T statistics computed from `fixations`; keeps all trials."""
    out = trials.copy()
    grouped = fixations.groupby("trial_id")
    ids = out["trial_id"]
    out["n_fixations"] = ids.map(grouped.size()).fillna(0).astype(int)
    n_invalid = (~fixations["in_bounds"].astype(bool)).groupby(fixations["trial_id"]).sum()
    out["n_invalid_coords"] = ids.map(n_invalid).fillna(0).astype(int)
    t = fixations["t"].astype(float).groupby(fixations["trial_id"])
    out["t_sum"] = ids.map(t.sum(min_count=1)).astype(float)
    out["t_mean"] = ids.map(t.mean()).astype(float)
    out["t_median"] = ids.map(t.median()).astype(float)
    return out


def filter_initial(fixations: pd.DataFrame, include_initial: bool) -> pd.DataFrame:
    """Copy of the fixations, optionally without the initial one. Indices unchanged."""
    if include_initial:
        return fixations.copy()
    return fixations.loc[~fixations["is_initial"].astype(bool)].copy()


def validate_sequences(trials: pd.DataFrame, fixations: pd.DataFrame) -> pd.DataFrame:
    """One-row report of sequence and array consistency."""
    keys = fixations.groupby("trial_id")["fix_index"]
    ordered = all(np.array_equal(v.to_numpy(), np.arange(len(v))) for _, v in keys)
    return pd.DataFrame([{
        "n_trials": len(trials),
        "n_fixations": len(fixations),
        "n_inconsistent_trials": int((~trials["arrays_consistent"].astype(bool)).sum()),
        "n_empty_trials": int((trials["n_fixations"] == 0).sum()),
        "n_invalid_coords": int((~fixations["in_bounds"].astype(bool)).sum()),
        "n_nonfinite_t": int((~np.isfinite(fixations["t"].astype(float))).sum()),
        "n_negative_t": int((fixations["t"].astype(float) < 0).sum()),
        "n_duplicate_participant_image": int(
            trials.duplicated(["participant", "image_id"]).sum()
        ),
        "order_preserved": ordered,
    }])


def describe_values(values: Any) -> dict[str, float]:
    """Descriptive statistics over finite values, with the missing count."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    stats: dict[str, float] = {"n": finite.size, "n_missing": arr.size - finite.size}
    names = ("mean", "sd", "min", "q25", "median", "q75", "max")
    if finite.size == 0:
        return {**stats, **dict.fromkeys(names, np.nan)}
    q25, median, q75 = np.percentile(finite, [25, 50, 75])
    sd = finite.std(ddof=1) if finite.size > 1 else np.nan
    return {
        **stats, "mean": finite.mean(), "sd": sd, "min": finite.min(),
        "q25": q25, "median": median, "q75": q75, "max": finite.max(),
    }
