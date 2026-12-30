"""Verified temporal fixation summaries.

No time unit or T semantics are inferred. Callers must explicitly confirm both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_TIME_TO_SECONDS = {"s": 1.0, "ms": 1e-3}


def temporal_window_summary(
    fixations: pd.DataFrame,
    *,
    time_unit: str,
    time_semantics: str,
    verified: bool,
    viewing_period_s: float = 5.0,
    window_s: float = 1.0,
) -> pd.DataFrame:
    """Summarize fixations in time windows after explicit semantic verification.

    `time_semantics='timestamp'`: T is a timestamp/onset; windows count fixation
    onsets relative to the first timestamp. Duration is not estimated.

    `time_semantics='duration'`: T is each fixation's duration; cumulative
    intervals are placed on the viewing timeline and duration is apportioned by
    overlap with each window.
    """
    if not verified:
        raise ValueError("Temporal analysis requires verified T semantics and units")
    if time_unit not in _TIME_TO_SECONDS:
        raise ValueError("time_unit must be 's' or 'ms'")
    if time_semantics not in ("timestamp", "duration"):
        raise ValueError("time_semantics must be 'timestamp' or 'duration'")
    if viewing_period_s <= 0 or window_s <= 0:
        raise ValueError("viewing_period_s and window_s must be positive")
    required = {"trial_id", "participant", "image_id", "fix_index", "t"}
    missing = required - set(fixations.columns)
    if missing:
        raise ValueError(f"fixations missing columns: {sorted(missing)}")

    factor = _TIME_TO_SECONDS[time_unit]
    edges = np.arange(0.0, viewing_period_s, window_s)
    edges = np.r_[edges, viewing_period_s]
    rows: list[dict] = []
    for trial_id, group in fixations.sort_values(["trial_id", "fix_index"]).groupby("trial_id"):
        group = group.copy()
        raw = pd.to_numeric(group["t"], errors="coerce").to_numpy(dtype=float) * factor
        valid = np.isfinite(raw) & (raw >= 0)
        if time_semantics == "timestamp":
            onset = np.full(raw.shape, np.nan)
            if valid.any():
                onset[valid] = raw[valid] - np.min(raw[valid])
            duration = np.full(raw.shape, np.nan)
        else:
            duration = np.where(valid, raw, 0.0)
            onset = np.cumsum(duration) - duration
        meta = group.iloc[0]
        for wi, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            in_window = valid & (onset >= left) & (onset < right)
            if time_semantics == "duration":
                overlap = np.maximum(0.0, np.minimum(onset + duration, right) - np.maximum(onset, left))
                overlap[~valid] = 0.0
                total_duration = float(overlap.sum())
            else:
                total_duration = np.nan
            rows.append({
                "trial_id": trial_id,
                "participant": meta["participant"],
                "image_id": meta["image_id"],
                "window_index": wi,
                "window_start_s": left,
                "window_end_s": right,
                "n_fixation_onsets": int(in_window.sum()),
                "total_fixation_duration_s": total_duration,
                "time_semantics": time_semantics,
                "n_invalid_t": int((~valid).sum()),
            })
    return pd.DataFrame(rows)
