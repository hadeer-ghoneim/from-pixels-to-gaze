"""Exploratory spatial revisit analysis related to, but not proving, IOR.

Only fixation order and x/y coordinates are used. No timestamps, durations,
visual-angle conversions, or causal IOR claims are made.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def revisit_events(fixations: pd.DataFrame, *, radius_px: float = 50.0,
                   min_intervening_fixations: int = 1,
                   max_intervening_fixations: int = 5) -> pd.DataFrame:
    if radius_px <= 0 or min_intervening_fixations < 1 or max_intervening_fixations < min_intervening_fixations:
        raise ValueError("Invalid spatial radius or intervening-fixation range")
    required = {"trial_id", "participant", "image_id", "fix_index", "x", "y"}
    missing = required - set(fixations.columns)
    if missing:
        raise ValueError(f"fixations missing columns: {sorted(missing)}")
    rows: list[dict] = []
    for trial_id, group in fixations.sort_values(["trial_id", "fix_index"]).groupby("trial_id", sort=False):
        g = group.reset_index(drop=True)
        indices = g["fix_index"].to_numpy(dtype=int)
        coords = g[["x", "y"]].to_numpy(dtype=float)
        for j in range(len(g)):
            current = g.iloc[j]
            for i in range(j - max_intervening_fixations - 1, j - min_intervening_fixations):
                if i < 0 or indices[j] - indices[i] - 1 not in range(min_intervening_fixations, max_intervening_fixations + 1):
                    continue
                if not (np.isfinite(coords[i]).all() and np.isfinite(coords[j]).all()):
                    continue
                distance = float(np.linalg.norm(coords[j] - coords[i]))
                if distance <= radius_px:
                    rows.append({"trial_id": trial_id, "participant": current.participant,
                                 "image_id": current.image_id, "returned_from_index": int(indices[i]),
                                 "returned_to_index": int(indices[j]),
                                 "intervening_fixations": int(indices[j] - indices[i] - 1),
                                 "return_distance_px": distance})
    return pd.DataFrame(rows, columns=["trial_id", "participant", "image_id", "returned_from_index",
                                      "returned_to_index", "intervening_fixations", "return_distance_px"])


def revisit_summary(events: pd.DataFrame, trials: pd.DataFrame, *,
                    min_intervening_fixations: int = 1) -> pd.DataFrame:
    """Descriptive trial-level revisit counts/rates; not a test of IOR mechanism.

    `min_intervening_fixations` must match the value used for `revisit_events`: a return
    can only occur at position j >= min_intervening_fixations + 1, so a trial with n
    fixations has max(n - (min_intervening_fixations + 1), 0) eligible positions.
    """
    if min_intervening_fixations < 1:
        raise ValueError("min_intervening_fixations must be >= 1")
    base = trials[["trial_id", "participant", "image_id", "split", "n_fixations"]].copy()
    if events.empty:
        base["n_revisits"] = 0
    else:
        counts = events.groupby("trial_id")["returned_to_index"].nunique()
        base["n_revisits"] = base["trial_id"].map(counts).fillna(0).astype(int)
    eligible = (base["n_fixations"] - (min_intervening_fixations + 1)).clip(lower=0)
    base["eligible_return_positions"] = eligible
    base["revisit_rate"] = np.divide(base["n_revisits"], eligible,
                                     out=np.full(len(base), np.nan, dtype=float), where=eligible.to_numpy() > 0)
    return base
