"""Spatial displacement between consecutive fixations, in image pixels only."""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_displacements(fixations: pd.DataFrame) -> pd.DataFrame:
    required = {"trial_id", "participant", "image_id", "split", "fix_index", "x", "y"}
    missing = required - set(fixations.columns)
    if missing:
        raise ValueError(f"fixations missing columns: {sorted(missing)}")
    ordered = fixations.sort_values(["trial_id", "fix_index"])
    previous = ordered.groupby("trial_id")[["x", "y", "fix_index"]].shift()
    valid = (ordered["fix_index"] - previous["fix_index"]) == 1
    current, previous = ordered.loc[valid], previous.loc[valid]
    out = current[["trial_id", "participant", "image_id", "split", "fix_index"]].copy()
    out = out.rename(columns={"fix_index": "to_index"})
    out["from_index"] = previous["fix_index"].astype(int)
    out["dx"] = current["x"].astype(float).to_numpy() - previous["x"].astype(float).to_numpy()
    out["dy"] = current["y"].astype(float).to_numpy() - previous["y"].astype(float).to_numpy()
    out["saccade_amplitude_px"] = np.hypot(out["dx"], out["dy"])
    out["direction_deg"] = np.mod(np.degrees(np.arctan2(out["dy"], out["dx"])), 360.0)
    return out.reset_index(drop=True)


def saccade_summary(displacements: pd.DataFrame) -> pd.DataFrame:
    values = pd.to_numeric(displacements.get("saccade_amplitude_px", pd.Series(dtype=float)), errors="coerce")
    values = values[np.isfinite(values)]
    if not len(values):
        return pd.DataFrame([{"n_saccades": 0, "mean_amplitude_px": np.nan, "median_amplitude_px": np.nan,
                              "sd_amplitude_px": np.nan, "total_path_px": 0.0}])
    return pd.DataFrame([{"n_saccades": int(len(values)), "mean_amplitude_px": float(values.mean()),
                          "median_amplitude_px": float(values.median()), "sd_amplitude_px": float(values.std()),
                          "total_path_px": float(values.sum())}])


def direction_summary(displacements: pd.DataFrame, n_bins: int = 16) -> pd.DataFrame:
    if n_bins < 4:
        raise ValueError("n_bins must be >= 4")
    angles = pd.to_numeric(displacements.get("direction_deg", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
    angles = angles[np.isfinite(angles)]
    counts, edges = np.histogram(angles, bins=np.linspace(0.0, 360.0, n_bins + 1))
    return pd.DataFrame({"angle_start_deg": edges[:-1], "angle_end_deg": edges[1:],
                         "angle_center_deg": (edges[:-1] + edges[1:]) / 2,
                         "n_saccades": counts, "proportion": counts / max(int(counts.sum()), 1)})
