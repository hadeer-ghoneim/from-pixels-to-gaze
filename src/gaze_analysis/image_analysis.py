"""Image-level aggregation across participants and variance components.

Input is a trial-level table (one row per participant-image observation), for
example `<subset>__trial_metrics` from the gaze pipeline. Missing
participant-image observations are absent rows and stay missing: they are never
counted as zero, and NaN metric values are dropped from a given metric and
reported (`n_observed`).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def image_summary(
    trial_table: pd.DataFrame, metrics: Sequence[str],
    image_col: str = "image_id", participant_col: str = "participant",
) -> pd.DataFrame:
    """Per-image aggregates across the participants who observed the image.

    For every metric: observed count, mean, sd (ddof=1), median, min, max. The
    table also has n_participants (observations in the table for that image) and
    n_missing_participants (participants in the whole table without one).
    """
    n_total = trial_table[participant_col].nunique()
    grouped = trial_table.groupby(image_col)
    out = pd.DataFrame({
        "n_participants": grouped[participant_col].nunique(),
    })
    out["n_missing_participants"] = n_total - out["n_participants"]
    for metric in metrics:
        g = grouped[metric]
        out[f"{metric}_n_observed"] = g.count()
        out[f"{metric}_mean"] = g.mean()
        out[f"{metric}_sd"] = g.std()
        out[f"{metric}_median"] = g.median()
        out[f"{metric}_min"] = g.min()
        out[f"{metric}_max"] = g.max()
    return out.reset_index()


def _codes(values: pd.Series) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(values, sort=True)
    return codes, len(uniques)


def variance_components(
    trial_table: pd.DataFrame, metric: str,
    image_col: str = "image_id", participant_col: str = "participant",
    max_iter: int = 200, tol: float = 1e-10,
) -> pd.DataFrame:
    """Between-image, between-participant and residual variance of one metric.

    Additive model y = mu + image_i + participant_j + residual, fitted by
    alternating means on the observed cells (missing cells are skipped, not
    filled). Variance components use the expected-mean-squares approximation for
    a nearly balanced design (about n observations per image and m per
    participant, taken as the average), with negative estimates clipped to 0:
        residual = SS_res / df_res,
        image = (MS_image - residual) / n_per_image,
        participant = (MS_participant - residual) / n_per_participant.
    The residual contains the image-by-participant interaction and noise (there
    is one observation per cell). This is descriptive; no inference is attached.
    """
    data = trial_table[[image_col, participant_col, metric]].dropna(subset=[metric])
    n_dropped = len(trial_table) - len(data)
    y = data[metric].to_numpy(dtype=float)
    img, n_img = _codes(data[image_col])
    par, n_par = _codes(data[participant_col])
    n = y.size
    columns = ["metric", "component", "variance", "share", "df", "n_observations", "n_dropped_nan"]
    if n_img < 2 or n_par < 2 or n <= n_img + n_par:
        return pd.DataFrame([{"metric": metric, "component": c, "variance": np.nan, "share": np.nan,
                              "df": np.nan, "n_observations": n, "n_dropped_nan": n_dropped}
                             for c in ("image", "participant", "residual")], columns=columns)

    mu = y.mean()
    a, b = np.zeros(n_img), np.zeros(n_par)
    count_i, count_p = np.bincount(img, minlength=n_img), np.bincount(par, minlength=n_par)
    for _ in range(max_iter):
        a_new = np.bincount(img, weights=y - mu - b[par], minlength=n_img) / count_i
        b_new = np.bincount(par, weights=y - mu - a_new[img], minlength=n_par) / count_p
        change = max(np.abs(a_new - a).max(), np.abs(b_new - b).max())
        a, b = a_new, b_new
        if change < tol:
            break
    fitted = mu + a[img] + b[par]
    ss_res = float(((y - fitted) ** 2).sum())
    ss_img = float((a[img] ** 2).sum())
    ss_par = float((b[par] ** 2).sum())
    df_res = n - n_img - n_par + 1
    res_var = ss_res / df_res
    var_img = max((ss_img / (n_img - 1) - res_var) / (n / n_img), 0.0)
    var_par = max((ss_par / (n_par - 1) - res_var) / (n / n_par), 0.0)
    total = var_img + var_par + res_var
    rows = [("image", var_img, n_img - 1), ("participant", var_par, n_par - 1),
            ("residual", res_var, df_res)]
    return pd.DataFrame([{
        "metric": metric, "component": name, "variance": var,
        "share": var / total if total > 0 else np.nan, "df": df,
        "n_observations": n, "n_dropped_nan": n_dropped,
    } for name, var, df in rows], columns=columns)


def variance_components_table(
    trial_table: pd.DataFrame, metrics: Sequence[str], **kwargs: str
) -> pd.DataFrame:
    """`variance_components` stacked for several metrics."""
    return pd.concat([variance_components(trial_table, m, **kwargs) for m in metrics],
                     ignore_index=True)


def image_participant_matrix(
    trial_table: pd.DataFrame, metric: str,
    image_col: str = "image_id", participant_col: str = "participant",
) -> pd.DataFrame:
    """Images x participants matrix of a metric; unobserved cells are NaN."""
    return trial_table.pivot(index=image_col, columns=participant_col, values=metric)
