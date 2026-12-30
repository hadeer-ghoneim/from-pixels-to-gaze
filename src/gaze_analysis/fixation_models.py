"""Fixation-versus-eccentricity-matched-control sampling and grouped models.

The sampling unit is a fixation plus same-image controls at approximately the
same eccentricity. Model evaluation holds out complete images. Participant-image
clusters receive equal total fitting weight to reduce domination by dense trials.
"""
from __future__ import annotations

import json
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.image_features.feature_maps import FeatureStore

SPATIAL_FEATURES = ("x_norm", "y_norm", "center_dist_norm")


def build_fixation_control_samples(
    fixations: pd.DataFrame,
    store: FeatureStore,
    image_width: int,
    image_height: int,
    feature_map_names: Sequence[str],
    *,
    controls_per_fixation: int = 1,
    eccentricity_tolerance_px: float = 5.0,
    min_control_distance_px: float = 0.0,
    max_attempts_per_control: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """Sample same-image controls near each fixation's center eccentricity.

    Controls are sampled on an annulus around the image center, within the
    specified radial tolerance. No object annotations or object-level features
    are used. Feature maps are sampled in full-resolution image coordinates.
    """
    if controls_per_fixation < 1 or eccentricity_tolerance_px < 0 or min_control_distance_px < 0:
        raise ValueError("Invalid control sampling parameters")
    if image_width <= 0 or image_height <= 0 or max_attempts_per_control < 1:
        raise ValueError("Invalid image dimensions or attempt count")
    required = {"trial_id", "participant", "image_id", "fix_index", "x", "y"}
    missing = required - set(fixations.columns)
    if missing:
        raise ValueError(f"fixations missing columns: {sorted(missing)}")
    if not feature_map_names:
        raise ValueError("At least one image feature map must be selected")

    rng = np.random.default_rng(seed)
    cx, cy = image_width / 2.0, image_height / 2.0
    max_radius = float(np.hypot(cx, cy))
    cache: dict[str, dict] = {}
    rows: list[dict] = []

    def features(image_id: str, x: float, y: float) -> dict[str, float]:
        if image_id not in cache:
            maps = store.load_maps(image_id)
            absent = [name for name in feature_map_names if name not in maps]
            if absent:
                raise KeyError(f"Image {image_id} lacks feature maps: {absent}")
            cache[image_id] = maps
        values = {}
        for name in feature_map_names:
            sampled = np.asarray(cache[image_id][name].sample(x, y)).reshape(-1)
            if sampled.size != 1:
                raise ValueError(f"Feature map {name!r} is multi-channel; select a scalar map")
            values[name] = float(sampled[0])
        return values

    for row_no, fix in enumerate(fixations.itertuples(index=False)):
        x, y = float(fix.x), float(fix.y)
        if not np.isfinite([x, y]).all() or not (0 <= x <= image_width and 0 <= y <= image_height):
            continue
        image_id = str(fix.image_id)
        radius = float(np.hypot(x - cx, y - cy))
        common = {
            "trial_id": fix.trial_id, "participant": fix.participant,
            "image_id": image_id, "source_fix_index": int(fix.fix_index),
            "source_row": row_no,
        }
        rows.append({
            **common, "label": 1, "x": x, "y": y,
            "x_norm": x / image_width, "y_norm": y / image_height,
            "center_dist_norm": radius / max_radius,
            **features(image_id, x, y),
        })
        accepted = 0
        for _ in range(controls_per_fixation):
            for _attempt in range(max_attempts_per_control):
                angle = rng.uniform(0.0, 2.0 * np.pi)
                candidate_radius = np.clip(
                    radius + rng.uniform(-eccentricity_tolerance_px, eccentricity_tolerance_px),
                    0.0, max_radius,
                )
                xx = cx + candidate_radius * np.cos(angle)
                yy = cy + candidate_radius * np.sin(angle)
                if not (0 <= xx <= image_width and 0 <= yy <= image_height):
                    continue
                if np.hypot(xx - x, yy - y) < min_control_distance_px:
                    continue
                rows.append({
                    **common, "label": 0, "x": xx, "y": yy,
                    "x_norm": xx / image_width, "y_norm": yy / image_height,
                    "center_dist_norm": np.hypot(xx - cx, yy - cy) / max_radius,
                    **features(image_id, xx, yy),
                })
                accepted += 1
                break
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["label"] = out["label"].astype(int)
    return out




def _cluster_weights(frame: pd.DataFrame) -> np.ndarray:
    cluster_n = frame.groupby(["participant", "image_id"], dropna=False)["label"].transform("size")
    participant_images = frame.groupby("participant", dropna=False)["image_id"].transform("nunique")
    weights = 1.0 / cluster_n.to_numpy(dtype=float) / participant_images.to_numpy(dtype=float)
    return weights * (len(weights) / weights.sum())


def grouped_model_comparison(
    samples: pd.DataFrame,
    image_feature_columns: Sequence[str],
    *,
    n_splits: int = 5,
    random_state: int = 0,
    C: float = 1.0,
    max_iter: int = 2000,
    n_bootstrap: int = 500,
    spatial_feature_columns: Sequence[str] = SPATIAL_FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare spatial, image-feature and combined logistic models.

    GroupKFold holds out entire images. AUC and balanced accuracy are computed
    from out-of-fold predictions. Confidence intervals use image-cluster
    bootstrap resampling; they are descriptive and depend on the held-out set.
    """
    image_feature_columns = tuple(image_feature_columns)
    spatial_feature_columns = tuple(spatial_feature_columns)
    if not spatial_feature_columns:
        raise ValueError("spatial_feature_columns cannot be empty")
    required = {"label", "image_id", "participant", *spatial_feature_columns, *image_feature_columns}
    missing = required - set(samples.columns)
    if missing:
        raise ValueError(f"samples missing model columns: {sorted(missing)}")
    n_input = len(samples)
    data = samples.dropna(subset=list(required)).copy().reset_index(drop=True)
    n_dropped_missing = n_input - len(data)
    if data["label"].nunique() != 2:
        raise ValueError("Both fixation (1) and control (0) labels are required")
    n_images = data["image_id"].nunique()
    if n_images < 2:
        raise ValueError("Grouped evaluation requires at least two distinct images")
    n_splits = min(int(n_splits), int(n_images))
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    feature_sets = {
        "spatial_baseline": list(spatial_feature_columns),
        "image_features": list(image_feature_columns),
        "combined": list(spatial_feature_columns) + list(image_feature_columns),
    }
    if not feature_sets["image_features"]:
        raise ValueError("image_feature_columns cannot be empty")
    groups = data["image_id"].astype(str).to_numpy()
    y = data["label"].to_numpy(dtype=int)
    splitter = GroupKFold(n_splits=n_splits)
    predictions = {name: np.full(len(data), np.nan) for name in feature_sets}
    fold_rows = []
    for fold, (train, test) in enumerate(splitter.split(data, y, groups), start=1):
        train_frame = data.iloc[train]
        test_frame = data.iloc[test]
        if np.unique(y[test]).size < 2:
            continue
        weights = _cluster_weights(train_frame)
        for name, columns in feature_sets.items():
            model = Pipeline([
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)),
            ])
            model.fit(train_frame[columns], y[train], model__sample_weight=weights)
            probability = model.predict_proba(test_frame[columns])[:, 1]
            predictions[name][test] = probability
            fold_rows.append({
                "model": name, "fold": fold,
                "n_train_images": train_frame["image_id"].nunique(),
                "n_test_images": test_frame["image_id"].nunique(),
                "train_image_ids": json.dumps(sorted(train_frame["image_id"].astype(str).unique().tolist())),
                "test_image_ids": json.dumps(sorted(test_frame["image_id"].astype(str).unique().tolist())),
                "roc_auc": roc_auc_score(y[test], probability),
                "balanced_accuracy": balanced_accuracy_score(y[test], probability >= 0.5),
            })

    folds = pd.DataFrame(fold_rows)
    rng = np.random.default_rng(random_state)
    image_ids = np.unique(groups)
    summary_rows = []
    for name, pred in predictions.items():
        valid = np.isfinite(pred)
        auc = roc_auc_score(y[valid], pred[valid]) if valid.any() and np.unique(y[valid]).size == 2 else np.nan
        bacc = balanced_accuracy_score(y[valid], pred[valid] >= 0.5) if valid.any() else np.nan
        boot = []
        for _ in range(max(0, n_bootstrap)):
            sampled_images = rng.choice(image_ids, size=len(image_ids), replace=True)
            indices = np.concatenate([np.flatnonzero((groups == image) & valid) for image in sampled_images])
            if indices.size and np.unique(y[indices]).size == 2:
                boot.append(roc_auc_score(y[indices], pred[indices]))
        summary_rows.append({
            "model": name, "n_oof_samples": int(valid.sum()),
            "n_dropped_missing": int(n_dropped_missing),
            "n_without_oof_prediction": int(len(data) - valid.sum()),
            "n_images": int(np.unique(groups[valid]).size),
            "roc_auc_oof": float(auc), "balanced_accuracy_oof": float(bacc),
            "roc_auc_ci_low": float(np.quantile(boot, 0.025)) if boot else np.nan,
            "roc_auc_ci_high": float(np.quantile(boot, 0.975)) if boot else np.nan,
            "n_bootstrap_valid": len(boot),
        })
    return pd.DataFrame(summary_rows), folds
