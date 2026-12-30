"""Fixation-versus-eccentricity-matched-control sampling utilities.

This module samples paired spatial controls and extracts image features. It does
not fit a classifier or learn feature weights from human gaze labels.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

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




