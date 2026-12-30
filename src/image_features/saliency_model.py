"""Cross-family saliency-map construction and image-grouped evaluation.

This is a computational feature model, not a biological V1 simulation. Global FFT
statistics are retained in Part 3 but excluded from spatial saliency maps.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .family_integration import FamilyMapResult, build_family_map
from .feature_maps import FeatureMap, FeatureStore

SPATIAL_FAMILIES = (
    "luminance", "local_contrast", "gabor", "gradients", "color",
    "center_surround", "orientation_contrast", "local_fft",
)


@dataclass(frozen=True)
class EvaluationConfig:
    target_stride: int = 16
    density_sigma_cells: float = 1.5
    negatives_per_positive: int = 5
    max_positive_cells_per_image: int = 500
    n_splits: int = 5
    random_seed: int = 42
    logistic_c: float = 1.0
    bootstrap_samples: int = 1000


def build_family_maps(
    store: FeatureStore, image_name: str, *, target_stride: int = 16,
    families: Sequence[str] = SPATIAL_FAMILIES,
) -> dict[str, FamilyMapResult]:
    """Create all available requested family maps for one image."""
    raw = store.load_maps(image_name)
    results = {}
    for family in families:
        try:
            results[family] = build_family_map(family, raw, target_stride=target_stride)
        except KeyError:
            # An older extraction may not contain a recently added family.
            continue
    if not results:
        raise FileNotFoundError(f"No usable spatial feature families for {image_name}")
    return results


def _stack_family_maps(family_maps: Mapping[str, FamilyMapResult]) -> tuple[list[str], np.ndarray, FeatureMap]:
    names = list(family_maps)
    first = family_maps[names[0]].primary
    for name in names:
        fmap = family_maps[name].primary
        if fmap.data.shape != first.data.shape or fmap.stride != first.stride:
            raise ValueError("Family maps must share a common grid before integration")
    stack = np.stack([family_maps[n].primary.data.astype(np.float32) for n in names])
    return names, stack, first


def build_equal_weight_saliency_map(
    family_maps: Mapping[str, FamilyMapResult], *, output_name: str = "integrated_equal_weight"
) -> FeatureMap:
    """Average normalized family maps; every family receives one vote."""
    _, stack, template = _stack_family_maps(family_maps)
    valid = np.isfinite(stack)
    count = valid.sum(axis=0)
    total = np.where(valid, stack, 0.0).sum(axis=0)
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    return FeatureMap(output_name, mean, template.image_width, template.image_height, template.stride)


def save_saliency_maps(
    output_dir: str | Path, image_name: str,
    family_maps: Mapping[str, FamilyMapResult], integrated: FeatureMap,
) -> Path:
    """Save family maps, integrated map and provenance without modifying source maps."""
    root = Path(output_dir) / Path(image_name).stem
    root.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "integrated_equal_weight": integrated.data.astype(np.float32),
        "image_width": np.asarray(integrated.image_width),
        "image_height": np.asarray(integrated.image_height),
        "stride": np.asarray(integrated.stride),
    }
    metadata = {"image_name": image_name, "integration": "equal-weight mean of normalized family maps", "families": {}}
    for name, result in family_maps.items():
        payload[f"family__{name}"] = result.primary.data.astype(np.float32)
        metadata["families"][name] = result.metadata
        for component, fmap in result.components.items():
            payload[f"component__{name}__{component}"] = fmap.data.astype(np.float32)
    np.savez_compressed(root / "saliency_maps.npz", **payload)
    # Lightweight preview images accompany the full-resolution numeric arrays.
    import matplotlib.pyplot as plt
    for key, values in payload.items():
        if key == "integrated_equal_weight" or key.startswith("family__"):
            arr = np.asarray(values, dtype=np.float32)
            if arr.ndim == 2:
                finite = np.isfinite(arr)
                preview = np.zeros_like(arr)
                if finite.any():
                    lo, hi = np.nanpercentile(arr, [1, 99])
                    if hi > lo:
                        preview[finite] = np.clip((arr[finite] - lo) / (hi - lo), 0, 1)
                plt.imsave(root / f"{key}.png", preview, cmap="magma", vmin=0, vmax=1)
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return root


def group_fixations_by_image(fixations: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Group fixation rows once so repeated per-image lookups avoid full-table scans."""
    return {
        str(image_id): group
        for image_id, group in fixations.groupby(fixations["image_id"].astype(str), sort=False)
    }


def _rows_for_image(fixations, image_id: str) -> pd.DataFrame:
    """Support both pre-grouped fixation tables and the original DataFrame API."""
    if isinstance(fixations, Mapping):
        rows = fixations.get(str(image_id))
        if rows is None:
            return pd.DataFrame({"x": np.array([], dtype=float), "y": np.array([], dtype=float)})
        return rows
    return fixations.loc[fixations.image_id.astype(str) == str(image_id)]


def _fixation_density(fixations, image_id: str, template: FeatureMap,
                      sigma: float) -> np.ndarray:
    rows = _rows_for_image(fixations, image_id)
    rows = rows[np.isfinite(rows.x) & np.isfinite(rows.y)]
    rows = rows[(rows.x >= 0) & (rows.x <= template.image_width) &
                (rows.y >= 0) & (rows.y <= template.image_height)]
    density = np.zeros(template.data.shape, dtype=np.float32)
    if rows.empty:
        return density
    # Place fixations on the same block-cell grid as the feature maps.
    ix = np.clip((rows.x.to_numpy() // template.stride).astype(int), 0, density.shape[1]-1)
    iy = np.clip((rows.y.to_numpy() // template.stride).astype(int), 0, density.shape[0]-1)
    np.add.at(density, (iy, ix), 1.0)
    if sigma > 0:
        density = gaussian_filter(density, sigma=sigma, mode="constant")
    total = density.sum()
    return density / total if total > 0 else density


def _metrics(prediction: np.ndarray, density: np.ndarray, positive_cells: np.ndarray) -> dict[str, float]:
    p = np.asarray(prediction, dtype=float).ravel()
    d = np.asarray(density, dtype=float).ravel()
    valid = np.isfinite(p)
    p, d = p[valid], d[valid]
    if p.size == 0 or not np.any(d > 0):
        return {"nss": np.nan, "auc": np.nan, "cc": np.nan, "information_gain": np.nan}
    sd = p.std()
    z = (p - p.mean()) / sd if sd > 0 else np.zeros_like(p)
    # NSS is mean standardized saliency sampled at fixation-occupied cells.
    pos = positive_cells.ravel()[valid]
    nss = float(z[pos].mean()) if pos.any() else np.nan
    labels = pos.astype(int)
    auc = float(roc_auc_score(labels, p)) if labels.min() != labels.max() else np.nan
    cc = float(np.corrcoef(p, d)[0, 1]) if p.std() > 0 and d.std() > 0 else np.nan
    # Information gain against a uniform spatial baseline, in bits/fixation.
    prob = np.maximum(p, 0)
    prob = prob / prob.sum() if prob.sum() else np.full_like(prob, 1 / len(prob))
    uniform = 1 / len(prob)
    ig = float(np.sum(d * np.log2(np.maximum(prob, 1e-12) / uniform)))
    return {"nss": nss, "auc": auc, "cc": cc, "information_gain": ig}


def _design_for_image(family_maps: Mapping[str, FamilyMapResult], include_families: Sequence[str],
                      include_spatial: bool) -> tuple[np.ndarray, list[str], FeatureMap]:
    selected = [n for n in include_families if n in family_maps]
    template = next(iter(family_maps.values())).primary
    if selected:
        names, stack, template = _stack_family_maps({n: family_maps[n] for n in selected})
        # Each family is already normalized and has one column in the model.
        features = stack.reshape(len(names), -1).T
        columns = list(names)
    else:
        features = np.empty((template.data.size, 0), dtype=np.float32)
        columns = []
    if include_spatial:
        rows, cols = np.indices(template.data.shape)
        x = (cols * template.stride + template.stride / 2) / template.image_width
        y = (rows * template.stride + template.stride / 2) / template.image_height
        cx, cy = template.image_width / 2, template.image_height / 2
        radius = np.hypot(x * template.image_width - cx, y * template.image_height - cy)
        radius /= np.hypot(cx, cy)
        features = np.column_stack([features, x.ravel(), y.ravel(), radius.ravel()])
        columns += ["x_norm", "y_norm", "center_dist_norm"]
    return features, columns, template


def _sample_training_pixels(
    image_id: str, family_maps: Mapping[str, FamilyMapResult], fixations: pd.DataFrame,
    families: Sequence[str], config: EvaluationConfig, rng: np.random.Generator,
    include_spatial: bool,
) -> tuple[np.ndarray, np.ndarray]:
    x, _, template = _design_for_image(family_maps, families, include_spatial)
    density = _fixation_density(fixations, image_id, template, 0)
    positive = np.flatnonzero(density.ravel() > 0)
    if positive.size == 0:
        return np.empty((0, x.shape[1])), np.empty(0, dtype=int)
    if positive.size > config.max_positive_cells_per_image:
        positive = rng.choice(positive, config.max_positive_cells_per_image, replace=False)
    candidates = np.setdiff1d(np.arange(x.shape[0]), positive, assume_unique=False)
    n_neg = min(candidates.size, max(1, positive.size * config.negatives_per_positive))
    negative = rng.choice(candidates, n_neg, replace=False)
    indices = np.concatenate([positive, negative])
    labels = np.concatenate([np.ones(positive.size, dtype=int), np.zeros(negative.size, dtype=int)])
    finite = np.isfinite(x[indices]).all(axis=1)
    return x[indices][finite], labels[finite]


def evaluate_grouped_models(
    store: FeatureStore, fixations: pd.DataFrame, image_names: Sequence[str], *,
    config: EvaluationConfig = EvaluationConfig(), families: Sequence[str] = SPATIAL_FAMILIES,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Image-grouped CV for spatial baseline, each family, equal map, and learned models.

    Weights are fitted only on training images in each fold. All reported scores are
    per-image; bootstrap/resampling should use images, not individual fixation rows.
    """
    names = list(dict.fromkeys(str(n) for n in image_names))
    if len(names) < 2:
        raise ValueError("At least two distinct images are required")
    # Group once: otherwise every density lookup rescans the entire fixation table.
    fixations = group_fixations_by_image(fixations)
    n_splits = min(config.n_splits, len(names))
    splitter = GroupKFold(n_splits=n_splits)
    rng = np.random.default_rng(config.random_seed)
    cache: dict[str, dict[str, FamilyMapResult]] = {}
    for name in names:
        cache[name] = build_family_maps(store, name, target_stride=config.target_stride, families=families)
    # Use a consistent feature schema across all images in every fold.
    available = [f for f in families if all(f in cache[n] for n in names)]
    if not available:
        raise ValueError("No spatial feature family is available for every evaluation image")
    cache = {name: {family: cache[name][family] for family in available} for name in names}

    records: list[dict] = []
    fold_records: list[dict] = []
    splits = list(splitter.split(np.zeros(len(names)), groups=np.asarray(names)))
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train_names = [names[i] for i in train_idx]
        test_names = [names[i] for i in test_idx]
        model_specs: dict[str, tuple[list[str], bool]] = {"spatial_only": ([], True)}
        for family in available:
            model_specs[f"family_only__{family}"] = ([family], False)
        model_specs["integrated_equal_weight"] = (available, False)
        model_specs["learned_features_only"] = (available, False)
        model_specs["learned_features_plus_spatial"] = (available, True)
        for omitted in available:
            kept = [f for f in available if f != omitted]
            if kept:
                model_specs[f"ablation_without__{omitted}"] = (kept, False)

        fitted: dict[str, object] = {}
        for model_name, (model_families, spatial) in model_specs.items():
            if model_name == "integrated_equal_weight":
                continue
            train_x, train_y = [], []
            for image_id in train_names:
                xx, yy = _sample_training_pixels(image_id, cache[image_id], fixations,
                                                  model_families, config, rng, spatial)
                if len(yy):
                    train_x.append(xx); train_y.append(yy)
            if not train_y:
                continue
            estimator = make_pipeline(StandardScaler(), LogisticRegression(
                C=config.logistic_c, max_iter=1000, class_weight="balanced", random_state=config.random_seed
            ))
            estimator.fit(np.vstack(train_x), np.concatenate(train_y))
            fitted[model_name] = estimator

        for image_id in test_names:
            fmapset = cache[image_id]
            first = next(iter(fmapset.values())).primary
            density = _fixation_density(fixations, image_id, first, config.density_sigma_cells)
            positive = _fixation_density(fixations, image_id, first, 0) > 0
            equal_map = build_equal_weight_saliency_map(fmapset)
            records.append({"fold": fold, "image_id": image_id, "model": "integrated_equal_weight",
                            **_metrics(equal_map.data, density, positive)})
            for model_name, estimator in fitted.items():
                model_families, spatial = model_specs[model_name]
                xx, _, template = _design_for_image(fmapset, model_families, spatial)
                finite = np.isfinite(xx).all(axis=1)
                prediction = np.full(xx.shape[0], np.nan, dtype=float)
                prediction[finite] = estimator.predict_proba(xx[finite])[:, 1]
                prediction = prediction.reshape(template.data.shape)
                records.append({"fold": fold, "image_id": image_id, "model": model_name,
                                **_metrics(prediction, density, positive)})
        fold_records.append({"fold": fold, "n_train_images": len(train_names),
                             "n_test_images": len(test_names),
                             "train_images": train_names, "test_images": test_names})

    scores = pd.DataFrame(records)
    if not scores.empty:
        metric_names = ("nss", "auc", "cc", "information_gain")
        summary_rows = []
        boot_rng = np.random.default_rng(config.random_seed + 1)
        for model_name, group in scores.groupby("model"):
            row = {"model": model_name, "n_images": int(group.image_id.nunique())}
            for metric in metric_names:
                values = group[metric].dropna().to_numpy(dtype=float)
                row[metric] = float(values.mean()) if values.size else np.nan
                row[f"{metric}_sd"] = float(values.std(ddof=1)) if values.size > 1 else np.nan
                if values.size and config.bootstrap_samples > 0:
                    draws = boot_rng.choice(values, size=(config.bootstrap_samples, values.size), replace=True).mean(axis=1)
                    row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = map(
                        float, np.percentile(draws, [2.5, 97.5])
                    )
                else:
                    row[f"{metric}_ci95_low"] = row[f"{metric}_ci95_high"] = np.nan
            summary_rows.append(row)
        summary = pd.DataFrame(summary_rows)
    else:
        summary = pd.DataFrame()
    if output_dir is not None:
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out / "image_level_scores.csv", index=False)
        summary.to_csv(out / "model_summary.csv", index=False)
        pd.DataFrame(fold_records).to_json(out / "cv_folds.json", orient="records", indent=2)
        (out / "evaluation_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return scores, summary
