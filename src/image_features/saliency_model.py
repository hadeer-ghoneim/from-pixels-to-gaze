"""Cross-family saliency-map construction and image-grouped evaluation.

This is a computational feature model, not a biological V1 simulation. Global FFT
statistics are retained in Part 3 but excluded from spatial saliency maps.

Metric definitions:
- NSS samples standardized saliency at every fixation event, then averages within
  each image. Images, not fixation events, are the resampling unit.
- AUC is cell-based: fixation-occupied grid cells are positives and other valid
  grid cells are negatives. It is not the matched fixation/control AUC in Notebook 6.
- CC and information gain use the per-image fixation density map.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import combinations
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


def _stack_family_maps(
    family_maps: Mapping[str, FamilyMapResult],
) -> tuple[list[str], np.ndarray, FeatureMap]:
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
    metadata = {
        "image_name": image_name,
        "integration": "equal-weight mean of normalized family maps",
        "families": {},
    }
    for name, result in family_maps.items():
        payload[f"family__{name}"] = result.primary.data.astype(np.float32)
        metadata["families"][name] = result.metadata
        for component, fmap in result.components.items():
            payload[f"component__{name}__{component}"] = fmap.data.astype(np.float32)
    np.savez_compressed(root / "saliency_maps.npz", **payload)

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
    (root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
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
            return pd.DataFrame({
                "x": np.array([], dtype=float), "y": np.array([], dtype=float)
            })
        return rows
    return fixations.loc[fixations.image_id.astype(str) == str(image_id)]


def _valid_fixation_rows(fixations, image_id: str, template: FeatureMap) -> pd.DataFrame:
    """Return in-bounds fixation events using the feature-map image coordinates."""
    rows = _rows_for_image(fixations, image_id)
    rows = rows[np.isfinite(rows.x) & np.isfinite(rows.y)]
    return rows[
        (rows.x >= 0) & (rows.x <= template.image_width)
        & (rows.y >= 0) & (rows.y <= template.image_height)
    ]


def _fixation_cell_indices(
    fixations, image_id: str, template: FeatureMap
) -> np.ndarray:
    """Map every fixation event to a flattened feature-map cell index.

    Repeated indices are intentionally retained: multiple fixation events in one
    cell must contribute multiple samples to event-based NSS.
    """
    rows = _valid_fixation_rows(fixations, image_id, template)
    if rows.empty:
        return np.empty(0, dtype=np.int64)
    height, width = template.data.shape
    ix = np.clip(
        (rows.x.to_numpy(dtype=float) // template.stride).astype(int), 0, width - 1
    )
    iy = np.clip(
        (rows.y.to_numpy(dtype=float) // template.stride).astype(int), 0, height - 1
    )
    return (iy * width + ix).astype(np.int64)


def _fixation_density(
    fixations, image_id: str, template: FeatureMap, sigma: float
) -> np.ndarray:
    rows = _valid_fixation_rows(fixations, image_id, template)
    density = np.zeros(template.data.shape, dtype=np.float32)
    if rows.empty:
        return density
    ix = np.clip(
        (rows.x.to_numpy() // template.stride).astype(int), 0, density.shape[1] - 1
    )
    iy = np.clip(
        (rows.y.to_numpy() // template.stride).astype(int), 0, density.shape[0] - 1
    )
    np.add.at(density, (iy, ix), 1.0)
    if sigma > 0:
        density = gaussian_filter(density, sigma=sigma, mode="constant")
    total = density.sum()
    return density / total if total > 0 else density


def _metrics(
    prediction: np.ndarray,
    density: np.ndarray,
    positive_cells: np.ndarray,
    fixation_indices: np.ndarray | None = None,
) -> dict[str, float]:
    """Calculate per-image metrics.

    NSS uses every fixation event when ``fixation_indices`` is provided. The
    optional fallback retains compatibility with older direct callers/tests;
    evaluation always supplies event indices.
    """
    prediction_array = np.asarray(prediction, dtype=float)
    p_all = prediction_array.ravel()
    d_all = np.asarray(density, dtype=float).ravel()
    if p_all.size != d_all.size:
        raise ValueError("Prediction and density maps must have the same number of cells")

    valid = np.isfinite(p_all) & np.isfinite(d_all)
    p, d = p_all[valid], d_all[valid]
    if p.size == 0 or not np.any(d > 0):
        return {
            "nss": np.nan, "auc": np.nan, "cc": np.nan,
            "information_gain": np.nan,
        }

    sd = p.std()
    z = (p - p.mean()) / sd if sd > 0 else np.zeros_like(p)

    # Restore standardized values to the original flattened grid so fixation
    # indices remain aligned even when some prediction cells are non-finite.
    z_full = np.full(p_all.shape, np.nan, dtype=float)
    z_full[valid] = z
    if fixation_indices is None:
        # Backward-compatible fallback; the main evaluation path never uses it.
        event_indices = np.flatnonzero(np.asarray(positive_cells, dtype=bool).ravel())
    else:
        event_indices = np.asarray(fixation_indices, dtype=np.int64).ravel()
    event_indices = event_indices[
        (event_indices >= 0) & (event_indices < z_full.size)
    ]
    event_values = z_full[event_indices]
    event_values = event_values[np.isfinite(event_values)]
    nss = float(event_values.mean()) if event_values.size else np.nan

    pos = np.asarray(positive_cells, dtype=bool).ravel()[valid]
    labels = pos.astype(int)
    auc = (
        float(roc_auc_score(labels, p))
        if labels.size and labels.min() != labels.max()
        else np.nan
    )
    cc = (
        float(np.corrcoef(p, d)[0, 1])
        if p.std() > 0 and d.std() > 0
        else np.nan
    )

    # Information gain against a uniform spatial baseline, in bits/fixation.
    prob = np.maximum(p, 0)
    prob = prob / prob.sum() if prob.sum() else np.full_like(prob, 1 / len(prob))
    uniform = 1 / len(prob)
    ig = float(np.sum(d * np.log2(np.maximum(prob, 1e-12) / uniform)))
    return {"nss": nss, "auc": auc, "cc": cc, "information_gain": ig}


def _design_for_image(
    family_maps: Mapping[str, FamilyMapResult],
    include_families: Sequence[str],
    include_spatial: bool,
) -> tuple[np.ndarray, list[str], FeatureMap]:
    selected = [n for n in include_families if n in family_maps]
    template = next(iter(family_maps.values())).primary
    if selected:
        names, stack, template = _stack_family_maps(
            {n: family_maps[n] for n in selected}
        )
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
        radius = np.hypot(
            x * template.image_width - cx, y * template.image_height - cy
        )
        radius /= np.hypot(cx, cy)
        features = np.column_stack([features, x.ravel(), y.ravel(), radius.ravel()])
        columns += ["x_norm", "y_norm", "center_dist_norm"]
    return features, columns, template


def _sample_training_pixels(
    image_id: str,
    family_maps: Mapping[str, FamilyMapResult],
    fixations: pd.DataFrame,
    families: Sequence[str],
    config: EvaluationConfig,
    rng: np.random.Generator,
    include_spatial: bool,
) -> tuple[np.ndarray, np.ndarray]:
    x, _, template = _design_for_image(family_maps, families, include_spatial)
    density = _fixation_density(fixations, image_id, template, 0)
    positive = np.flatnonzero(density.ravel() > 0)
    if positive.size == 0:
        return np.empty((0, x.shape[1])), np.empty(0, dtype=int)
    if positive.size > config.max_positive_cells_per_image:
        positive = rng.choice(
            positive, config.max_positive_cells_per_image, replace=False
        )
    candidates = np.setdiff1d(
        np.arange(x.shape[0]), positive, assume_unique=False
    )
    n_neg = min(
        candidates.size, max(1, positive.size * config.negatives_per_positive)
    )
    negative = rng.choice(candidates, n_neg, replace=False)
    indices = np.concatenate([positive, negative])
    labels = np.concatenate([
        np.ones(positive.size, dtype=int),
        np.zeros(negative.size, dtype=int),
    ])
    finite = np.isfinite(x[indices]).all(axis=1)
    return x[indices][finite], labels[finite]



def _paired_bootstrap_comparisons(
    scores: pd.DataFrame,
    *,
    baseline_model: str = "spatial_only",
    models: Sequence[str] | None = None,
    metrics: Sequence[str] = ("nss", "auc", "cc", "information_gain"),
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired image bootstrap comparing selected models against one reference."""
    columns = [
        "model", "baseline", "metric", "n_images", "difference",
        "ci95_low", "ci95_high",
    ]

    if scores.empty or baseline_model not in set(scores.model):
        return pd.DataFrame(columns=columns)

    if models is None:
        models = sorted(set(scores.model) - {baseline_model})

    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    reference = (
        scores[scores.model == baseline_model]
        .set_index("image_id")
    )

    for model_name in models:
        if model_name == baseline_model:
            continue

        if model_name not in set(scores.model):
            continue

        model = (
            scores[scores.model == model_name]
            .set_index("image_id")
        )

        common = reference.index.intersection(model.index)

        for metric in metrics:
            if metric not in scores.columns:
                continue

            paired = pd.concat(
                [
                    model.loc[common, metric],
                    reference.loc[common, metric],
                ],
                axis=1,
                keys=["model", "baseline"],
            ).dropna()

            n_images = len(paired)

            if n_images == 0:
                continue

            differences = (
                paired["model"].to_numpy(dtype=float)
                - paired["baseline"].to_numpy(dtype=float)
            )

            observed = float(differences.mean())

            if n_bootstrap > 0:
                sampled = rng.integers(
                    0, n_images,
                    size=(n_bootstrap, n_images),
                )
                draws = differences[sampled].mean(axis=1)
                low, high = np.percentile(draws, [2.5, 97.5])
            else:
                low = high = np.nan

            rows.append({
                "model": model_name,
                "baseline": baseline_model,
                "metric": metric,
                "n_images": n_images,
                "difference": observed,
                "ci95_low": float(low),
                "ci95_high": float(high),
            })

    return pd.DataFrame(rows, columns=columns)


def evaluate_grouped_models(
    store: FeatureStore,
    fixations: pd.DataFrame,
    image_names: Sequence[str],
    *,
    config: EvaluationConfig = EvaluationConfig(),
    families: Sequence[str] = SPATIAL_FAMILIES,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Image-grouped CV for spatial baseline, each family, equal map, and learned models.

    Model weights are fitted using training images only. Metrics are calculated per
    test image; bootstrap resampling uses paired image-level scores, never fixation
    events as independent resampling units.
    """
    names = list(dict.fromkeys(str(n) for n in image_names))
    if len(names) < 2:
        raise ValueError("At least two distinct images are required")

    fixations = group_fixations_by_image(fixations)
    n_splits = min(config.n_splits, len(names))
    splitter = GroupKFold(n_splits=n_splits)
    rng = np.random.default_rng(config.random_seed)

    cache: dict[str, dict[str, FamilyMapResult]] = {}
    for name in names:
        cache[name] = build_family_maps(
            store, name, target_stride=config.target_stride, families=families
        )
    available = [
        f for f in families if all(f in cache[n] for n in names)
    ]
    if not available:
        raise ValueError(
            "No spatial feature family is available for every evaluation image"
        )
    cache = {
        name: {family: cache[name][family] for family in available}
        for name in names
    }

    records: list[dict] = []
    fold_records: list[dict] = []
    splits = list(
        splitter.split(np.zeros(len(names)), groups=np.asarray(names))
    )

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train_names = [names[i] for i in train_idx]
        test_names = [names[i] for i in test_idx]
        model_specs: dict[str, tuple[list[str], bool]] = {
            "spatial_only": ([], True)
        }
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
                xx, yy = _sample_training_pixels(
                    image_id, cache[image_id], fixations, model_families,
                    config, rng, spatial,
                )
                if len(yy):
                    train_x.append(xx)
                    train_y.append(yy)
            if not train_y:
                continue
            estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=config.logistic_c,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=config.random_seed,
                ),
            )
            estimator.fit(np.vstack(train_x), np.concatenate(train_y))
            fitted[model_name] = estimator

        for image_id in test_names:
            fmapset = cache[image_id]
            first = next(iter(fmapset.values())).primary
            density = _fixation_density(
                fixations, image_id, first, config.density_sigma_cells
            )
            positive = _fixation_density(fixations, image_id, first, 0) > 0
            fixation_indices = _fixation_cell_indices(fixations, image_id, first)

            equal_map = build_equal_weight_saliency_map(fmapset)
            records.append({
                "fold": fold,
                "image_id": image_id,
                "model": "integrated_equal_weight",
                **_metrics(
                    equal_map.data, density, positive, fixation_indices
                ),
            })

            for model_name, estimator in fitted.items():
                model_families, spatial = model_specs[model_name]
                xx, _, template = _design_for_image(
                    fmapset, model_families, spatial
                )
                finite = np.isfinite(xx).all(axis=1)
                prediction = np.full(xx.shape[0], np.nan, dtype=float)
                prediction[finite] = estimator.predict_proba(xx[finite])[:, 1]
                prediction = prediction.reshape(template.data.shape)
                records.append({
                    "fold": fold,
                    "image_id": image_id,
                    "model": model_name,
                    **_metrics(
                        prediction, density, positive, fixation_indices
                    ),
                })

        fold_records.append({
            "fold": fold,
            "n_train_images": len(train_names),
            "n_test_images": len(test_names),
            "train_images": train_names,
            "test_images": test_names,
        })

    scores = pd.DataFrame(records)
    if not scores.empty:
        metric_names = ("nss", "auc", "cc", "information_gain")
        summary_rows = []
        boot_rng = np.random.default_rng(config.random_seed + 1)
        for model_name, group in scores.groupby("model"):
            row = {
                "model": model_name,
                "n_images": int(group.image_id.nunique()),
            }
            for metric in metric_names:
                values = group[metric].dropna().to_numpy(dtype=float)
                row[metric] = float(values.mean()) if values.size else np.nan
                row[f"{metric}_sd"] = (
                    float(values.std(ddof=1)) if values.size > 1 else np.nan
                )
                if values.size and config.bootstrap_samples > 0:
                    draws = boot_rng.choice(
                        values,
                        size=(config.bootstrap_samples, values.size),
                        replace=True,
                    ).mean(axis=1)
                    low, high = np.percentile(draws, [2.5, 97.5])
                    row[f"{metric}_ci95_low"] = float(low)
                    row[f"{metric}_ci95_high"] = float(high)
                else:
                    row[f"{metric}_ci95_low"] = np.nan
                    row[f"{metric}_ci95_high"] = np.nan
            summary_rows.append(row)
        summary = pd.DataFrame(summary_rows)
    else:
        summary = pd.DataFrame()

    paired = _paired_bootstrap_comparisons(
        scores,
        baseline_model="spatial_only",
        n_bootstrap=config.bootstrap_samples,
        seed=config.random_seed + 2,
    )


    ablation_models = sorted(
        name for name in scores["model"].unique()
        if name.startswith("ablation_without__")
    )

    paired_ablations = _paired_bootstrap_comparisons(
        scores,
        baseline_model="learned_features_plus_spatial",
        models=ablation_models,
        n_bootstrap=config.bootstrap_samples,
        seed=config.random_seed + 3,
    )


    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out / "image_level_scores.csv", index=False)
        summary.to_csv(out / "model_summary.csv", index=False)
        paired.to_csv(out / "paired_model_comparisons.csv", index=False)
        paired_ablations.to_csv(
            out / "paired_ablation_comparisons.csv",
            index=False,
        )
        pd.DataFrame(fold_records).to_json(
            out / "cv_folds.json", orient="records", indent=2
        )
        config_payload = asdict(config)
        config_payload["metric_definitions"] = {
            "nss": "event-based NSS; mean standardized saliency sampled at every fixation event per image",
            "auc": "cell-based AUC; occupied grid cells are positives and other valid cells are negatives",
            "cc": "correlation between saliency prediction and normalized fixation density",
            "information_gain": "bits per fixation relative to a uniform spatial baseline",
            "bootstrap": "paired image-level model-minus-spatial_only differences",
        }
        (out / "evaluation_config.json").write_text(
            json.dumps(config_payload, indent=2), encoding="utf-8"
        )

    return scores, summary
