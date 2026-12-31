"""
Evaluate feature-driven ranked virtual scanpaths against COCO-FreeView human data.

Run from the project root:
  python scripts/evaluate_virtual_scanpaths.py

Inputs:
  data/raw/fixations/COCOFreeView_fixations_trainval.json
  outputs/integrated_saliency_pilot_v4/maps/<image_id>/saliency_maps.npz
  outputs/image_features/ (optional local feature maps for dwell-time estimates)

Virtual paths and dwell-time estimates are computed from image features only.
Human fixation records are loaded separately for evaluation.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaze_analysis.fixation_processing import load_records
from scipy.ndimage import zoom
from src.gaze_analysis.virtual_gaze_generation import (
    generate_feature_driven_scanpath,
    load_integrated_saliency_map,
)
from src.image_features.feature_config import FeatureConfig
from src.image_features.feature_maps import FeatureStore

FIXATION_FILE = PROJECT_ROOT / "data/raw/fixations/COCOFreeView_fixations_trainval.json"
MAP_ROOT = PROJECT_ROOT / "outputs/integrated_saliency_pilot_v4/maps"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/virtual_gaze_evaluation_pilot_v4"

MAP_VARIANTS = {
    "feature_only": "feature_only_equal_weight",
    "center_only": "gaussian_center_prior",
    "combined_feature_center": "combined_feature_center",
}
CENTER_WEIGHT = 0.15
VARIANT_COUNTS = {
    "feature_only": 12,
    "center_only": 4,
    "combined_feature_center": 16,
}
CENTER_ONLY_NMS_RADIUS_FRACTION = 0.16
FEATURE_DIR = PROJECT_ROOT / "outputs/image_features"
RANDOM_SEED = 20261230
CONDITION = "freeview"



def display_path(path: Path) -> str:
    """Prefer project-relative paths while keeping temporary test paths valid."""
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)

def normalized_points(points: np.ndarray, width: int, height: int) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")
    scale = np.array([max(width - 1, 1), max(height - 1, 1)], dtype=float)
    return np.clip(points / scale, 0.0, 1.0)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean accumulated normalized-Euclidean DTW cost."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")

    dp = np.full((len(a) + 1, len(b) + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[len(a), len(b)] / (len(a) + len(b)))


def discrete_frechet(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")

    ca = np.full((len(a), len(b)), -1.0, dtype=float)

    def rec(i: int, j: int) -> float:
        if ca[i, j] > -0.5:
            return ca[i, j]
        d = float(np.linalg.norm(a[i] - b[j]))
        if i == 0 and j == 0:
            value = d
        elif i > 0 and j == 0:
            value = max(rec(i - 1, 0), d)
        elif i == 0 and j > 0:
            value = max(rec(0, j - 1), d)
        else:
            value = max(min(rec(i - 1, j), rec(i - 1, j - 1), rec(i, j - 1)), d)
        ca[i, j] = value
        return value

    return float(rec(len(a) - 1, len(b) - 1))


def symmetric_chamfer(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean()))


def path_length(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    """1D Wasserstein distance computed from empirical quantiles."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    q = np.linspace(0.0, 1.0, 201)
    qa = np.quantile(a, q)
    qb = np.quantile(b, q)
    return float(np.trapezoid(np.abs(qa - qb), q))


def spatial_metrics(virtual_xy: np.ndarray, human_xy: np.ndarray, width: int, height: int) -> dict:
    v = normalized_points(virtual_xy, width, height)
    h = normalized_points(human_xy, width, height)
    return {
        "dtw_mean_normalized": dtw_distance(v, h),
        "discrete_frechet_normalized": discrete_frechet(v, h),
        "symmetric_chamfer_normalized": symmetric_chamfer(v, h),
        "fixation_count_virtual": int(len(v)),
        "fixation_count_human": int(len(h)),
        "fixation_count_abs_error": int(abs(len(v) - len(h))),
        "path_length_virtual_normalized": path_length(v),
        "path_length_human_normalized": path_length(h),
        "path_length_abs_error_normalized": abs(path_length(v) - path_length(h)),
    }


def read_human_trials(records: list[dict], selected_ids: set[str]) -> list[dict]:
    trials = []
    for record in records:
        image_id = str(record.get("name", "")).replace(".jpg", "")
        condition = str(record.get("condition", "")).lower()
        if image_id not in selected_ids or condition != CONDITION:
            continue

        x = np.asarray(record.get("X", []), dtype=float)
        y = np.asarray(record.get("Y", []), dtype=float)
        t = np.asarray(record.get("T", []), dtype=float)
        length = int(record.get("length", len(x)))

        if not (len(x) == len(y) == len(t) == length):
            continue
        if length == 0 or not (
            np.all(np.isfinite(x))
            and np.all(np.isfinite(y))
            and np.all(np.isfinite(t))
            and np.all(t > 0)
        ):
            continue

        trials.append(
            {
                "image_id": image_id,
                "participant": str(record.get("subject", "unknown")),
                "split": str(record.get("split", "unknown")).lower(),
                "xy": np.column_stack([x, y]),
                "durations": t,
                "length": length,
            }
        )
    return trials

def finite_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Average finite values only, preserving NaN where no valid value exists."""
    array = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(array)
    totals = np.sum(np.where(valid, array, 0.0), axis=axis)
    counts = np.sum(valid, axis=axis)

    result = np.full(totals.shape, np.nan, dtype=np.float32)
    np.divide(totals, counts, out=result, where=counts > 0)
    return result

def load_duration_feature_fields(store: FeatureStore, image_id: str, target_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Load optional image-only feature fields for the dwell-time heuristic."""
    try:
        maps = store.load_maps(image_id)
    except (FileNotFoundError, KeyError, ValueError):
        return {}
    aliases = {
        "local_contrast": "local_contrast",
        "grad_magnitude": "grad_magnitude",
        "gabor_frequency_energy": "gabor_frequency_energy",
        "local_fft_band_fraction": "local_fft_band_fraction",
        "local_fft_band_rms": "local_fft_band_rms",
    }
    result: dict[str, np.ndarray] = {}
    for output_name, key in aliases.items():
        fmap = maps.get(key)
        if fmap is None:
            continue
        values = np.asarray(fmap.to_full_resolution(), dtype=np.float32)
        if values.ndim > 2:
            values = finite_mean(values.reshape((-1, *values.shape[-2:])), axis=0)
        if values.shape != target_shape:
            factors = (target_shape[0] / values.shape[0], target_shape[1] / values.shape[1])
            values = zoom(values, factors, order=1)[:target_shape[0], :target_shape[1]]
        result[output_name] = values
    return result


def main() -> None:
    if not FIXATION_FILE.is_file():
        raise FileNotFoundError(f"Fixation file not found: {FIXATION_FILE}")
    if not MAP_ROOT.is_dir():
        raise FileNotFoundError(f"Saliency map directory not found: {MAP_ROOT}")

    map_files = sorted(MAP_ROOT.glob("*/saliency_maps.npz"))
    if not map_files:
        raise FileNotFoundError(f"No */saliency_maps.npz files found under {MAP_ROOT}")

    map_by_id = {p.parent.name: p for p in map_files}
    selected_ids = set(map_by_id)

    records = load_records(FIXATION_FILE)
    human_trials = read_human_trials(records, selected_ids)

    if not human_trials:
        raise RuntimeError("No valid freeview human trials matched the saliency-map IDs.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    feature_store = FeatureStore(FEATURE_DIR, config=FeatureConfig())

    virtual_by_variant: dict[str, dict[str, dict]] = {name: {} for name in MAP_VARIANTS}
    generation_rows = []

    for image_id in sorted(selected_ids):
        map_path = map_by_id[image_id]
        with np.load(map_path, allow_pickle=False) as data:
            missing = [key for key in MAP_VARIANTS.values() if key not in data.files]
            if missing:
                raise RuntimeError(
                    f"{map_path} is missing required ablation maps {missing}. "
                    "Rebuild maps with scripts/run_integrated_saliency.py."
                )
            image_width = int(np.asarray(data["image_width"]).squeeze())
            image_height = int(np.asarray(data["image_height"]).squeeze())
            maps = {name: np.asarray(data[key], dtype=np.float32) for name, key in MAP_VARIANTS.items()}

        image_trials = [t for t in human_trials if t["image_id"] == image_id]
        split_values = sorted({t["split"] for t in image_trials})
        image_split = split_values[0] if split_values else "unknown"
        feature_fields = load_duration_feature_fields(feature_store, image_id, maps["feature_only"].shape)

        for variant, saliency in maps.items():
            virtual_path = generate_feature_driven_scanpath(
                saliency_map=saliency,
                image_width=image_width,
                image_height=image_height,
                count=VARIANT_COUNTS[variant],
                feature_maps=feature_fields,
                # Dwell heuristic is held constant across spatial-prior ablations.
                duration_saliency_map=maps["feature_only"],
                # The Gaussian prior is unimodal, so sample its dense ranked
                # field with stronger spatial suppression instead of peak finding.
                candidate_mode="dense" if variant == "center_only" else "local_maxima",
                nms_radius_fraction=(
                    CENTER_ONLY_NMS_RADIUS_FRACTION
                    if variant == "center_only" else 0.055
                ),
            )
            virtual_by_variant[variant][image_id] = {
                "path": virtual_path, "width": image_width, "height": image_height,
                "split": image_split, "map_path": display_path(map_path),
                "duration_feature_fields": sorted(feature_fields),
            }
            generation_rows.append({
                "image_id": image_id, "model_variant": variant, "split": image_split,
                "map_path": display_path(map_path),
                "map_key": MAP_VARIANTS[variant], "map_shape": f"{saliency.shape[0]}x{saliency.shape[1]}",
                "target_virtual_fixations": VARIANT_COUNTS[variant],
                "virtual_fixations": len(virtual_path),
                "candidate_mode": "dense" if variant == "center_only" else "local_maxima_with_dense_fallback",
                "nms_radius_fraction": (
                    CENTER_ONLY_NMS_RADIUS_FRACTION if variant == "center_only" else 0.055
                ),
                "virtual_total_estimated_duration_ms": float(sum(p["estimated_duration_ms"] for p in virtual_path)),
                "duration_method": "same feature-only dwell heuristic across spatial-prior variants; not fitted to human T",
                "duration_feature_fields": ";".join(sorted(feature_fields)),
                "center_prior_weight": CENTER_WEIGHT if variant == "combined_feature_center" else (1.0 if variant == "center_only" else 0.0),
            })

    # Preserve the original JSON contract for the combined model and add a
    # complete variant-indexed artifact for the three-way comparison.
    combined_paths = virtual_by_variant["combined_feature_center"]
    (OUTPUT_ROOT / "virtual_scanpaths.json").write_text(
        json.dumps({image_id: {"width": item["width"], "height": item["height"],
                              "split": item["split"], "duration_feature_fields": item["duration_feature_fields"],
                              "fixations": item["path"]}
                    for image_id, item in combined_paths.items()}, indent=2), encoding="utf-8"
    )
    (OUTPUT_ROOT / "virtual_scanpaths_by_variant.json").write_text(
        json.dumps({variant: {image_id: {"width": item["width"], "height": item["height"],
                                         "split": item["split"], "duration_feature_fields": item["duration_feature_fields"],
                                         "fixations": item["path"]}
                             for image_id, item in image_items.items()}
                    for variant, image_items in virtual_by_variant.items()}, indent=2), encoding="utf-8"
    )

    trial_rows = []
    for variant, image_items in virtual_by_variant.items():
        for human in human_trials:
            image_id = human["image_id"]
            virtual = image_items[image_id]
            vpath = virtual["path"]
            vxy = np.asarray([[p["x"], p["y"]] for p in vpath], dtype=float)
            vdur = np.asarray([p["estimated_duration_ms"] for p in vpath], dtype=float)
            metrics = spatial_metrics(vxy, human["xy"], virtual["width"], virtual["height"])
            metrics.update({
                "image_id": image_id, "participant": human["participant"], "split": human["split"],
                "model_variant": variant,
                "human_total_fixation_duration_ms": float(human["durations"].sum()),
                "virtual_total_estimated_duration_ms": float(vdur.sum()),
                "total_duration_abs_error_ms": float(abs(vdur.sum() - human["durations"].sum())),
                "duration_wasserstein_ms": wasserstein_1d(vdur, human["durations"]),
                "human_fixation_duration_median_ms": float(np.median(human["durations"])),
                "virtual_fixation_duration_median_ms": float(np.median(vdur)),
            })
            trial_rows.append(metrics)

    # Human-human baseline: all unordered pairs of observers on the same image.
    hh_rows = []
    trials_by_image: dict[str, list[dict]] = {}
    for trial in human_trials:
        trials_by_image.setdefault(trial["image_id"], []).append(trial)

    for image_id, image_trials in trials_by_image.items():
        width = combined_paths[image_id]["width"]
        height = combined_paths[image_id]["height"]
        for a, b in combinations(image_trials, 2):
            m = spatial_metrics(a["xy"], b["xy"], width, height)
            m.update(
                {
                    "image_id": image_id,
                    "participant_a": a["participant"],
                    "participant_b": b["participant"],
                    "split": a["split"],
                    "duration_wasserstein_ms": wasserstein_1d(a["durations"], b["durations"]),
                }
            )
            hh_rows.append(m)

    trial_df = pd.DataFrame(trial_rows)
    hh_df = pd.DataFrame(hh_rows)
    generation_df = pd.DataFrame(generation_rows)

    # Image-level aggregation avoids treating observers of one image as independent images.
    numeric_metrics = [
        "dtw_mean_normalized",
        "discrete_frechet_normalized",
        "symmetric_chamfer_normalized",
        "fixation_count_abs_error",
        "path_length_abs_error_normalized",
        "duration_wasserstein_ms",
        "total_duration_abs_error_ms",
    ]
    image_summary = (
        trial_df.groupby(["image_id", "split", "model_variant"], as_index=False)[numeric_metrics]
        .mean()
        .rename(columns={c: f"mean_{c}" for c in numeric_metrics})
    )

    trial_df.to_csv(OUTPUT_ROOT / "virtual_vs_human_trial_metrics.csv", index=False)
    hh_df.to_csv(OUTPUT_ROOT / "human_vs_human_baseline.csv", index=False)
    generation_df.to_csv(OUTPUT_ROOT / "virtual_scanpath_generation_summary.csv", index=False)
    image_summary.to_csv(OUTPUT_ROOT / "image_level_summary.csv", index=False)

    # Compact run metadata and data-integrity summary.
    metadata = {
        "fixation_file": display_path(FIXATION_FILE),
        "map_root": display_path(MAP_ROOT),
        "map_variants": MAP_VARIANTS,
        "center_prior": {"type": "Gaussian spatial prior", "center_weight": CENTER_WEIGHT, "sigma_fraction_of_half_diagonal": 0.25, "learned_from_human_fixations": False},
        "ablation_design": "feature-only vs center-only vs combined feature+center; same feature-only duration heuristic across variants",
        "output_root": display_path(OUTPUT_ROOT),
        "random_seed": RANDOM_SEED,
        "matched_map_images": len(selected_ids),
        "valid_human_trials": len(human_trials),
        "train_human_trials": sum(t["split"] == "train" for t in human_trials),
        "valid_human_trials_split": sum(t["split"] == "valid" for t in human_trials),
        "human_human_pairs": len(hh_df),
        "virtual_scanpath_method": (
            "feature-only: 12 ranked local maxima with dense-map fallback; "
            "center-only: 4 dense Gaussian-prior samples with stronger NMS; "
            "combined: 16 ranked local maxima with dense-map fallback"
        ),
        "target_virtual_fixations_by_variant": VARIANT_COUNTS,
        "center_only_nms_radius_fraction": CENTER_ONLY_NMS_RADIUS_FRACTION,
        "virtual_duration_method": "fixed feature-driven relative dwell-time heuristic; no human fixation labels used",
        "duration_bounds_ms": [180.0, 500.0],
        "duration_feature_sources": {
            "local_complexity": "local_contrast and gradient magnitude maps; zero contribution when unavailable",
            "spatial_frequency_energy": "shortest-wavelength Gabor energy and high-band local FFT; zero contribution when unavailable",
        },
        "duration_components_and_weights": {
            "saliency_strength": 0.30, "peak_prominence": 0.25,
            "local_feature_complexity": 0.20, "spatial_frequency_energy": 0.15,
            "peak_isolation": 0.10,
        },
        "temporal_interpretation": (
            "Human T values are observed per-fixation durations in milliseconds and are used only "
            "as independent evaluation ground truth. Virtual durations are image-feature-derived "
            "heuristic estimates; they are not measured human durations or validated predictions."
        ),
    }
    with open(OUTPUT_ROOT / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== VIRTUAL GAZE EVALUATION COMPLETE ===")
    print(f"Matched map images: {len(selected_ids)}")
    print(f"Human freeview trials: {len(human_trials)}")
    print(f"Train trials: {metadata['train_human_trials']}")
    print(f"Validation trials: {metadata['valid_human_trials_split']}")
    print("Virtual duration estimates are derived from image features, not sampled from human data.")
    print(f"Human-human pairs: {len(hh_df)}")
    print(f"Output directory: {OUTPUT_ROOT}")
    print("\nGenerated files:")
    for name in [
        "virtual_vs_human_trial_metrics.csv",
        "human_vs_human_baseline.csv",
        "virtual_scanpath_generation_summary.csv",
        "image_level_summary.csv",
        "virtual_scanpaths.json",
        "virtual_scanpaths_by_variant.json",
        "run_metadata.json",
    ]:
        print(f" - {name}")


if __name__ == "__main__":
    main()
