"""
Evaluate saliency-driven virtual scanpaths against COCO-FreeView human data.

Run from the project root:
  python scripts/evaluate_virtual_scanpaths.py

Inputs:
  data/raw/fixations/COCOFreeView_fixations_trainval.json
  outputs/integrated_saliency_pilot_v2/maps/<image_id>/saliency_maps.npz

Outputs are written separately to:
  outputs/virtual_gaze_evaluation_pilot_v2/

Only TRAIN records are used to estimate virtual fixation-count and duration
distributions. VALID records are used only for independent evaluation.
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
from src.gaze_analysis.virtual_gaze_generation import (
    generate_virtual_scanpath,
    load_integrated_saliency_map,
    sample_durations_within_window,
)

FIXATION_FILE = PROJECT_ROOT / "data/raw/fixations/COCOFreeView_fixations_trainval.json"
MAP_ROOT = PROJECT_ROOT / "outputs/integrated_saliency_pilot_v2/maps"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/virtual_gaze_evaluation_pilot_v2"

MAP_KEY = "integrated_equal_weight"
PRESENTATION_WINDOW_MS = 5000.0
RANDOM_SEED = 20261230
CONDITION = "freeview"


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

    # Training-only empirical distributions; validation records are excluded.
    train_trials = [t for t in human_trials if t["split"] == "train"]
    if not train_trials:
        raise RuntimeError("No TRAIN trials found for fitting duration/count distributions.")

    all_train_durations = np.concatenate([t["durations"] for t in train_trials])
    all_train_counts = np.asarray([t["length"] for t in train_trials], dtype=int)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rng_master = np.random.default_rng(RANDOM_SEED)

    virtual_by_id: dict[str, dict] = {}
    generation_rows = []

    for image_id in sorted(selected_ids):
        map_path = map_by_id[image_id]
        saliency, image_width, image_height = load_integrated_saliency_map(
            str(map_path), key=MAP_KEY
        )

        # Leave-one-image-out pools for TRAIN images; VALID uses all TRAIN only.
        image_split_values = {t["split"] for t in human_trials if t["image_id"] == image_id}
        image_split = sorted(image_split_values)[0] if image_split_values else "unknown"

        if image_split == "train":
            fitting_trials = [t for t in train_trials if t["image_id"] != image_id]
        else:
            fitting_trials = train_trials

        if not fitting_trials:
            fitting_trials = train_trials

        duration_pool = np.concatenate([t["durations"] for t in fitting_trials])
        count_pool = np.asarray([t["length"] for t in fitting_trials], dtype=int)

        rng = np.random.default_rng(int(rng_master.integers(0, 2**32 - 1)))
        sampled_count = int(rng.choice(count_pool))
        durations = sample_durations_within_window(
            duration_pool,
            n_fixations=sampled_count,
            window_ms=PRESENTATION_WINDOW_MS,
            rng=rng,
        )

        virtual_path = generate_virtual_scanpath(
            saliency_map=saliency,
            image_width=image_width,
            image_height=image_height,
            durations_ms=durations,
        )

        virtual_by_id[image_id] = {
            "path": virtual_path,
            "width": image_width,
            "height": image_height,
            "split": image_split,
            "map_path": str(map_path.relative_to(PROJECT_ROOT)),
        }

        total_duration = float(sum(p["duration_ms"] for p in virtual_path))
        generation_rows.append(
            {
                "image_id": image_id,
                "split": image_split,
                "map_path": str(map_path.relative_to(PROJECT_ROOT)),
                "map_shape": f"{saliency.shape[0]}x{saliency.shape[1]}",
                "virtual_fixations": len(virtual_path),
                "virtual_total_fixation_duration_ms": total_duration,
                "presentation_window_ms": PRESENTATION_WINDOW_MS,
            }
        )

    trial_rows = []
    for human in human_trials:
        image_id = human["image_id"]
        virtual = virtual_by_id[image_id]
        vpath = virtual["path"]
        vxy = np.asarray([[p["x"], p["y"]] for p in vpath], dtype=float)
        vdur = np.asarray([p["duration_ms"] for p in vpath], dtype=float)

        metrics = spatial_metrics(
            vxy, human["xy"], virtual["width"], virtual["height"]
        )
        metrics.update(
            {
                "image_id": image_id,
                "participant": human["participant"],
                "split": human["split"],
                "human_total_fixation_duration_ms": float(human["durations"].sum()),
                "virtual_total_fixation_duration_ms": float(vdur.sum()),
                "total_duration_abs_error_ms": float(abs(vdur.sum() - human["durations"].sum())),
                "duration_wasserstein_ms": wasserstein_1d(vdur, human["durations"]),
                "human_fixation_duration_median_ms": float(np.median(human["durations"])),
                "virtual_fixation_duration_median_ms": float(np.median(vdur)),
            }
        )
        trial_rows.append(metrics)

    # Human-human baseline: all unordered pairs of observers on the same image.
    hh_rows = []
    trials_by_image: dict[str, list[dict]] = {}
    for trial in human_trials:
        trials_by_image.setdefault(trial["image_id"], []).append(trial)

    for image_id, image_trials in trials_by_image.items():
        width = virtual_by_id[image_id]["width"]
        height = virtual_by_id[image_id]["height"]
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
        trial_df.groupby(["image_id", "split"], as_index=False)[numeric_metrics]
        .mean()
        .rename(columns={c: f"mean_{c}" for c in numeric_metrics})
    )

    trial_df.to_csv(OUTPUT_ROOT / "virtual_vs_human_trial_metrics.csv", index=False)
    hh_df.to_csv(OUTPUT_ROOT / "human_vs_human_baseline.csv", index=False)
    generation_df.to_csv(OUTPUT_ROOT / "virtual_scanpath_generation_summary.csv", index=False)
    image_summary.to_csv(OUTPUT_ROOT / "image_level_summary.csv", index=False)

    # Compact run metadata and data-integrity summary.
    metadata = {
        "fixation_file": str(FIXATION_FILE.relative_to(PROJECT_ROOT)),
        "map_root": str(MAP_ROOT.relative_to(PROJECT_ROOT)),
        "map_key": MAP_KEY,
        "output_root": str(OUTPUT_ROOT.relative_to(PROJECT_ROOT)),
        "presentation_window_ms": PRESENTATION_WINDOW_MS,
        "random_seed": RANDOM_SEED,
        "matched_map_images": len(selected_ids),
        "valid_human_trials": len(human_trials),
        "train_human_trials": sum(t["split"] == "train" for t in human_trials),
        "valid_human_trials_split": sum(t["split"] == "valid" for t in human_trials),
        "human_human_pairs": len(hh_df),
        "duration_and_count_distributions_fitted_from": "TRAIN records only",
        "train_generation_uses_leave_one_image_out_pool": True,
        "temporal_interpretation": (
            "T is used as the per-fixation duration field supplied in the source records; "
            "the script does not force human or virtual fixation-duration sums to equal 5000 ms."
        ),
    }
    with open(OUTPUT_ROOT / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== VIRTUAL GAZE EVALUATION COMPLETE ===")
    print(f"Matched map images: {len(selected_ids)}")
    print(f"Human freeview trials: {len(human_trials)}")
    print(f"Train trials: {metadata['train_human_trials']}")
    print(f"Validation trials: {metadata['valid_human_trials_split']}")
    print(f"Human-human pairs: {len(hh_df)}")
    print(f"Output directory: {OUTPUT_ROOT}")
    print("\nGenerated files:")
    for name in [
        "virtual_vs_human_trial_metrics.csv",
        "human_vs_human_baseline.csv",
        "virtual_scanpath_generation_summary.csv",
        "image_level_summary.csv",
        "run_metadata.json",
    ]:
        print(f" - {name}")


if __name__ == "__main__":
    main()
