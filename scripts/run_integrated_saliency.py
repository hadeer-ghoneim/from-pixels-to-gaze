"""Build integrated saliency maps and run image-grouped fixation evaluation.

Example (from the repository root):
python scripts/run_integrated_saliency.py --fixations data/raw/COCOFreeView_fixations_trainval.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gaze_analysis.fixation_processing import load_records, records_to_dataframes
from src.image_features.feature_maps import FeatureStore
from src.image_features.saliency_model import (
    EvaluationConfig, build_equal_weight_saliency_map, build_family_maps,
    build_gaussian_center_prior, combine_feature_map_with_center_prior,
    evaluate_grouped_models, save_saliency_maps,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixations", required=True, help="Path to COCO-FreeView fixation JSON")
    parser.add_argument("--features", default="outputs/image_features", help="Feature extraction output directory")
    parser.add_argument("--output", default="outputs/integrated_saliency", help="Output directory")
    parser.add_argument("--stride", type=int, default=16, choices=(8, 16))
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--center-weight", type=float, default=0.15, help="Fixed non-fitted Gaussian center-prior contribution")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()

    records = load_records(args.fixations)
    # `condition` is optional in the source schema. Keep records when it is
    # absent or null; when supplied, retain only free-viewing records.
    n_all = len(records)
    records = [
        record for record in records
        if record.get("condition") is None
        or str(record["condition"]).lower() == "freeview"
    ]
    if not records:
        raise SystemExit(
            f"No free-viewing records among {n_all}; check the optional 'condition' field."
        )
    _, fixations = records_to_dataframes(records)
    fixations = fixations.loc[fixations.in_bounds.astype(bool)].copy()
    store = FeatureStore(ROOT / args.features)
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)

    indexed = sorted({str(v) for v in fixations.image_id})
    available = [name for name in indexed if store.available_families(name)]
    if args.max_images:
        available = available[:args.max_images]
    if len(available) < 2:
        raise SystemExit(
            f"Only {len(available)} images have extracted feature files. "
            "Run Part 3 full extraction first, then rerun this script."
        )

    map_root = output / "maps"
    manifest_rows = []
    for i, image_name in enumerate(available, 1):
        family_maps = build_family_maps(store, image_name, target_stride=args.stride)
        integrated = build_equal_weight_saliency_map(family_maps)
        center_prior = build_gaussian_center_prior(integrated)
        combined = combine_feature_map_with_center_prior(integrated, center_prior, center_weight=args.center_weight)
        saved = save_saliency_maps(map_root, image_name, family_maps, integrated, center_prior=center_prior, combined=combined, center_weight=args.center_weight)
        manifest_rows.append({"image_name": image_name, "n_families": len(family_maps),
                              "families": ";".join(family_maps), "output_dir": str(saved)})
        if i % 50 == 0 or i == len(available):
            print(f"Built maps: {i}/{len(available)}")
    pd.DataFrame(manifest_rows).to_csv(output / "map_manifest.csv", index=False)

    if not args.skip_evaluation:
        config = EvaluationConfig(target_stride=args.stride, n_splits=args.folds,
                                  random_seed=args.seed)
        scores, summary = evaluate_grouped_models(
            store, fixations, available, config=config, output_dir=output / "evaluation"
        )
        print("\nFixed image-only saliency evaluation summary:")
        print(summary.to_string(index=False))
    print(f"\nCompleted {len(available)} images. Outputs: {output}")


if __name__ == "__main__":
    main()
