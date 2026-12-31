from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def test_evaluation_script_compares_all_three_center_prior_variants(tmp_path, monkeypatch):
    from scripts import evaluate_virtual_scanpaths as evaluation

    fixation_file = tmp_path / "fixations.json"
    map_root = tmp_path / "maps"
    output_root = tmp_path / "evaluation"
    feature_root = tmp_path / "features"
    image_id = "000000000001"
    map_dir = map_root / image_id
    map_dir.mkdir(parents=True)
    feature_root.mkdir()

    yy, xx = np.mgrid[0:40, 0:40]
    feature = np.exp(-(((xx - 8) ** 2 + (yy - 8) ** 2) / (2 * 3.0 ** 2)))
    feature += 0.75 * np.exp(-(((xx - 31) ** 2 + (yy - 30) ** 2) / (2 * 4.0 ** 2)))
    center = np.exp(-(((xx - 19.5) ** 2 + (yy - 19.5) ** 2) / (2 * 13.0 ** 2)))
    combined = 0.85 * (feature - feature.min()) / (feature.max() - feature.min()) + 0.15 * center
    np.savez_compressed(
        map_dir / "saliency_maps.npz",
        feature_only_equal_weight=feature.astype(np.float32),
        gaussian_center_prior=center.astype(np.float32),
        combined_feature_center=combined.astype(np.float32),
        image_width=np.asarray(400), image_height=np.asarray(400),
    )

    records = []
    for subject, offset in [("S1", 0), ("S2", 2), ("S3", -2)]:
        records.append({
            "name": f"{image_id}.jpg", "subject": subject, "condition": "freeview",
            "X": [80 + offset, 310 + offset], "Y": [80 + offset, 300 + offset],
            "T": [120.0, 160.0], "length": 2, "split": "valid",
        })
    fixation_file.write_text(json.dumps(records), encoding="utf-8")

    monkeypatch.setattr(evaluation, "FIXATION_FILE", fixation_file)
    monkeypatch.setattr(evaluation, "MAP_ROOT", map_root)
    monkeypatch.setattr(evaluation, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(evaluation, "FEATURE_DIR", feature_root)

    evaluation.main()

    trials = pd.read_csv(output_root / "virtual_vs_human_trial_metrics.csv")
    summary = pd.read_csv(output_root / "image_level_summary.csv")
    generated = pd.read_csv(output_root / "virtual_scanpath_generation_summary.csv")
    assert set(trials.model_variant) == {"feature_only", "center_only", "combined_feature_center"}
    assert len(trials) == 9
    assert len(summary) == 3
    assert len(generated) == 3
    generated_counts = generated.set_index("model_variant")["virtual_fixations"].to_dict()
    assert generated_counts == {
        "feature_only": 12,
        "center_only": 4,
        "combined_feature_center": 16,
    }
    assert (output_root / "virtual_scanpaths_by_variant.json").is_file()
    metadata = json.loads((output_root / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["center_prior"]["learned_from_human_fixations"] is False
    assert "same feature-only duration heuristic" in metadata["ablation_design"]
    assert metadata["target_virtual_fixations_by_variant"] == {
        "feature_only": 12,
        "center_only": 4,
        "combined_feature_center": 16,
    }
