"""Build the integrated equal-weight saliency map from extracted research maps."""
from __future__ import annotations

from pathlib import Path

from src.image_features.feature_config import FeatureConfig, PreprocessingConfig
from src.image_features.feature_maps import FeatureStore
from src.image_features.saliency_model import build_equal_weight_saliency_map, build_family_maps

MODEL_VERSION = "equal-weight-feature-integration-v1"


def predict_saliency(image_path: Path, output_dir: Path) -> tuple[str, str]:
    """Return a real integrated saliency preview and its algorithm version.

    This is the project's deterministic equal-weight feature integration, not a
    trained neural network and does not require human-fixation labels at runtime.
    """
    from .visualization_service import save_feature_preview

    config = FeatureConfig(preprocessing=PreprocessingConfig(expected_size=None))
    feature_dir = Path(output_dir) / "research_features"
    image_name = Path(image_path).name
    store = FeatureStore(feature_dir, config=config)
    family_maps = build_family_maps(store, image_name, target_stride=16)
    integrated = build_equal_weight_saliency_map(family_maps)
    filename = "integrated_predicted_saliency.png"
    save_feature_preview(integrated, Path(output_dir) / filename, cmap="magma")
    # Keep the raw numerical saliency field for downstream virtual-gaze simulation.
    import numpy as np
    np.save(Path(output_dir) / "integrated_saliency_raw.npy",
            np.asarray(integrated.data, dtype=np.float32))
    return filename, MODEL_VERSION
