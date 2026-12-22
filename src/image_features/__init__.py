"""Part 3: image feature extraction (independent of gaze data)."""
from .feature_config import FeatureConfig
from .feature_extraction_pipeline import run_extraction
from .feature_maps import FeatureMap, FeatureStore

__all__ = ["FeatureConfig", "FeatureMap", "FeatureStore", "run_extraction"]
