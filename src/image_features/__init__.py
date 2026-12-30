"""Part 3: image feature extraction (independent of gaze data)."""
from .feature_config import ColorConfig, FeatureConfig
from .feature_extraction_pipeline import run_extraction
from .feature_maps import FeatureMap, FeatureStore

__all__ = ["ColorConfig", "FeatureConfig", "FeatureMap", "FeatureStore", "run_extraction"]
