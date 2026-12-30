"""Run the project's original image-feature extraction pipeline for one upload."""
from __future__ import annotations

from pathlib import Path

from src.image_features.feature_config import FeatureConfig, PreprocessingConfig
from src.image_features.feature_extraction_pipeline import canonical_families, process_image
from src.image_features.gabor_features import GaborBank

# The eight spatial families used by the integrated saliency implementation.
RESEARCH_FAMILIES = (
    "luminance",
    "local_contrast",
    "gabor",
    "gradients",
    "color",
    "center_surround",
    "orientation_contrast",
    "local_fft",
)

# Frontend card key -> source research family.
FEATURE_FAMILIES = {
    "luminance": "luminance",
    "local_contrast": "local_contrast",
    "gabor": "gabor",
    "gradients": "gradients",
    "color_opponency": "color",
    "center_surround": "center_surround",
    "orientation_contrast": "orientation_contrast",
    "local_fft": "local_fft",
}


def extract_feature_maps(image_path: Path, output_dir: Path) -> dict[str, str | None]:
    """Extract real feature arrays and save PNG previews for all eight families.

    Uploads can have arbitrary dimensions, so the research preprocessing size
    check is disabled for this interactive path. The source research algorithms,
    family definitions and default feature parameters remain unchanged.
    """
    from src.image_features.feature_maps import FeatureStore
    from src.image_features.saliency_model import build_family_maps
    from .visualization_service import save_feature_preview

    output_dir = Path(output_dir)
    feature_dir = output_dir / "research_features"
    image_name = Path(image_path).name
    config = FeatureConfig(preprocessing=PreprocessingConfig(expected_size=None))
    families = canonical_families(RESEARCH_FAMILIES)
    bank = GaborBank(config.gabor, config.preprocessing.boundary, cache_kernel_ffts=False)

    result = process_image(
        image_name=image_name,
        image_path=Path(image_path),
        output_dir=feature_dir,
        config=config,
        families=families,
        bank=bank,
        force=True,
    )
    if result.status == "failed":
        raise RuntimeError(f"Feature extraction failed ({result.error_type}): {result.error_message}")

    store = FeatureStore(feature_dir, config=config)
    family_maps = build_family_maps(store, image_name, target_stride=16)
    previews: dict[str, str | None] = {key: None for key in FEATURE_FAMILIES}
    for ui_key, research_family in FEATURE_FAMILIES.items():
        family_result = family_maps.get(research_family)
        if family_result is None:
            continue
        filename = f"feature_{ui_key}.png"
        cmap_by_family = {
            "luminance": "gray",
            "local_contrast": "magma",
            "gabor": "inferno",
            "gradients": "turbo",
            "color_opponency": "coolwarm",
            "center_surround": "viridis",
            "orientation_contrast": "turbo",
            "local_fft": "viridis",
        }
        save_feature_preview(family_result.primary, output_dir / filename,
                             cmap=cmap_by_family[ui_key])
        previews[ui_key] = filename
    return previews


def extract_detailed_visualizations(image_path: Path, output_dir: Path) -> dict[str, str]:
    """Save interpretable RGB and component-level research visualizations.

    These are views of the same extracted arrays; no feature equations are changed.
    """
    import numpy as np
    from PIL import Image
    from src.image_features.feature_maps import FeatureMap, FeatureStore
    from .visualization_service import save_array_preview, save_feature_preview

    output_dir = Path(output_dir)
    feature_dir = output_dir / "research_features"
    image_name = Path(image_path).name
    store = FeatureStore(feature_dir, config=FeatureConfig(
        preprocessing=PreprocessingConfig(expected_size=None)))
    maps = store.load_maps(image_name)
    saved: dict[str, str] = {}

    # Original RGB channels, not opponent-channel approximations.
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    for index, channel in enumerate(("red", "green", "blue")):
        filename = f"detail_rgb_{channel}.png"
        save_array_preview(rgb[..., index], output_dir / filename, cmap="gray")
        saved[f"RGB — {channel.title()} channel"] = filename

    # Gradient components and direction (cyclic hue representation).
    if "grad_x" in maps and "grad_y" in maps:
        gx, gy = maps["grad_x"], maps["grad_y"]
        orientation = FeatureMap("grad_orientation", np.arctan2(gy.data, gx.data).astype(np.float32),
                                 gx.image_width, gx.image_height, gx.stride)
        maps["grad_orientation"] = orientation
    for key, title, cmap, signed in (("grad_x", "Gradient X", "coolwarm", True),
                                     ("grad_y", "Gradient Y", "coolwarm", True),
                                     ("grad_magnitude", "Gradient Magnitude", "magma", False),
                                     ("grad_orientation", "Gradient Direction", "twilight", False)):
        fmap = maps.get(key)
        if fmap is not None:
            filename = f"detail_{key}.png"
            save_feature_preview(fmap, output_dir / filename, cmap=cmap, signed=signed)
            saved[title] = filename

    # Gabor: aggregate energy plus per-orientation and per-wavelength maps.
    for key, title, cmap in (("gabor_aggregate_energy", "Gabor Aggregate Energy", "magma"),
                             ("gabor_orientation_energy", "Gabor Orientation Energy", "viridis"),
                             ("gabor_frequency_energy", "Gabor Wavelength Energy", "inferno")):
        fmap = maps.get(key)
        if fmap is not None:
            arr = np.asarray(fmap.data)
            if arr.ndim == 2:
                filename = f"detail_{key}.png"
                save_feature_preview(fmap, output_dir / filename, cmap=cmap)
                saved[title] = filename
            else:
                # Flatten any leading feature axes into individually viewable 2-D maps.
                channels = arr.reshape((-1, *arr.shape[-2:]))
                for idx in range(min(channels.shape[0], 8)):
                    part = FeatureMap(f"{key}_{idx}", channels[idx], fmap.image_width, fmap.image_height, fmap.stride)
                    filename = f"detail_{key}_{idx + 1}.png"
                    save_feature_preview(part, output_dir / filename, cmap=cmap)
                    saved[f"{title} {idx + 1}"] = filename

    # Color opponency: signed opponent channels use a diverging map.
    for key, title, cmap, signed in (("color_rg", "Red–Green Opponency", "coolwarm", True),
                                     ("color_by", "Blue–Yellow Opponency", "coolwarm", True),
                                     ("color_chroma", "Color Chroma", "viridis", False),
                                     ("color_contrast_rg", "Local Red–Green Contrast", "magma", False),
                                     ("color_contrast_by", "Local Blue–Yellow Contrast", "magma", False),
                                     ("color_contrast", "Local Color Contrast", "inferno", False)):
        fmap = maps.get(key)
        if fmap is None:
            continue
        arr = np.asarray(fmap.data)
        if arr.ndim == 2:
            filename = f"detail_{key}.png"
            save_feature_preview(fmap, output_dir / filename, cmap=cmap, signed=signed)
            saved[title] = filename
        else:
            channels = arr.reshape((-1, *arr.shape[-2:]))
            for idx in range(min(channels.shape[0], 4)):
                part = FeatureMap(f"{key}_{idx}", channels[idx], fmap.image_width, fmap.image_height, fmap.stride)
                filename = f"detail_{key}_{idx + 1}.png"
                save_feature_preview(part, output_dir / filename, cmap=cmap, signed=signed)
                saved[f"{title} {idx + 1}"] = filename

    # Center-surround signed/absolute responses and contrast components.
    for key, title, cmap, signed in (("dog_signed", "Signed Difference of Gaussians", "coolwarm", True),
                                     ("dog_abs", "Absolute Difference of Gaussians", "magma", False),
                                     ("cs_contrast_center", "Center Contrast", "viridis", False),
                                     ("cs_contrast_surround", "Surround Contrast", "viridis", False),
                                     ("cs_contrast_diff", "Center–Surround Contrast Difference", "coolwarm", True),
                                     ("cs_contrast_log_ratio", "Center–Surround Log Contrast Ratio", "coolwarm", True)):
        fmap = maps.get(key)
        if fmap is None:
            continue
        arr = np.asarray(fmap.data)
        if arr.ndim == 2:
            filename = f"detail_{key}.png"
            save_feature_preview(fmap, output_dir / filename, cmap=cmap, signed=signed)
            saved[title] = filename
        else:
            channels = arr.reshape((-1, *arr.shape[-2:]))
            for idx in range(min(channels.shape[0], 4)):
                part = FeatureMap(f"{key}_{idx}", channels[idx], fmap.image_width, fmap.image_height, fmap.stride)
                filename = f"detail_{key}_{idx + 1}.png"
                save_feature_preview(part, output_dir / filename, cmap=cmap, signed=signed)
                saved[f"{title} {idx + 1}"] = filename

    # Local FFT spatial-band diagnostics (global FFT has no spatial map).
    for key, title, cmap in (("local_fft_band_rms", "Local FFT Band RMS", "magma"),
                             ("local_fft_total_rms", "Local FFT Total RMS", "viridis"),
                             ("local_fft_band_fraction", "Local FFT Band Fraction", "turbo")):
        fmap = maps.get(key)
        if fmap is None:
            continue
        arr = np.asarray(fmap.data)
        if arr.ndim == 2:
            filename = f"detail_{key}.png"
            save_feature_preview(fmap, output_dir / filename, cmap=cmap)
            saved[title] = filename
        else:
            channels = arr.reshape((-1, *arr.shape[-2:]))
            for idx in range(min(channels.shape[0], 6)):
                part = FeatureMap(f"{key}_{idx}", channels[idx], fmap.image_width, fmap.image_height, fmap.stride)
                filename = f"detail_{key}_{idx + 1}.png"
                save_feature_preview(part, output_dir / filename, cmap=cmap)
                saved[f"{title} {idx + 1}"] = filename

    # Orientation contrast: magnitude, angle difference and coherence diagnostics.
    for key, title, cmap, signed in (("oc_l1", "Orientation Contrast Response", "viridis", False),
                                     ("oc_angle_diff_deg", "Dominant Orientation Difference", "turbo", False),
                                     ("oc_coherence_center", "Center Orientation Coherence", "viridis", False),
                                     ("oc_coherence_surround", "Surround Orientation Coherence", "viridis", False),
                                     ("oc_energy_contrast", "Orientation Energy Contrast", "coolwarm", True)):
        fmap = maps.get(key)
        if fmap is not None:
            arr = np.asarray(fmap.data)
            if arr.ndim == 2:
                filename = f"detail_{key}.png"
                save_feature_preview(fmap, output_dir / filename, cmap=cmap, signed=signed)
                saved[title] = filename
            else:
                channels = arr.reshape((-1, *arr.shape[-2:]))
                for idx in range(min(channels.shape[0], 4)):
                    part = FeatureMap(f"{key}_{idx}", channels[idx], fmap.image_width, fmap.image_height, fmap.stride)
                    filename = f"detail_{key}_{idx + 1}.png"
                    save_feature_preview(part, output_dir / filename, cmap=cmap, signed=signed)
                    saved[f"{title} {idx + 1}"] = filename

    return saved
