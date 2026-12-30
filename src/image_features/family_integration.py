"""Within-family feature-map normalization and integration.

This module creates interpretable, per-family maps from the feature maps already
produced by Part 3. It does not fit weights from fixation data and does not
construct the final cross-family saliency model.

All spatial alignment uses FeatureMap's image-coordinate sampling API; maps are
never resized by array shape alone. NaN values are treated as invalid samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .feature_maps import FeatureMap


@dataclass(frozen=True)
class FamilyMapResult:
    """Integrated map plus normalized component maps and provenance metadata."""

    family: str
    primary: FeatureMap
    components: dict[str, FeatureMap]
    metadata: dict[str, object]


def _new_map(name: str, data: np.ndarray, template: FeatureMap, stride: int) -> FeatureMap:
    return FeatureMap(name, np.asarray(data, dtype=np.float32), template.image_width,
                      template.image_height, stride)


def normalize_feature_map(
    feature_map: FeatureMap,
    percentiles: tuple[float, float] = (1.0, 99.0),
    *,
    output_name: str | None = None,
) -> FeatureMap:
    """Robustly scale each leading channel independently to [0, 1].

    Percentiles are computed separately for each channel over finite pixels.
    Invalid values remain NaN. Constant/all-invalid channels become zero/all-NaN
    respectively. This is a scale normalization, not a claim about saliency.
    """
    lo, hi = map(float, percentiles)
    if not (0 <= lo < hi <= 100):
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
    data = feature_map.data.astype(np.float32, copy=True)
    flat = data.reshape((-1,) + data.shape[-2:])
    for channel in flat:
        valid = np.isfinite(channel)
        if not valid.any():
            continue
        low, high = np.percentile(channel[valid], [lo, hi])
        if not np.isfinite(low + high) or high <= low:
            channel[valid] = 0.0
        else:
            channel[valid] = np.clip((channel[valid] - low) / (high - low), 0.0, 1.0)
    return FeatureMap(output_name or f"{feature_map.name}_normalized", data,
                      feature_map.image_width, feature_map.image_height, feature_map.stride)


def align_feature_map(feature_map: FeatureMap, target_stride: int) -> FeatureMap:
    """Align a map to a regular target grid using image-coordinate bilinear sampling."""
    if not isinstance(target_stride, int) or target_stride < 1:
        raise ValueError("target_stride must be a positive integer")
    if feature_map.stride == target_stride:
        return feature_map
    # Match the same block-cell convention used by FeatureMap, including edge cells.
    x0 = np.arange(0, feature_map.image_width, target_stride, dtype=float)
    x1 = np.minimum(x0 + target_stride, feature_map.image_width)
    y0 = np.arange(0, feature_map.image_height, target_stride, dtype=float)
    y1 = np.minimum(y0 + target_stride, feature_map.image_height)
    xs, ys = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    xx, yy = np.meshgrid(xs, ys)
    sampled = feature_map.sample(xx, yy, method="bilinear", out_of_bounds="raise")
    return FeatureMap(f"{feature_map.name}_stride{target_stride}",
                      np.asarray(sampled, dtype=np.float32), feature_map.image_width,
                      feature_map.image_height, target_stride)


def _split_leading_channels(feature_map: FeatureMap, prefix: str) -> dict[str, FeatureMap]:
    """Turn (..., H, W) into named 2-D maps without discarding channels."""
    lead = feature_map.data.shape[:-2]
    if not lead:
        return {prefix: feature_map}
    result: dict[str, FeatureMap] = {}
    for index in np.ndindex(lead):
        suffix = "_".join(str(i) for i in index)
        result[f"{prefix}_{suffix}"] = _new_map(
            f"{prefix}_{suffix}", feature_map.data[index], feature_map, feature_map.stride
        )
    return result


def _positive_negative(feature_map: FeatureMap, name: str) -> dict[str, FeatureMap]:
    values = feature_map.data.astype(np.float32)
    return {
        f"{name}_positive": _new_map(f"{name}_positive", np.maximum(values, 0),
                                      feature_map, feature_map.stride),
        f"{name}_negative": _new_map(f"{name}_negative", np.maximum(-values, 0),
                                      feature_map, feature_map.stride),
    }


def aggregate_feature_channels(
    channels: Mapping[str, FeatureMap],
    *,
    target_stride: int | None = None,
    percentiles: tuple[float, float] = (1.0, 99.0),
    output_name: str = "family_map",
) -> FamilyMapResult:
    """Normalize each component independently, then average valid components.

    Each supplied mapping entry receives exactly one vote regardless of its
    numeric range. NaNs are ignored pixelwise; pixels invalid in every component
    remain NaN. No channel-count-dependent weighting is applied.
    """
    if not channels:
        raise ValueError("channels must contain at least one FeatureMap")
    names = list(channels)
    maps = list(channels.values())
    first = maps[0]
    if any(m.data.ndim != 2 for m in maps):
        raise ValueError("each component must be a single 2-D spatial map; split channels first")
    if any((m.image_width, m.image_height) != (first.image_width, first.image_height)
           for m in maps):
        raise ValueError("all maps must describe the same image dimensions")
    stride = first.stride if target_stride is None else target_stride
    normalized: dict[str, FeatureMap] = {}
    for name, fmap in channels.items():
        aligned = align_feature_map(fmap, stride)
        normalized[name] = normalize_feature_map(
            aligned, percentiles, output_name=f"{name}_normalized"
        )
    arrays = np.stack([normalized[name].data for name in names], axis=0)
    valid = np.isfinite(arrays)
    count = valid.sum(axis=0)
    total = np.where(valid, arrays, 0.0).sum(axis=0)
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    primary = _new_map(output_name, mean, first, stride)
    metadata = {
        "component_names": names,
        "normalization": "per-channel robust percentile scaling",
        "percentiles": tuple(map(float, percentiles)),
        "aggregation": "equal-weight pixelwise mean over valid components",
        "target_stride": stride,
        "source_strides": {name: fmap.stride for name, fmap in channels.items()},
        "component_count": len(channels),
        "invalid_fraction_by_component": {
            name: float(np.mean(~np.isfinite(fmap.data))) for name, fmap in channels.items()
        },
    }
    return FamilyMapResult(output_name, primary, normalized, metadata)


def _required(maps: Mapping[str, FeatureMap], key: str) -> FeatureMap:
    if key not in maps:
        raise KeyError(f"Required feature map '{key}' is missing")
    return maps[key]


def _family_components(family: str, maps: Mapping[str, FeatureMap]) -> dict[str, FeatureMap]:
    """Select interpretable candidate channels for each family.

    Signed signals are split into positive and negative components. Global FFT
    descriptors are intentionally excluded because they have no spatial map.
    """
    if family == "luminance":
        lum = _required(maps, "luminance")
        mean = _required(maps, "local_mean_luminance")
        if mean.data.ndim == 2:
            mean_data = mean.data
        else:
            mean_data = np.nanmean(mean.data, axis=tuple(range(mean.data.ndim - 2)))
        local_mean = _new_map("local_mean_luminance_mean", mean_data, mean, mean.stride)
        # Preserve absolute luminance as a separate diagnostic component.
        return _positive_negative(
            _new_map("luminance_deviation", lum.data - local_mean.data, lum, lum.stride),
            "luminance_deviation")
    if family == "local_contrast":
        return _split_leading_channels(_required(maps, "local_contrast"), "local_contrast")
    if family == "gabor":
        if "gabor_aggregate_energy" in maps:
            return {"gabor_aggregate_energy": maps["gabor_aggregate_energy"]}
        return _split_leading_channels(_required(maps, "gabor_energy"), "gabor_energy")
    if family == "gradients":
        return {"gradient_magnitude": _required(maps, "grad_magnitude")}
    if family == "color":
        result = {"color_chroma": _required(maps, "color_chroma")}
        # color_contrast is stored per sigma as (n_sigmas, H, W).
        # Split it into 2-D components before family aggregation.
        result.update(_split_leading_channels(_required(maps, "color_contrast"),
                                              "color_contrast"))
        for key in ("color_rg", "color_by"):
            if key in maps:
                result.update(_positive_negative(maps[key], key))
        return result
    if family == "center_surround":
        return _split_leading_channels(_required(maps, "dog_abs"), "center_surround_absolute_dog")
    if family == "orientation_contrast":
        return _split_leading_channels(_required(maps, "oc_l1"), "orientation_contrast_l1")
    if family == "local_fft":
        key = "local_fft_band_rms" if "local_fft_band_rms" in maps else "local_fft_band_fraction"
        return _split_leading_channels(_required(maps, key), key)
    raise ValueError(f"Unsupported spatial feature family: {family!r}")


def build_family_map(
    family: str,
    maps: Mapping[str, FeatureMap],
    *,
    target_stride: int | None = None,
    percentiles: tuple[float, float] = (1.0, 99.0),
) -> FamilyMapResult:
    """Build one normalized, equal-component family map from loaded feature maps."""
    components = _family_components(family, maps)
    return aggregate_feature_channels(
        components, target_stride=target_stride, percentiles=percentiles,
        output_name=f"{family}_family_map",
    )
