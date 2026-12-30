# Within-family feature-map integration (initial implementation)

`src/image_features/family_integration.py` builds one candidate spatial map for
each feature family while preserving the normalized component maps and their
provenance. It is deliberately separate from fixation analysis and does not
fit any parameters from human fixation locations.

## Example

```python
from src.image_features.feature_maps import FeatureStore
from src.image_features.family_integration import build_family_map

store = FeatureStore("outputs/image_features", config=config)
image_maps = store.load_maps("000000000089.jpg")

family_results = {
    family: build_family_map(family, image_maps, target_stride=16)
    for family in (
        "luminance", "local_contrast", "gabor", "gradients", "color",
        "center_surround", "orientation_contrast", "local_fft",
    )
}

# Candidate map and its metadata:
gabor_map = family_results["gabor"].primary
gabor_components = family_results["gabor"].components
gabor_metadata = family_results["gabor"].metadata
```

`FeatureStore.load_maps` returns stored and derived maps for available families.
The caller must ensure the required family files exist; missing required maps
raise a clear `KeyError` rather than being silently replaced.

## Integration rules

- Each named component is normalized independently using robust 1st and 99th
  percentiles, clipped to `[0, 1]`. Constant valid components become zero;
  invalid values remain `NaN`.
- Components are aligned with `FeatureMap.sample` in image coordinates, not
  resized by array dimensions. The output grid follows the requested stride.
- Components receive equal weight within a family. At each pixel, the mean is
  computed over valid components only. Pixels invalid in all components remain
  `NaN`.
- Signed luminance deviations and signed RG/BY opponency are split into
  positive and negative maps before aggregation; opposite signs are never
  averaged together.
- Global FFT descriptors are not converted into a spatial map.
- Raw source maps remain untouched in the feature store. The absolute
  luminance map, signed center-surround diagnostics, orientation diagnostics,
  and local-FFT validity maps are not silently treated as additional saliency
  channels by this initial family-map recipe.

## Candidate components by family

| Family | Components used in the initial candidate map |
|---|---|
| Luminance | Positive and negative local luminance deviation from the mean local-mean map |
| Local contrast | Every stored scale/channel separately |
| Gabor | Aggregate Gabor energy (or individual stored energy channels if no derived aggregate is supplied) |
| Gradients | Gradient magnitude |
| Color | Chroma, color contrast, and positive/negative RG and BY opponency |
| Center-surround | Absolute DoG at each configured scale |
| Orientation contrast | `oc_l1` channels, retaining scale/wavelength channels |
| Local FFT | Each local window-size/band RMS channel |

These are transparent starting choices, not empirically established optimal
representations. In particular, raw luminance remains available for separate
diagnostic comparison, and local FFT validity/reliability information is not a
saliency signal.

## Scope and limitations

This module only constructs candidate maps within each family. It does not yet
construct the integrated cross-family map, select data-driven weights, run
ablation, evaluate against fixations, or establish predictive improvement.
Those steps require a separate image-grouped development/evaluation design.
The percentile scaling and equal-component aggregation are provisional and
must be tested for sensitivity on real extracted maps before final analysis.
