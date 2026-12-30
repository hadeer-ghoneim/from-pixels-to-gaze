# Feature definitions, conventions and configuration

All lengths are in full-resolution image pixels (stimuli are 1680 x 1050). Nothing in Part 3 uses gaze data.

## Coordinate convention and sampling

* (x, y): x to the right (column), y downward (row), origin at the image's top-left corner.
  Pixel (row r, col c) covers [c, c+1) x [r, r+1); its center is (c+0.5, r+0.5). Valid range
  0 <= x <= width, 0 <= y <= height. This is the convention of the fixation data; no conversion is needed.
* A map stored with `stride` s holds block averages: cell (i, j) covers rows [i*s, min((i+1)*s, H)) and the
  analogous columns, and its value sits at the cell center. The image width and height are stored in every file.
* `FeatureMap.sample(x, y)`: bilinear interpolation between cell centers (or `method="nearest"`). Within the outer
  half-cell at the border the edge value is held (no extrapolation). Coordinates outside the image or non-finite
  return NaN (`out_of_bounds="nan"`) or raise (`"raise"`); they are never clipped. A NaN neighbor only
  contributes when its interpolation weight is positive.
* `FeatureStore(output_dir, config)`: `load_maps(image)` (stored and derived maps), `sample(image, map_name, x, y)`,
  `available_families(image)`. With `config` given, files made with other parameters raise `StaleFeatureError`.

## Preprocessing

Images are loaded without resizing or EXIF rotation; a size other than the configured 1680 x 1050 is an error.
Luminance = 0.2126 R + 0.7152 G + 0.0722 B on sRGB-encoded values scaled to [0, 1] (Rec. 709 luma weights).
`linearize_srgb=True` linearizes first. Gray images are used as they are; alpha is discarded; 16-bit images are
divided by 65535. Filtering uses `boundary="reflect"` padding by default.

## Original families (unchanged)

| Family | Content |
|---|---|
| `luminance` | luminance and Gaussian local mean luminance (sigma 4, 16 px) |
| `local_contrast` | Gaussian-weighted local standard deviation (sigma 4, 16 px) |
| `gradients` | Sobel gradients / 8: `grad_x`, `grad_y`, `grad_magnitude`; direction = arctan2(gy, gx) (computed from sampled gx, gy) |
| `gabor` | 8 orientations x 4 wavelengths (4, 8, 16, 32 px) quadrature energy; orientation theta is the wave-vector direction from +x toward +y; envelope sigma = 0.562 wavelength; aspect ratio 0.5; kernel half-size ceil(3 sigma / 0.5) |
| `fft` | global descriptors: radial power profile, low/mid/high band power (edges 1/32 and 1/8 cycles per pixel), spectral slope; not a local map |

Gabor defaults are unchanged. Orientation, frequency and aggregate Gabor maps are derived on load from the stored 8 x 4 stack.

## New: `orientation_contrast` (derived from the stored Gabor energy)

For each scale pair (center sigma, surround sigma), on the Gabor storage grid:

* center C_k = normalized Gaussian average of orientation energy E_k;
  surround S_k = normalized annular Gaussian average (weights zero inside radius `inner_radius_factor` x center sigma);
  both kernels are truncated radially at 3 x surround sigma; reflect boundary.
* **Primary** `oc_l1` = 0.5 * sum_k |c_k - s_k| with c = C / sum(C) and s = S / sum(S). Lies in [0, 1], is invariant
  to total energy, and is not graded by angular distance (22.5 and 90 degrees apart can score alike).
* **Secondary** `oc_angle_diff_deg`: axial difference between dominant orientations in [0, 90] degrees. Orientation is
  axial (period 180), so z = sum_k E_k exp(i 2 theta_k); dominant orientation = arg(z) / 2; difference = |arg(z_c conj(z_s))| / 2.
  `oc_coherence_center` / `oc_coherence_surround` = |z| / sum(E) say how meaningful the angle is.
* `oc_energy_contrast` = log(sum C / sum S), kept separate from `oc_l1`.
* NaN where center or surround total energy is below `min_energy_fraction` x the image's median energy.
* Channel 0 pools wavelengths (energy summed before normalizing); channels 1.. are single wavelengths (`per_wavelength=True`,
  l1 and angle only). Per-wavelength values are meaningful only where that wavelength has energy.
* Derived values are computed from float16-rounded stored energy, so results never depend on whether Gabor was computed in the same run.
* Dependency: the file hash includes the Gabor hash, so any Gabor parameter change makes it stale.

Provisional scales: (8, 24) and (16, 48) px.

## New: `center_surround` (luminance)

Per scale pair, with C and S the center and annular-surround weighted means of luminance (same kernels as above, full resolution, FFT convolution):

* `dog_signed` = C - S; `dog_abs` = |C - S| (computed at full resolution before block averaging);
* `cs_contrast_center` = sqrt(center-weighted mean of L^2 - C^2); `cs_contrast_surround` analogously with the surround weights.
* Derived on load: `cs_contrast_diff` = center - surround contrast; `cs_contrast_log_ratio` = log((center + 1e-4) / (surround + 1e-4)) of the block-averaged contrasts.

Provisional scales: (4, 12), (8, 24), (16, 48) px; stride 4.

## New: `local_fft`

Hann-windowed FFT in square windows (32, 64, 128 px) centered on the cell centers of a `hop_px` (16) grid, so every value sits
on a `FeatureMap` cell center. Per window: subtract the mean, multiply by a 2D Hann window, FFT, power = |F|^2 / (window area x sum(window^2)) (powers sum to the windowed variance). Bands in cycles per pixel: low (0, 1/32], mid (1/32, 1/8], high (1/8, 0.5].

* Stored: `local_fft_band_rms` (sqrt of band power, shape window x band), `local_fft_total_rms`, `local_fft_inside_fraction`
  (fraction of the window inside the image; below 1 means mirrored content from reflect padding). Derived on load: `local_fft_band_fraction`.
* **Validity**: a band with fewer than `min_bins_per_band` (8) frequency bins in a window is not estimated: its maps are NaN and
  `band_valid` is 0. Bin counts (low/mid/high): 32 px -> 4/44/746 (low band **invalid**), 64 px -> 12/184/3010, 128 px -> 48/748/12054.
  Invalid values are never stored as zero.

## New: `color` (computational color opponency)

The original RGB image is retained before luminance conversion. The `color` family stores:

- `color_rg`: Red–Green opponent-like signal.
- `color_by`: Blue–Yellow opponent-like signal.
- `color_chroma`: Euclidean magnitude of the two opponent signals.
- `color_contrast_rg`, `color_contrast_by`, and `color_contrast`: Gaussian-weighted local standard deviations at the configured scales.

`ColorConfig.space="cone_opponent"` linearizes sRGB and applies an approximate D65 display-RGB-to-LMS transform with white normalization. `space="lab"` uses CIELAB a* and inverted b*. These are uncalibrated computational transforms: display primaries, monitor calibration, viewing conditions and retinal adaptation are unknown. They must not be described as measured cone or neural responses. Gray images produce zero opponent signals by construction.

Default settings: `space="cone_opponent"`, local contrast sigmas (4, 16) px, stride 4.

## Configuration map (`feature_config.py`)

`PreprocessingConfig`, `LuminanceConfig`, `ContrastConfig`, `GaborConfig`, `GradientConfig`, `FFTConfig`, `StorageConfig`,
`OrientationContrastConfig`, `CenterSurroundConfig`, `LocalFFTConfig`, `ColorConfig`, `DiagnosticsConfig` (strides, sample size, thresholds for recommendations).
`FeatureConfig.family_hash(family)` covers exactly the parameters affecting a family's stored values; changing a section invalidates only that family
(and `orientation_contrast` when Gabor changes).
