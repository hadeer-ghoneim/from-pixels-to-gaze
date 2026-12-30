# Gabor settings: decision record (status: OPEN)

Extraction defaults are unchanged. Existing `gabor` and `orientation_contrast` files remain valid.

## Orientation coverage (kernel theory, wavelength-independent for large kernels)

| Setting | Halfway between channels | One channel away | Filters |
|---|---|---|---|
| 8 orientations, gamma 0.5 (current) | 0.39 | 0.03 | 32 |
| 12 orientations, gamma 0.5 (proposed) | 0.65 | 0.19 | 48 |
| 8 orientations, gamma 0.8 | 0.69 | 0.23 | 32 |

The reported 0.387 is the halfway (midpoint) value, not the adjacent-channel value.
The proposal keeps the filter's selectivity and adds channels, at 1.5x the filtering cost.

## Stride error (indicative only)

NRMSE of one filter (orientation 0) on a synthetic 1/f-noise image, not project data:

| Wavelength | stride 2 | stride 4 | stride 8 |
|---|---|---|---|
| 4 px | 0.16 | 0.45 | 0.75 |
| 8 px | 0.05 | 0.19 | 0.47 |
| 16 px | 0.02 | 0.06 | 0.20 |
| 32 px | 0.00 | 0.02 | 0.07 |

## Proposal

1. Modelling: use `GaborBank.sample_energy` at fixation and control coordinates (no stride error,
   no large storage). Repeated changes to the coordinates require refiltering.
2. Stored maps (visualisation, orientation contrast): keep stride 8 and label them as coarse.
   Orientation contrast uses these maps, so its stride sensitivity must be checked separately
   before it is used in confirmatory results.
3. 8 px periodicity: keep 4 and 8 px but report a sensitivity analysis without them. A likely
   cause is JPEG 8x8 blocking (not established); finer stride or more orientations will not remove it.
   Compare axis-aligned with oblique filters in `periodicity_summary.csv`.

## Before closing

Run `scripts/select_gabor_settings.py` on real images, record the chosen values and reasons here,
and freeze them before looking at gaze-prediction results.
