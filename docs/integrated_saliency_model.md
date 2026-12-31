# Integrated V1-Inspired Saliency Model

## Purpose and scope

This is a computational image-feature model inspired by selected ideas from early
visual processing. It is **not** a biological simulation of V1 and does not establish
biological causation.

The model combines spatial feature families extracted in Part 3 and evaluates their
relationship with human fixation locations in COCO-FreeView. Global FFT descriptors
remain available in Part 3 but are excluded from spatial saliency maps because they
do not provide a spatially localized map.

## Spatial feature families

The model can use the following families when they are available consistently across
the evaluated images:

- Luminance
- Local contrast
- Gabor energy
- Gradient magnitude
- Color opponency / color contrast
- Center-surround responses
- Orientation contrast
- Local spatial-frequency energy

Each family map is normalized by the family-integration pipeline. The equal-weight
map gives each available family one vote at each valid cell. The final research and
website pipeline does not fit a fixation classifier or learn feature weights from
human gaze labels. Human fixations are reserved for independent evaluation. The
website aspect-preservingly resizes and letterboxes uploads to 1680×1050 before
feature extraction, matching the research image geometry and pixel-scale filters.

## Evaluation design

Evaluation maps are fixed image-only outputs: center-bias reference, individual family
maps, equal-weight integration, and equal-weight family ablations. Image-grouped folds
organize held-out reporting, but no model weights are fitted. Metrics are computed per
image against independent human fixation ground truth; image-level scores are the
units used for summary and bootstrap resampling.

### Metrics

- **NSS (event-based):** standardize the valid saliency values within an image, sample
  the standardized map at every fixation event, and average those sampled values.
  If multiple fixation events fall in the same grid cell, that cell contributes
  repeatedly. The final analysis still aggregates one NSS score per image.
- **AUC (cell-based):** treat fixation-occupied grid cells as positives and other
  valid grid cells as negatives. This is a grid-cell discrimination measure. It is
  **not** the matched fixation-versus-control ROC-AUC used in Notebook 6.
- **CC:** correlation between the predicted saliency map and the normalized,
  Gaussian-smoothed fixation-density map.
- **Information gain:** information gain in bits per fixation relative to a uniform
  spatial baseline, calculated from the predicted spatial distribution and fixation
  density.

### Confidence intervals and model comparisons

The confidence intervals resample image-level scores. The additional
`paired_model_comparisons.csv` reports fixed-map-minus-center-bias differences for
each metric. The intervals describe variation across sampled images; they do not
include participant-level resampling.

The spatial reference is a fixed Gaussian center prior. Notebook 6 uses
eccentricity-matched controls and paired feature-response differences; its estimates
answer a related but distinct question and are not numerically interchangeable.

## Outputs

The evaluation output directory contains:

- `image_level_scores.csv`: one row per model and held-out image.
- `model_summary.csv`: per-model means, standard deviations, and image-bootstrap CIs.
- `paired_model_comparisons.csv`: paired image-bootstrap fixed-map-minus-center-bias
  differences and 95% intervals.
- `cv_folds.json`: train/test image membership for each fold.
- `evaluation_config.json`: evaluation settings and metric definitions.
- `maps/`: numeric saliency maps, family maps, previews, and per-image metadata
  (written by the runner).

## Interpretation limits

The evaluation is observational. It does not show that a feature family causes
fixation or that the model reproduces the full biological V1 circuit.
The cell-based AUC depends on the selected grid resolution and the definition of
occupied cells. The matched fixation/control analysis in Notebook 6 answers a
related but distinct question and uses its own matching and weighting procedure.

Pilot results based on a small image subset are exploratory only. Scientific claims
require the planned held-out evaluation on an adequately sized image set.


## Explicit Gaussian center prior (v2)

The model now retains three separately inspectable maps: (1) equal-weight image-feature saliency, (2) a fixed two-dimensional Gaussian center prior, and (3) their combined map. The combined map is defined as `0.85 * normalized_feature_map + 0.15 * normalized_center_prior`. The Gaussian is centered on the canonical image center and uses sigma equal to 0.25 of the image half-diagonal. These settings are fixed design parameters, not estimated from COCO-FreeView fixation labels. The website and virtual-scanpath evaluator use the combined map for the primary feature-driven ranked path; the feature-only and center-only maps remain explicit baselines for ablation and interpretation. Center-surround remains a separate image-feature family and is not treated as equivalent to global center bias.

The 0.15 weight is a pre-specified starting setting, not an empirically established optimum. It must be included in sensitivity/ablation reporting; no claim of improved human agreement is made until the updated pilot/full evaluation is run.
