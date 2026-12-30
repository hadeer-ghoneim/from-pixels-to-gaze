# Integrated computational saliency model

## Scope

The model asks whether local image-feature representations relate to human
fixation locations during free viewing, and whether they add explanatory or
predictive value beyond spatial-position biases. It does not identify neural
causation or reproduce the full V1 circuit.

## Feature-family maps

Eight spatial families are retained separately: luminance deviation, local
contrast, Gabor energy, gradient magnitude, color opponency, center-surround,
orientation contrast, and local FFT. Channels are robustly normalized within
their family and averaged with equal channel contribution. Signed luminance and
RG/BY opponent signals are split into positive and negative maps before
normalization. Invalid samples remain NaN and are excluded from local means.
Global FFT descriptors are not spatial maps and are not included in the
pixel-wise integration.

## Integrated map

The equal-weight map is the pixel-wise mean of the available normalized family
maps on a common grid. It is an interpretable, non-fitted reference model. The
family maps are also evaluated independently. The target grid is configurable
(8 or 16 pixel stride); feature maps are aligned by image-coordinate sampling,
not by resizing arrays based only on shape.

## Data-driven models and controls

For each image-grouped CV fold, a logistic model is trained using only training
images. Training samples consist of occupied fixation cells and randomly sampled
non-fixated cells from those same images. Models include:

- spatial-only: normalized x, y, and center distance;
- each feature family alone;
- equal-weight integrated saliency map;
- learned feature-only model;
- learned feature-plus-spatial model;
- leave-one-family-out ablations.

No image appears in both training and test sets within a fold. Results are
aggregated at image level, not by treating individual fixations as independent
subjects. AUC uses fixation-occupied grid cells as positives; NSS uses the
same occupied cells; CC and information gain use a smoothed, normalized
fixation-density target. Metrics and smoothing settings are provisional until
verified against the final analysis protocol.

## Outputs

`outputs/integrated_saliency/maps/<image-stem>/saliency_maps.npz` contains each
family map, each component map, and the equal-weight integrated map.
`metadata.json` records the family-map construction settings. The evaluation
folder contains image-level scores, model summaries (including image-level
bootstrap confidence intervals), fold membership, and the evaluation
configuration. Each family and integrated map also receives a PNG preview.

## Known limitations / required debugging

- The source archive does not contain the dataset, extracted feature arrays, or
  image manifest; no real-data scores are claimed here.
- The initial logistic training sampler uses occupied grid cells rather than
  individual fixation events, to avoid allowing dense fixation clusters to
  dominate the training set. Alternative sampling strategies should be tested.
- Random non-fixated cells are a computational contrast set, not a claim that
  observers never looked at those locations.
- Equal-weight integration is a transparent baseline, not an empirically
  optimal combination.
- The data-driven model's negative sampling, class balance, regularization,
  density smoothing, grid stride, and metrics require sensitivity analysis.
- Bootstrap confidence intervals should resample images (and, where feasible,
  participant-image clusters), not individual fixation rows.
- Global FFT descriptors should be reported descriptively or tested in a
  separate image-level analysis; they cannot be directly overlaid as saliency.
