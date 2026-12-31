# From Pixels to Gaze — Final Research Design

## Research question

**To what extent do visual image features influence the spatial selection, sequential organization, and temporal duration of human gaze fixations during free viewing?**

The word *influence* is used as the research motivation. COCO-FreeView is observational, so analyses establish associations and predictive correspondence, not causal effects.

## Image-only computational pipeline

1. Input image.
2. Extract the eight spatial feature families independently of gaze data: luminance, local contrast, Gabor energy, gradients, color opponency, center-surround, orientation contrast, and local FFT.
3. Normalize family maps and combine them using equal-weight integration. No learned fixation weights or fixation classifier is part of the final pipeline.
4. Generate a **Feature-driven Ranked Virtual Scanpath** by ranking local maxima in the integrated map and applying non-maximum suppression (NMS). This is a deterministic image-feature ranking, not a claim to predict a particular human's gaze order.
5. Estimate relative virtual dwell times using a fixed image-only heuristic. The default score combines saliency strength (0.30), peak prominence (0.25), local feature complexity (0.20), spatial-frequency energy (0.15), and local peak isolation (0.10). The score is mapped to 180–500 ms. The composite is normalized across the selected virtual peaks within each image before mapping to duration. These coefficients and bounds are explicit starting assumptions, not values fitted to human fixation durations. Notebook 06 includes a weight-sensitivity analysis; no setting is selected by optimizing against human durations.

## Human ground truth and three research dimensions

COCO-FreeView human fixation coordinates, observed order, and per-fixation `T` durations are kept separate from feature extraction and virtual-path generation. They are used only for evaluation and statistical analysis.

- **Spatial selection:** paired feature-response differences between human fixation locations and same-image, approximately eccentricity-matched control locations; report image-level summaries and image-cluster bootstrap intervals.
- **Sequential organization:** compare each participant's observed scanpath with the deterministic virtual ranked path using DTW, discrete Fréchet, Chamfer, path length, and count metrics. Include human–human reference comparisons. Also measure the within-trial association between human fixation ordinal index and the image-only saliency percentile sampled at each fixation. Chamfer is spatial-set based and does not preserve order.
- **Temporal duration:** compare observed human `T` values with feature-driven virtual duration estimates using distribution summaries, Wasserstein distance, total-duration differences, and image-level median comparisons. Separately calculate within-trial associations between feature responses at human fixation locations and observed `T`. Do not pair human and virtual fixation indices as if they were the same events.

## Visualization requirements

Notebook 06 must show the same original image in two panels for each participant/image pair: human scanpath on the left and feature-driven virtual scanpath on the right. Numbered points and arrows show order. Print human observed durations and virtual estimated durations separately. Also show human-versus-virtual duration distributions, feature-response effect plots, saliency versus human fixation density, and image-level scanpath metric comparisons.

## Scientific safeguards

- Never use human fixation coordinates, order, or durations to extract features, choose virtual path points, tune dwell-time weights, or set virtual durations.
- No object-level COCO annotation analyses, object/background comparisons, or object detectors.
- No visual-angle analysis unless separately justified and explicitly approved.
- Do not interpret observational associations as causal effects.
- Avoid pseudoreplication: retain participant/image structure and use image-level aggregation/bootstrap where image generalization is the target.
- Keep the existing Gabor configuration unchanged until controlled, documented sensitivity tests support a decision. The current Gabor decision record remains OPEN.
- The website and research evaluator must call the same shared virtual scanpath and duration implementation.


## Global center prior extension

A fixed Gaussian spatial prior is now kept separate from the eight image-feature families. The primary combined saliency map uses 85% equal-weight feature saliency and 15% Gaussian center prior (sigma = 0.25 image half-diagonal). Feature-only and center-only maps are retained as baselines. This prior is not learned or tuned using human fixation labels. Center-surround remains a distinct contextual image feature. The prior affects spatial saliency peak ranking and therefore virtual scanpath selection/order; it is not currently added as a dwell-time component.
