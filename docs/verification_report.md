# Verification status — final research-design update

## Scope verified in source

- The final map remains an equal-weight integration of the eight spatial feature families.
- The website and research evaluator call the same `generate_feature_driven_scanpath` implementation.
- Virtual scanpaths rank local saliency maxima with non-maximum suppression (NMS).
- Virtual dwell-time estimates use image-only saliency strength, peak prominence, local complexity, highest spatial-frequency energy, and local peak isolation. The default weights are fixed assumptions (0.30, 0.25, 0.20, 0.15, 0.10) and durations are mapped to 180–500 ms.
- Human fixation coordinates, order, and `T` durations are not used to generate virtual paths or dwell estimates; they are independent evaluation ground truth.
- The final pipeline no longer fits a logistic fixation classifier or learns feature weights from human gaze labels.
- Website uploads are aspect-preservingly letterboxed to 1680×1050 before feature extraction, aligning pixel-scale filter settings with the research pipeline.
- Notebook 06 includes direct paired fixation/control feature-response analysis, feature-versus-human-duration associations, human fixation-order versus saliency-rank analysis, dwell-weight sensitivity, scanpath metrics, and per-participant side-by-side visual comparisons.
- Existing Gabor defaults are unchanged; `docs/gabor_decision.md` remains OPEN.

## Automated checks

- Python source compilation: passed.
- Notebook 06: valid nbformat; all code cells parse successfully.
- Full test suite: **226 tests passed** in the build environment (Python 3.13.5 / pytest 9.0.2).

## Not verified in this archive

The uploaded ZIP did not include the COCO-FreeView fixation JSON, stimulus images, extracted feature caches, or integrated saliency outputs. Therefore the real-data evaluator and Notebook 06 could not be run end-to-end here, and no new scientific result values or scanpath comparison images are claimed. Run the documented research workflow on the local dataset to generate those outputs.

The automated tests validate code behavior on unit/synthetic fixtures; they do not establish predictive validity, biological realism, or causal influence.
