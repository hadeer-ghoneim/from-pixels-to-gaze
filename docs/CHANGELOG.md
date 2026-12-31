# Changelog

## Final research-design alignment
- Research question now covers spatial fixation selection, sequential scanpath organization, and temporal fixation duration.
- Removed learned fixation classifiers and learned feature weights from the final prediction/evaluation pipeline.
- Retained equal-weight integration of the eight image-feature families.
- Virtual scanpaths now rank saliency local maxima with non-maximum suppression (NMS).
- Virtual dwell times are estimated from image-only saliency, prominence, local complexity, high spatial-frequency energy, and peak isolation; human `T` values are used only as evaluation ground truth.
- Notebook 06 now uses direct paired fixation-versus-matched-control feature-response statistics and adds per-participant side-by-side human/virtual scanpath visualizations.
- Removed visual-angle conversion and foveal/peripheral interpretations.
- Gabor defaults remain unchanged pending the documented controlled sensitivity decision.

## Runtime bug fixes merged from external review
- Fixed color-family integration for the stored `color_contrast` array: its sigma axis is split into independent 2-D maps before aggregation.
- Grouped fixation rows by image once before grouped model evaluation, avoiding repeated full-table filtering during density-map construction.
- Made the integrated runner retain records when the optional `condition` key is absent or null; explicitly non-freeview records remain excluded.
- Removed unused imports from the integrated runner and image-manifest script.
- Added regression tests for the stored multi-sigma color shape and equivalence of grouped versus DataFrame fixation lookup.


## 2026-12-31 — Explicit center-prior integration (v2)

- Added a fixed Gaussian center-prior map, independent of human fixation labels.
- Preserved feature-only and center-only maps and added an explicit combined map (85% feature / 15% center).
- Updated the pilot map builder and virtual-scanpath evaluator to use the combined map for the primary path.
- Updated the website backend and frontend to expose feature-only and center-prior visualizations and describe the combined model accurately.
- Updated Notebook 06 with a feature-only / center-only / combined scanpath spatial ablation and retained the missing dwell-component fallback.
- Added unit tests for center-prior geometry, combination, and weight validation.
- The 15% contribution is a fixed initial design setting, not an empirically optimized parameter; no performance-improvement claim is made before running the updated evaluation.
