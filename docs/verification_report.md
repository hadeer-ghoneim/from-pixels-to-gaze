# Verification status

This project version excludes temporal windows, fixation-duration calculations, and visual-angle conversions. It retains spatial fixation analysis, scanpath order/visualization, pixel-based consecutive-fixation displacement, and exploratory spatial revisit/IOR-related summaries. These analyses use x/y coordinates and fixation ordinal indices only; the raw `T` field is not interpreted.

Scanpath and displacement summaries are descriptive. Spatial revisits are not evidence of an IOR mechanism by themselves. Saccade displacement is in pixels and is not a visual-angle or velocity measurement.

Run the test suite in the project's configured Python environment with `python -m pytest -q`.

## Follow-up verification after runtime bug fixes
- Environment: Python 3.13.5, pytest (current build environment; not the user's Windows environment).
- Full suite: **199 passed** in 21.53 seconds (`python -m pytest -q`).
- Targeted family-integration and saliency-model tests: **22 passed** in 1.97 seconds.
- Added regression coverage for per-sigma `color_contrast` splitting and pre-grouped fixation-density lookup.
- This verifies the test suite, not predictive performance on the full COCO-FreeView dataset. The real dataset and extracted feature maps were not included in this archive.
