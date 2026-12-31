# Backend research integration

This backend now calls the existing `src.image_features` research implementation when `/api/analyze` is requested. Keep the original `src/` folder at the project root; do not copy it into `backend/`.

## Install

From the project root, with the existing `.venv` activated:

```powershell
pip install -r requirements-dev.txt
pip install -r backend/requirements.txt
```

## Run

```powershell
python -m uvicorn backend.app.main:app --reload --port 8000
```

The frontend can continue to run at `http://localhost:5500`.

## What Analyze does

1. Runs the original research `process_image` pipeline for the eight spatial families.
2. Uses the research `build_family_maps` and `build_equal_weight_saliency_map` functions.
3. Saves eight feature-map PNG previews and one integrated saliency PNG in that analysis' local storage folder.
4. Returns those filenames to the existing frontend API.

Before feature extraction, uploaded images are aspect-preservingly resized and center-letterboxed to the research geometry (1680x1050). This keeps the pixel-scale filter parameters consistent with the COCO-FreeView research pipeline without stretching the image. The original upload remains stored unchanged. Gabor FFT caching is disabled in the web request to reduce peak memory use.

**Scientific scope:** the integrated output is the project's deterministic equal-weight integration of normalized feature families. It is not a trained neural network, and it does not claim to predict an individual's exact gaze. Human fixation overlays are not shown for arbitrary uploads because there is no verified matching fixation record.


## Virtual scanpath and duration semantics

The backend uses the shared `generate_feature_driven_scanpath` implementation from
`src/gaze_analysis/virtual_gaze_generation.py`. It ranks local maxima in the
equal-weight saliency map with non-maximum suppression and attaches relative
dwell-time estimates from image-only feature responses. No human fixation labels
or human `T` durations are used to generate the path or estimates. The UI must
label these as virtual ranked fixations and estimated durations, not human gaze
predictions.

If the uploaded original is an exact pixel match to a manifest-listed COCO-FreeView stimulus and a matching free-view trial exists, the backend also renders a recorded-human-fixation overlay. Filename matching alone is never treated as sufficient. Arbitrary or mismatched uploads receive no human ground-truth overlay.
