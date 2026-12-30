# Backend research integration

This backend now calls the existing `src.image_features` research implementation when `/api/analyze` is requested. Keep the original `src/` folder at the project root; do not copy it into `backend/`.

## Install

From the project root, with the existing `.venv` activated:

```powershell
pip install -r requirements.txt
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

The uploaded-image path disables the dataset's fixed 1680x1050 size check so ordinary user images can be processed without resizing. The research algorithms and their default feature parameters are retained. Gabor FFT caching is disabled in the web request to reduce peak memory use.

**Scientific scope:** the integrated output is the project's deterministic equal-weight integration of normalized feature families. It is not a trained neural network, and it does not claim to predict an individual's exact gaze. Human fixation overlays are not shown for arbitrary uploads because there is no verified matching fixation record.
