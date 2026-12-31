# From Pixels to Gaze

A CPU-friendly computational vision research project studying the relationship between spatial image features and human gaze fixation selection, scanpath organization, and fixation duration during free viewing.

## Research question

**To what extent do visual image features influence the spatial selection, sequential organization, and temporal duration of human gaze fixations during free viewing?**

The project is observational: it studies associations and correspondence with human eye-tracking data, not causal effects.

## Final computational design

1. Extract eight spatial feature families independently of gaze data: luminance, local contrast, Gabor energy, gradients, color opponency, center-surround, orientation contrast, and local FFT.
2. Normalize and combine family maps with **equal-weight feature integration**. No fixation classifier or learned feature weights are used in the final pipeline.
3. Generate three **Feature-driven Ranked Virtual Scanpath** variants with prespecified point budgets: feature-only (12 points), center-prior-only (4 points), and combined feature + center prior (16 points). Feature maps prioritize local maxima with NMS and use a ranked dense-map fallback if fewer peaks are available. The unimodal Gaussian center prior uses dense saliency ranking with stronger NMS to select four spatially separated samples rather than incorrectly treating its single maximum as a four-point scanpath.
4. Estimate relative virtual dwell times from image-only saliency strength, peak prominence, local feature complexity, high spatial-frequency energy, and local peak isolation. The default heuristic maps its composite score to 180–500 ms. These are heuristic estimates, not measured or validated human fixation durations.
5. Keep COCO-FreeView human fixation coordinates, order, and observed `T` durations independent as behavioral ground truth for evaluation.

The research evaluator compares all three spatial variants against the same human trials and retains a human–human baseline. The website backend exposes the same three scanpath variants and their corresponding maps. The Gaussian center prior affects spatial selection only; each variant uses the same feature-only dwell-time heuristic, so the center map is not an input to duration estimation. The 12/4/16 point budgets are fixed experimental settings, not counts learned or tuned from COCO-FreeView human fixations. The research evaluator and website call the same scanpath/duration implementation. The website letterboxes uploaded images to 1680×1050 while preserving aspect ratio so pixel-scale feature settings match the research pipeline.

## Repository layout

- `src/image_features/` — feature extraction, feature maps, equal-weight integration, and validation.
- `src/gaze_analysis/` — fixation analysis, scanpath metrics, and the shared virtual scanpath/dwell-time generator.
- `notebooks/01–06` — dataset inspection, gaze behavior, feature extraction/diagnostics/visualization, and the integrated research analysis.
- `scripts/run_integrated_saliency.py` — build equal-weight saliency maps and evaluate fixed image-only maps.
- `scripts/evaluate_virtual_scanpaths.py` — compare feature-only, center-only, and combined virtual paths with human trials and human–human baselines; writes model-variant labels to the metrics tables.
- `backend/` and `frontend/` — interactive image-analysis website.
- `docs/final_research_design.md` — final scientific design and safeguards.

## Setup (Windows CMD)

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r backend\requirements.txt
```

## Research workflow

1. Place the COCO-FreeView fixation JSON at `data/raw/fixations/COCOFreeView_fixations_trainval.json` and the corresponding images in the configured dataset structure.
2. Create/validate the image manifest using the project's data scripts.
3. Run Notebooks 01–05 in order to inspect the dataset, extract the eight feature families, and inspect their maps. Preserve the existing Gabor settings until the open sensitivity decision is resolved.
4. Build equal-weight saliency maps (example pilot):

```cmd
python scripts\run_integrated_saliency.py --fixations data\raw\fixations\COCOFreeView_fixations_trainval.json --max-images 20 --folds 5 --stride 16 --output outputs\integrated_saliency_pilot_v2
```

5. Generate virtual scanpaths and evaluation outputs:

```cmd
python scripts\evaluate_virtual_scanpaths.py
```

6. Run Notebook 06 from top to bottom. It includes paired fixation/control feature effects, feature-duration associations, fixation-order versus saliency-rank analysis, duration-weight sensitivity, per-participant side-by-side human/virtual scanpaths, and image-level scanpath metrics.

For full-data analysis, remove the pilot cap in Notebook 06 only after confirming that all required feature maps are available and storage/runtime are adequate.

## Run the website

In one CMD window:

```cmd
.venv\Scripts\activate
python -m uvicorn backend.app.main:app --reload --port 8000
```

Serve the `frontend/` folder at `http://localhost:5500` (or the configured local frontend origin). Uploads are stored unchanged; analysis uses a separate canonical 1680×1050 aspect-preserving letterboxed copy.

## Important interpretation limits

- A ranked virtual path is not a validated prediction of an individual observer's exact gaze order.
- Virtual dwell times are heuristic image-feature-derived estimates. Human `T` durations are used only as independent evaluation ground truth.
- The default dwell-time weights are explicit assumptions; Notebook 06 includes alternative-weight sensitivity analysis. Do not select weights by optimizing against the human duration data and then report the same data as independent evaluation.
- Fixation/feature associations do not establish causality.
- Treat images and participants as clustered observations; do not treat every fixation event as an independent sample.
- Global FFT descriptors are not spatial maps and are not included in the equal-weight spatial saliency map.
- Gabor defaults remain unchanged; see `docs/gabor_decision.md` (status OPEN).

## Data and generated outputs

The source archive intentionally does not bundle the COCO-FreeView fixation JSON, stimulus image archives, extracted feature caches, or generated saliency maps. Keep these local under the paths documented above; do not commit large or restricted dataset files to the source repository.

## Tests

Run from the project root:

```cmd
python -m pytest -q
```


### Center-prior update (v2)

The primary combined model uses 85% equal-weight image-feature saliency and 15% fixed Gaussian center prior. Evaluation now compares three fixed variants—feature-only, center-only, and combined—against the same human trials, with a human–human baseline. The trial and image-level CSVs include `model_variant`; `virtual_scanpaths_by_variant.json` stores all three generated paths. The center prior is independent of human fixation labels and distinct from the center-surround feature family. Dwell-time estimates use the same feature-only duration field for all three variants; the center prior is not used as a duration cue. The backend and website show the three saliency maps and three corresponding virtual scanpaths. Rebuild pilot maps before evaluation so the NPZ files contain all three map keys.

### Notebook updates — Gaussian center-prior integration

The research notebooks now document and visualize the same three-way spatial ablation used by the evaluation script and website:

- `feature_only`: equal-weight integration of the eight image-derived feature families.
- `center_only`: a fixed Gaussian spatial prior.
- `combined_feature_center`: 85% feature-only saliency + 15% center prior.

The center prior is not a ninth image-feature family. It is applied after equal-weight feature integration and participates in the final saliency map used for virtual spatial peak selection and ranking. In all three scanpath variants, the relative dwell-time heuristic receives the same feature-only map, isolating the center-prior effect to spatial selection. The notebooks use no fixation data to construct feature maps or tune the prior weight.

Updated notebooks: `03_image_feature_extraction.ipynb`, `04_feature_diagnostics.ipynb`, `05_feature_visualization.ipynb`, and `06_fixation_vs_control_analysis.ipynb`.


## Azure deployment

For a lean Azure App Service runtime, install `requirements-azure.txt` rather
than the notebook/development dependencies in the research `requirements.txt`.
See [`azure-deploy.md`](azure-deploy.md) for the Linux Python 3.12 / B1 setup,
startup command, persistent storage settings, and operational limitations.
The frontend and API are served from the same App Service origin.
