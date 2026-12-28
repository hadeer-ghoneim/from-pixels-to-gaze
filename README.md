# From Pixels to Gaze

### Investigating the Relationship Between Spatial Image Features and Human Visual Fixations

An interpretable, feature-based investigation of how local spatial image properties relate to human visual fixations during free viewing, using the COCO-FreeView dataset.

The project combines image processing, computational models inspired by early visual processing, and behavioral eye-tracking analysis to investigate how spatial image structure relates to human gaze behavior.

---

## Research Question

**Do local spatial image features help explain where people fixate during free viewing, beyond the influence of spatial position and center bias?**

Human visual attention is influenced by multiple factors, including luminance, local contrast, orientation, spatial frequency, and spatial position.

This project investigates whether interpretable local image features provide explanatory information about fixation locations beyond spatial biases, particularly the tendency to initially look near the center of an image.

The central goal is to develop a reproducible analysis pipeline that connects spatial image representations with human fixation behavior while accounting for participant variability, image-level differences, and center bias.

## Project Overview

The project is organized into four connected stages:

| Part | Focus | Development status |
|---|---|---|
| Part 1 | Dataset inspection and coordinate validation | Completed |
| Part 2 | Gaze behavior and spatial distribution analysis | Implemented and executed |
| Part 3 | Spatial image-feature extraction and validation | Core implementation available; contextual extensions under integration |
| Part 4 | Fixation-versus-control analysis and statistical modeling | Planned |

---

## Part 1 — Dataset Inspection and Validation

Establishes a reliable foundation for the fixation and stimulus data.

Implemented components include:

- Dataset loading and structural inspection.
- Participant-, image-, and trial-level checks.
- Coordinate validation and consistency checks.
- Train/validation split inspection.
- Detection of missing, duplicate, and invalid records.
- Image manifest generation and image integrity validation.
- Documentation of coordinate conventions and validation assumptions.

The image manifest resolves fixation image names to their corresponding stimulus paths while preserving multiple matching paths and the original image directory structure.

## Part 2 — Gaze Behavior Analysis

Investigates the spatial and temporal characteristics of human fixation behavior.

Implemented analyses include:

- Fixation preprocessing and sequence handling.
- Spatial fixation distributions.
- Center-bias analysis.
- Participant-level comparisons.
- Fixation displacement analysis.
- Descriptive visualizations and summary statistics.

The analysis distinguishes the initial fixation from subsequent fixations when examining spatial behavior, helping avoid conflating the initial viewing position with later gaze patterns.

### Planned behavioral extensions

Further analyses will investigate:

- Fixation counts at image and participant-image levels.
- Fixation duration distributions.
- Total fixation time per image and participant.
- Between-participant variability.
- Relationships between fixation behavior and image-level properties.

The interpretation of temporal variables will depend on verifying the dataset's time units and field definitions. Missing participant-image observations will remain explicitly missing rather than being treated as zero.

---

## Part 3 — Spatial Image-Feature Extraction

This stage develops an interpretable image-processing pipeline to extract spatial feature maps independently of gaze data.

The feature representations are inspired by properties of early visual processing, including orientation selectivity, spatial-frequency sensitivity, local contrast, and center-surround interactions.

### 3.1 Core feature families

**1. Luminance**

- Global luminance statistics.
- Local Gaussian-weighted luminance maps.
- Spatial variation in image brightness.

**2. Local Contrast**

- Local standard-deviation estimates.
- Multiple spatial scales.
- Local contrast variation across the image.

**3. Gabor Features**

- A multi-orientation Gabor filter bank.
- Multiple spatial wavelengths.
- Quadrature filter responses.
- Local orientation- and spatial-frequency-dependent response energy.

Current baseline configuration:

- 8 orientations.
- Wavelengths: 4, 8, 16, and 32 pixels.
- Bandwidth: 1 octave.
- Aspect ratio: 0.5.
- Feature-map stride: 8 pixels.

These settings provide a consistent baseline for the initial feature representation. Changes to them should be explicit and tracked through configuration and cache validation.

**4. Global Fourier Transform (FFT)**

- Global spatial-frequency descriptors.
- Radial power-spectrum analysis.
- Low-, mid-, and high-frequency energy fractions.
- Spectral slope estimates.

Global FFT descriptors characterize the image as a whole and are distinct from spatially localized feature maps.

**5. Gradient Features**

- Horizontal and vertical image gradients.
- Gradient magnitude.
- Spatial edge-strength information.

### 3.2 Contextual and multi-scale feature extensions

The project is being extended beyond independent local feature measurements to investigate spatial interactions and feature contrast.

**6. Center–Surround Features**

Investigates local image structure by comparing a central region with its surrounding neighborhood.

Planned representations include:

- Gaussian-weighted center responses.
- Annular surround responses.
- Signed center-surround differences.
- Absolute center-surround differences.
- Center-versus-surround local contrast comparisons.

This provides a way to investigate whether a location's visual properties differ from those of its immediate surroundings.

**7. Orientation Contrast**

Investigates local orientation differences between a central region and its surrounding neighborhood.

The planned representation includes:

- Orientation difference measurements.
- Local orientation coherence.
- Center-surround orientation comparisons.
- Orientation-based feature contrast.

This extension is motivated by orientation-sensitive interactions and iso-feature suppression concepts in visual processing.

**8. Local Multi-scale FFT**

Extends frequency analysis from a single global image descriptor to localized spatial-frequency measurements.

Planned representations include:

- Overlapping local image windows.
- Multiple window sizes.
- Local low-, mid-, and high-frequency energy.
- Local frequency-band fractions.
- Window coverage and boundary-validity information.

This allows spatial-frequency properties to be evaluated at different image locations rather than only at the whole-image level.

### 3.3 Feature diagnostics and validation

The feature pipeline includes or is being extended with:

- Configurable feature parameters.
- Per-family feature extraction.
- Feature-map storage and loading.
- Feature-map sampling at arbitrary image coordinates.
- Cached extraction and dependency-aware invalidation.
- Numerical and structural validation.
- Synthetic-data tests.
- Feature visualization and diagnostic notebooks.

Derived feature families must remain consistent with their underlying feature dependencies. For example, Orientation Contrast depends on Gabor representations.

Feature extraction is designed to be resumable so previously computed features can be reused when their configurations remain unchanged.

### Scientific interpretation

Gabor filters and the contextual extensions are computational representations inspired by aspects of early visual processing. They do not constitute a complete biological model of V1.

The project investigates whether these measurable image properties are associated with human fixation locations. It does not directly measure neural activity or establish a causal neural mechanism.

---

## Part 4 — Fixation-versus-Control Analysis

This stage connects the extracted image features to human fixation behavior.

The central analysis asks whether image-feature values at observed fixation locations differ from values at other plausible locations in the same image.

### 4.1 Analysis design

The planned workflow is:

1. Extract image features independently of gaze data.
2. Sample feature values at observed fixation locations.
3. Generate control locations from the same image.
4. Match control locations to fixation locations by eccentricity, reducing differences caused by distance from the image center.
5. Compare feature values between fixation and control locations.
6. Evaluate whether image features provide information beyond spatial position and center bias.

The control-location strategy is intended to make the comparison more meaningful than comparing fixations with randomly selected image pixels.

### 4.2 Model comparisons

The planned interpretable model comparisons include:

- **Spatial baseline:** spatial position and center-bias information.
- **Image-feature model:** local image-feature information.
- **Combined model:** image features together with spatial position and center-bias information.

The image-feature model will evaluate the contribution of relevant feature families, including Gabor, local contrast, orientation contrast, center-surround, and localized spatial-frequency representations.

Global FFT descriptors may also be evaluated as image-level information, while keeping their interpretation distinct from local spatial feature maps.

### 4.3 Evaluation strategy

The evaluation will account for the hierarchical structure of the dataset.

Important considerations include:

- Grouping by image during model evaluation to reduce image leakage.
- Accounting for repeated observations from the same participants.
- Avoiding treating individual fixations as independent participants.
- Comparing models using consistent evaluation splits.
- Reporting uncertainty and appropriate statistical summaries.
- Separating descriptive associations from predictive performance.

The final statistical approach will be determined after the feature extraction and control-sampling stages are validated.

**Important:** These are research analyses and planned model comparisons, not completed findings. The project has not yet established that local image features explain fixation behavior beyond center bias.

---

## Dataset

This project uses **COCO-FreeView**, a free-viewing eye-tracking dataset associated with COCO-Search18 images.

The local fixation file used in the current analysis contains:

| Dataset characteristic | Value |
|---|---:|
| Participant-image trials | 43,048 |
| Fixations | 665,005 |
| Unique images referenced | 4,317 |
| Participants | 10 |
| Image resolution | 1680 × 1050 |

The fixation records are organized by participant and image, with separate training and validation splits.

### Data handling

- Raw dataset files are kept outside version control.
- Image paths are resolved through a generated image manifest.
- Duplicate image basenames are handled explicitly.
- All matching source paths are preserved in the manifest.
- Original image directory structures are retained.
- Missing observations are not silently treated as zero fixations.
- Feature extraction outputs are stored locally and excluded from Git tracking.

The dataset and stimulus images are not redistributed in this repository. Users must obtain them from their original source and comply with the applicable dataset terms.

---

## Repository Structure

```text
from-pixels-to-gaze/
│
├── configs/
│   └── dataset_config.yaml
│
├── data/                         # Local; excluded from Git
│   ├── raw/
│   │   ├── fixations/
│   │   └── stimuli/
│   └── processed/
│       └── image_manifest.csv
│
├── docs/
│   ├── coordinate_validation.md
│   └── dataset_inspection_template.md
│
├── matlab/
│   └── README.md
│
├── notebooks/
│   ├── COCO_FreeView_Fixation_Data_Inspection.ipynb
│   ├── 02_gaze_behavior_analysis.ipynb
│   ├── 03_image_feature_extraction.ipynb
│   ├── 03_feature_visualization.ipynb
│   └── 03_feature_diagnostics.ipynb
│
├── src/
│   ├── data/
│   │
│   ├── gaze_analysis/
│   │   ├── fixation_processing.py
│   │   ├── spatial_distribution.py
│   │   ├── center_bias.py
│   │   ├── sequence_analysis.py
│   │   ├── participant_analysis.py
│   │   ├── displacement_analysis.py
│   │   └── visualization.py
│   │
│   ├── image_features/
│   │   ├── feature_config.py
│   │   ├── image_loader.py
│   │   ├── image_preprocessing.py
│   │   ├── luminance_features.py
│   │   ├── contrast_features.py
│   │   ├── gabor_features.py
│   │   ├── orientation_contrast.py
│   │   ├── fft_features.py
│   │   ├── gradient_features.py
│   │   ├── feature_maps.py
│   │   ├── feature_extraction_pipeline.py
│   │   ├── feature_validation.py
│   │   ├── feature_diagnostics.py
│   │   └── feature_visualization.py
│   │
│   └── utils/
│
├── tests/
│   ├── test_gaze_analysis.py
│   ├── test_image_features.py
│   └── test_contextual_features.py
│
├── create_image_manifest.py
├── validate_images.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

*Note: This is the intended structure for the expanded feature pipeline. File names and modules should be synchronized with the final integrated repository. The `data/` and `outputs/` directories are local and excluded from Git tracking.*

---

## Installation

### Requirements

- Python 3.10 or newer.
- Git.
- COCO-FreeView fixation data and corresponding stimulus images.
- Sufficient disk space for image processing and feature storage.

### Setup

Clone the repository:

```bash
git clone https://github.com/hadeer-ghoneim/from-pixels-to-gaze.git
cd from-pixels-to-gaze
```

Create and activate a virtual environment.

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For development and testing, the project also defines its configuration in `pyproject.toml`.

---

## Running the Project

The notebooks provide the main entry points for exploring the different stages.

Start Jupyter:

```bash
jupyter notebook
```

Open the relevant notebook:

| Notebook | Purpose |
|---|---|
| `COCO_FreeView_Fixation_Data_Inspection.ipynb` | Dataset inspection and validation |
| `02_gaze_behavior_analysis.ipynb` | Fixation and gaze behavior analysis |
| `03_image_feature_extraction.ipynb` | Image-feature extraction |
| `03_feature_visualization.ipynb` | Feature-map visualization |
| `03_feature_diagnostics.ipynb` | Feature diagnostics and contextual-feature validation |

Configure the local dataset and output paths before running the relevant notebook.

### Feature extraction considerations

The extraction pipeline supports per-image caching and resumable processing.

A small-scale test should be performed before processing the full image dataset. Full-resolution extraction can require substantial memory, processing time, and disk space, depending on the selected feature families and configurations.

Real-image diagnostics and visualization are intended to be run separately from synthetic unit tests.

---

## Testing

The test suite covers or is being extended to cover:

- Dataset loading and coordinate validation.
- Dataset inspection.
- Gaze behavior analysis.
- Image preprocessing.
- Luminance, contrast, Gabor, FFT, and gradient features.
- Orientation contrast and center-surround calculations.
- Local multi-scale FFT.
- Feature-map sampling.
- Feature validation and alignment.
- Dependency handling and cache invalidation.
- Pipeline error handling.

The previously validated baseline test suite passed:

```text
112 passed
```

This result refers to the earlier local implementation, before the complete integration of the newer contextual-feature extensions. The expanded implementation requires a fresh combined test run before its test status can be reported as complete.

Synthetic tests do not replace real-image validation or full-resolution performance evaluation.

---

## Scientific Scope and Limitations

This project is an exploratory and interpretable investigation of relationships between spatial image properties and human visual fixation behavior.

Important distinctions:

- Gabor filters are V1-inspired computational features, not a complete biological model of primary visual cortex.
- Center-surround and orientation-contrast representations are simplified computational descriptions of local spatial interactions.
- Behavioral fixation data do not directly measure V1 neural activity.
- Feature associations do not establish neural causation.
- Center bias must be accounted for when interpreting fixation distributions.
- Fixations from the same participant or image should not be treated as independent observations.
- Global image descriptors and local spatial feature maps represent different types of information.
- Control locations should be selected carefully to avoid confounding spatial position with image-feature effects.
- The project does not claim that its selected feature combination is novel; its contribution and relationship to previous research require a focused literature review.

The final conclusions will depend on completed statistical analyses, validated feature extraction, and appropriate evaluation.

---

## Current Development Status

- [x] Dataset inspection and coordinate validation.
- [x] Fixation preprocessing and descriptive gaze analysis.
- [x] Spatial distribution and center-bias analysis.
- [x] Image manifest generation and image integrity validation.
- [x] Core luminance, local contrast, Gabor, FFT, and gradient modules.
- [x] Initial synthetic tests and feature-map validation.
- [x] Initial small-scale feature extraction test.
- [ ] Integration of center-surround, orientation-contrast, and local multi-scale FFT extensions.
- [ ] Complete combined test suite for the expanded feature pipeline.
- [ ] Real-image contextual-feature diagnostics and validation.
- [ ] Full-resolution feature extraction on the real image dataset.
- [ ] Fixation-versus-control feature comparison.
- [ ] Spatial-baseline and combined-model evaluation.
- [ ] Participant-aware statistical analysis.
- [ ] Final interpretation and research report.

---

## Research Direction

The broader motivation is to investigate how interpretable spatial image representations relate to human visual behavior.

Rather than treating visual saliency as a black-box prediction problem, this project examines individual image properties and their local spatial interactions while explicitly accounting for center bias and participant variability.

The project follows a progression from dataset validation, to behavioral analysis, to spatial feature extraction, and finally to controlled statistical comparisons.

**From Pixels to Gaze** aims to provide a reproducible and scientifically cautious framework connecting image processing, computational vision, and human visual attention.

---

## License

License and dataset redistribution terms are to be specified after reviewing the applicable source-dataset conditions.
