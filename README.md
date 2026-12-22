# From Pixels to Gaze

### Investigating the Relationship Between Spatial Image Features and Human Visual Fixations

An interpretable, feature-based investigation of how local spatial image properties relate to human visual fixations during free viewing, using the COCO-FreeView dataset.

---

## Research Question

**Do local spatial image features help explain where people fixate during free viewing, beyond the influence of spatial position and center bias?**

Human visual attention is influenced by several factors, including image structure, contrast, orientation, spatial frequency, and viewing position. This project investigates whether local image features provide useful explanatory information about fixation locations beyond simple spatial biases.

The goal is to build a reproducible analysis pipeline that connects image-level visual features with human fixation behavior.

## Project Overview

The project is organized into three main stages:

| Part | Focus | Status |
|---|---|---|
| Part 1 | Dataset loading, inspection, and coordinate validation | Completed |
| Part 2 | Gaze behavior and spatial distribution analysis | Implemented and executed |
| Part 3 | Image feature extraction and visualization | Code implemented; real-data execution pending |

### Part 1 — Dataset Inspection and Validation

Establishes a reliable foundation for working with fixation data.

- Dataset loading and structural inspection.
- Participant, image, and trial-level checks.
- Coordinate validation and consistency checks.
- Train/validation split inspection.
- Detection of missing, duplicate, and invalid records.
- Documentation of coordinate conventions and validation assumptions.

### Part 2 — Gaze Behavior Analysis

Investigates the spatial and temporal characteristics of human fixations.

Implemented analyses include:

- Fixation preprocessing and sequence handling.
- Spatial fixation distributions.
- Center-bias analysis.
- Participant-level comparisons.
- Fixation displacement analysis.
- Descriptive visualizations and summary statistics.

The analysis distinguishes the initial central fixation from subsequent fixations to avoid conflating the initial viewing position with later gaze behavior.

### Part 3 — Image Feature Extraction

Implements an interpretable image-feature extraction pipeline, using handcrafted visual descriptors.

The planned feature families are:

**1. Luminance**
- Global luminance statistics.
- Local Gaussian-weighted luminance maps.

**2. Local Contrast**
- Local contrast estimates at multiple spatial scales.

**3. Gabor Features**
- A simplified V1-inspired Gabor filter bank.
- Multiple orientations and spatial frequencies.
- Local filter-response energy maps.

These features are an image-processing representation inspired by aspects of early visual processing, not a biological model of V1.

**4. Fourier Transform (FFT)**
- Global spatial-frequency descriptors.
- Radial power-spectrum analysis.
- Low-, mid-, and high-frequency energy fractions.
- Spectral slope estimates.

FFT descriptors are global image-level measurements, not local spatial feature maps.

**5. Gradient Features**
- Horizontal and vertical image gradients.
- Gradient magnitude and orientation-related information.

The extraction pipeline includes configurable parameters, feature-map sampling, validation, caching, and visualization utilities.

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

The dataset and image files are not redistributed in this repository. Users must obtain the data from its original source and comply with the applicable dataset terms.

---

## Planned Research Analysis

The central analysis will investigate whether local image features help distinguish fixation locations from other plausible locations in the same image.

The planned approach includes:

1. Extracting image features independently of gaze data.
2. Sampling feature values at observed fixation locations.
3. Comparing fixation patches with same-image, eccentricity-matched control locations.
4. Evaluating the contribution of image features relative to spatial position.
5. Comparing interpretable baseline models.

The planned model comparisons include:

- A center-bias-only baseline.
- An image-feature baseline using Gabor and FFT-related information.
- A combined feature-plus-center-bias model.

Evaluation will account for image grouping to reduce leakage between training and testing data.

**Important:** These are planned research analyses, not completed findings. The project does not yet establish that the selected features explain fixation behavior beyond center bias.

---

## Repository Structure

```text
from-pixels-to-gaze/
│
├── configs/
│   └── dataset_config.yaml
│
├── data/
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
│   └── 03_feature_visualization.ipynb
│
├── src/
│   ├── data/
│   ├── gaze_analysis/
│   ├── image_features/
│   └── utils/
│
├── tests/
│
├── create_image_manifest.py
├── validate_images.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

*Note: The `data/` directory is local and excluded from Git tracking. Its structure is shown for documentation purposes.*

---

## Installation

### Requirements

- Python 3.10 or newer.
- Git.
- The COCO-FreeView fixation data and corresponding stimulus images.
- Sufficient disk space for image processing and feature storage.

### Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/from-pixels-to-gaze.git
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

1. Start Jupyter:

```bash
jupyter notebook
```

2. Open the relevant notebook:

- `COCO_FreeView_Fixation_Data_Inspection.ipynb` — dataset inspection.
- `02_gaze_behavior_analysis.ipynb` — fixation and gaze behavior analysis.
- `03_image_feature_extraction.ipynb` — image feature extraction.
- `03_feature_visualization.ipynb` — feature-map visualization.

3. Configure the local dataset paths before running the relevant pipeline.

The image-feature extraction stage is designed to support cached, per-image feature outputs so that completed work can be reused rather than recomputed unnecessarily.

---

## Testing

The repository includes tests for:

- Dataset loading and coordinate validation.
- Dataset inspection.
- Gaze behavior analysis.
- Image preprocessing and feature extraction.
- Gabor and FFT feature behavior.
- Feature-map sampling and validation.
- Pipeline caching and error handling.

The Part 1 and Part 2 test suites previously passed:

```text
73 passed in 14.42s
```

The image-feature implementation also includes synthetic-data tests. Full-resolution execution, real-image validation, and production-scale resource requirements remain to be evaluated.

---

## Scientific Scope and Limitations

This project is an exploratory and interpretable analysis of relationships between image properties and human visual fixations.

Several distinctions are important:

- Gabor filters are V1-inspired computational features, not a complete biological model of primary visual cortex.
- Feature associations do not establish neural causation.
- Center bias must be accounted for when interpreting fixation distributions.
- Fixations from the same participant or image should not be treated as independent observations.
- Global image descriptors and local spatial feature maps represent different types of information.
- The project does not claim that the selected feature combination is novel; its contribution and relationship to prior work require a focused literature review.

The final conclusions will depend on the completed statistical analysis and appropriate evaluation.

---

## Current Development Status

- [x] Dataset inspection and coordinate validation.
- [x] Fixation data preprocessing and descriptive gaze analysis.
- [x] Spatial distribution and center-bias analysis.
- [x] Image manifest generation and image integrity validation.
- [x] Implementation of luminance, contrast, Gabor, FFT, and gradient feature modules.
- [x] Synthetic unit-test coverage for the image-feature pipeline.
- [ ] Full-resolution feature extraction on the real image dataset.
- [ ] Real-data feature validation and visualization.
- [ ] Fixation-versus-control feature comparison.
- [ ] Statistical evaluation and grouped model comparison.
- [ ] Final interpretation and research report.

---

## Research Direction

The broader motivation is to understand how interpretable spatial image representations relate to human visual behavior.

Rather than treating saliency as a black-box prediction problem, this project aims to investigate individual visual properties and their explanatory contribution while explicitly accounting for spatial biases.

**From Pixels to Gaze** is being developed as a reproducible, modular research project that connects image processing, computational vision, and human visual attention.

---

## License

License and dataset redistribution terms are to be specified after reviewing the applicable source-dataset conditions.