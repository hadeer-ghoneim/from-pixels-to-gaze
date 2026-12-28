# From Pixels to Gaze

### Investigating the Neural and Computational Foundations of Spatial Visual Attention

An interdisciplinary research project investigating how spatial image properties relate to human visual fixations, drawing inspiration from computational neuroscience, early visual processing, and the neural mechanisms of visual attention.

The project uses the COCO-FreeView eye-tracking dataset to examine whether interpretable image features, inspired by visual processing in the brain, help explain where people look during free viewing.

---

## Research Motivation

Human vision is not simply a passive process of receiving pixels from the environment. Visual information is processed through a hierarchy of neural mechanisms, beginning with early visual pathways and continuing through cortical regions involved in visual perception and attention.

The **primary visual cortex (V1)** plays an important role in the early cortical processing of visual information. Neurons in V1 exhibit selectivity for visual properties such as:

- **Orientation:** sensitivity to edges and patterns with particular orientations.
- **Spatial frequency:** sensitivity to visual patterns at different scales of detail.
- **Local contrast:** responses influenced by differences in luminance and contrast across neighboring regions.
- **Receptive fields:** spatially localized regions of the visual field that influence neuronal responses.
- **Center–surround interactions:** contextual influences in which responses to a central region can be modulated by surrounding visual information.

Beyond these properties, neural interactions within early visual cortex have been proposed to contribute to visual saliency and attentional selection. Concepts such as orientation-dependent surround suppression and iso-feature suppression provide important motivation for investigating how local visual structure and its surrounding context may influence the prominence of a location.

These ideas motivate the computational feature representations developed in this project.

## Research Question

**Do local spatial image features help explain where people fixate during free viewing, beyond the influence of spatial position and center bias?**

More specifically, the project investigates whether local image properties inspired by early visual processing, including orientation, spatial frequency, contrast, and center–surround interactions, provide explanatory information about human fixation locations.

The broader motivation is to explore the relationship between:

1. Spatial properties of visual stimuli.
2. Computational representations inspired by early visual cortical processing.
3. Human visual attention and observable fixation behavior.

The project does not assume that V1 features alone determine eye movements. Instead, it examines whether these representations are informative when considered alongside spatial biases and other factors influencing visual attention.

---

## Neuroscience Background

### 1. Early Visual Processing and V1

Visual information reaches the visual cortex through pathways originating in the retina and passing through the lateral geniculate nucleus (LGN).

The primary visual cortex (V1), located in the occipital lobe, performs important early cortical computations involved in analyzing visual structure.

Classical receptive-field properties of V1 neurons include selectivity for orientation and spatial frequency. Simple and complex cells are commonly used to describe different response properties in early visual processing:

- **Simple cells:** often exhibit spatially organized excitatory and inhibitory subregions and are sensitive to the position and orientation of visual patterns.
- **Complex cells:** often show greater tolerance to the precise spatial position of a stimulus while retaining orientation selectivity.

These physiological observations have inspired computational models such as Gabor filter banks, which approximate certain aspects of orientation- and spatial-frequency-selective responses.

### 2. Local Context and Surround Interactions

Neural responses in early visual cortex are influenced not only by stimuli within a neuron's classical receptive field, but also by contextual information from surrounding regions.

Center–surround organization is well established in the retina and LGN, while contextual modulation in V1 can extend beyond the classical receptive field.

One relevant concept is **iso-feature suppression**, in which surrounding stimuli sharing similar features with a central stimulus can influence its response. Orientation-dependent interactions are particularly relevant to this project because they suggest that the visual significance of a location may depend on how its orientation structure differs from the surrounding context.

The project therefore extends beyond measuring isolated local features to investigating contextual feature differences.

### 3. V1 and Visual Saliency

Visual saliency refers to the relative prominence of locations in a visual scene. It is relevant to theories of attentional selection and visual exploration.

A number of computational and theoretical approaches have proposed connections between early visual cortical processing and the emergence of saliency representations.

In particular, V1-based accounts of visual saliency motivate investigating whether local feature responses and contextual interactions can contribute to explaining the spatial distribution of visual attention.

This project uses these neuroscience perspectives as theoretical motivation. It does not assume that a computational saliency representation is identical to a biological neural saliency map, nor that fixation locations directly reveal neuronal activity.

---

## Project Overview

The project is organized into four connected stages:

| Part | Focus | Development status |
|---|---|---|
| Part 1 | Dataset inspection and coordinate validation | Completed |
| Part 2 | Gaze behavior and spatial distribution analysis | Implemented and executed |
| Part 3 | V1-inspired spatial image-feature extraction | Core implementation available; contextual extensions under integration |
| Part 4 | Fixation-versus-control analysis and statistical modeling | Planned |

### The Scientific Connection Between Project Stages

The four stages are designed as parts of one connected research process, progressing from the biological motivation to computational representations and finally to observable human behavior.

- **Part 1 — Dataset Inspection:** Establishes the reliability of the visual stimuli and behavioral measurements. This is essential because the project investigates relationships between image properties and human visual behavior.

- **Part 2 — Gaze Behavior Analysis:** Characterizes how people explore visual scenes through eye movements and fixations. It examines spatial distributions and center bias, providing the behavioral context needed to interpret the contribution of image features.

- **Part 3 — V1-Inspired Feature Extraction:** Translates selected principles of early visual processing into computational image representations. These include luminance, contrast, orientation selectivity, spatial-frequency sensitivity, receptive-field-inspired center–surround interactions, and contextual orientation differences.

- **Part 4 — Fixation-versus-Control Analysis:** Connects the computational representations to human behavior by testing whether the extracted features are associated with fixation locations beyond spatial position and center bias.

Together, these stages establish a progression from:

**Visual neuroscience concepts → Computational representations → Human gaze behavior → Statistical evaluation**

The purpose is not to reproduce the entire neural visual system, but to investigate whether selected properties of early visual processing provide useful explanatory representations of human visual attention.

---

## Part 1 — Dataset Inspection and Validation

Establishes a reliable foundation for the fixation and stimulus data.

- Dataset loading and structural inspection.
- Participant-, image-, and trial-level checks.
- Coordinate validation and consistency checks.
- Train/validation split inspection.
- Detection of missing, duplicate, and invalid records.
- Image manifest generation and image integrity validation.
- Documentation of coordinate conventions and validation assumptions.

The image manifest resolves fixation image names to their corresponding stimulus paths while preserving multiple matching paths and the original image directory structure.

### Neuroscience and Research Relevance

This stage does not directly model a neural mechanism. Instead, it establishes the reliability of the behavioral and visual measurements needed to investigate neuroscience-inspired hypotheses.

Accurate image coordinates and fixation locations are essential because the later analysis depends on comparing local image properties with the actual locations at which participants looked.

---

## Part 2 — Gaze Behavior Analysis

Investigates the spatial and temporal characteristics of human fixation behavior.

Implemented analyses include:

- Fixation preprocessing and sequence handling.
- Spatial fixation distributions.
- Center-bias analysis.
- Participant-level comparisons.
- Fixation displacement analysis.
- Descriptive visualizations and summary statistics.

The analysis distinguishes the initial fixation from subsequent fixations when examining spatial behavior.

### Neuroscience Connection: Visual Attention and Oculomotor Behavior

Visual attention involves interactions between multiple neural systems rather than V1 alone.

Early visual areas contribute information about the visual scene, while broader attentional and oculomotor networks participate in selecting locations and controlling eye movements.

Eye fixations provide an observable behavioral measure of visual exploration. However, they are not direct measurements of V1 neuronal activity.

Center bias is particularly important because fixation locations can be influenced by spatial viewing tendencies independently of local image properties.

Understanding these behavioral patterns provides the necessary context for evaluating whether V1-inspired image features contribute additional explanatory information.

### Planned Behavioral Extensions

- Fixation count distributions.
- Fixation duration analysis.
- Total fixation time per image and participant.
- Between-participant variability.
- Relationships between fixation behavior and image-level properties.

Temporal interpretations will depend on verifying the dataset's time units and field definitions.

---

## Part 3 — V1-Inspired Spatial Image-Feature Extraction

This stage translates selected principles of early visual processing into interpretable computational image representations.

The primary visual cortex (V1) contains neurons with receptive fields that respond selectively to visual properties such as orientation and spatial frequency. Their responses are also influenced by local contrast and contextual information from surrounding regions.

The feature families in this project are designed to represent selected aspects of these properties computationally. Each feature family addresses a different aspect of visual information, and together they provide a multi-level representation of image structure.

The objective is not to simulate the entire visual cortex or reproduce individual neuronal responses, but to construct measurable image features motivated by known properties of early visual processing.

### 3.1 Luminance

**Neuroscience connection: Early visual encoding of light intensity**

Visual processing begins with the encoding of light by photoreceptors in the retina. Retinal and LGN pathways transform luminance information before it reaches V1, where neurons respond to spatial patterns of light and dark.

Luminance therefore represents a fundamental property of the visual input reaching the early visual system.

**Computational implementation:**

- Global luminance statistics.
- Local Gaussian-weighted luminance maps.
- Spatial variation in image brightness.

**Research relevance:**

Provides information about the brightness structure of the image and the local luminance context in which other visual features are processed.

### 3.2 Local Contrast

**Neuroscience connection: Contrast sensitivity and receptive-field responses**

The visual system is sensitive not only to absolute luminance, but also to differences in luminance across space.

Retinal and LGN center–surround organization contributes to contrast encoding, while V1 neurons exhibit contrast-dependent response properties within their receptive fields.

Local contrast is therefore relevant to understanding how visual structure varies across different image regions.

**Computational implementation:**

- Local standard-deviation estimates.
- Multiple spatial scales.
- Local contrast variation across the image.

**Research relevance:**

Measures the amount of local luminance variation and helps distinguish relatively uniform regions from regions containing stronger visual structure.

### 3.3 Gabor Filter Bank: Orientation and Spatial-Frequency Selectivity

**Neuroscience connection: V1 orientation-selective neurons and simple/complex cell response properties**

A major characteristic of V1 is the presence of neurons selective for the orientation of visual patterns and their spatial-frequency content.

Simple cells often have spatially organized excitatory and inhibitory subregions, making their responses sensitive to the orientation and position of visual patterns.

Complex cells exhibit orientation selectivity while showing greater tolerance to the precise spatial position of a stimulus.

These physiological properties have inspired computational models based on Gabor filters and quadrature energy representations.

**Computational implementation:**

The project uses a quadrature Gabor filter bank to extract local response energy across multiple orientations and spatial wavelengths.

The current baseline configuration includes:

- 8 orientations.
- Wavelengths: 4, 8, 16, and 32 pixels.
- Bandwidth: 1 octave.
- Aspect ratio: 0.5.
- Feature-map stride: 8 pixels.

**Research relevance:**

Provides a computational representation of local orientation and spatial-frequency information, allowing the project to investigate whether these properties are associated with human fixation locations.

These representations are inspired by aspects of simple- and complex-cell response modeling, but they do not reproduce the full physiological behavior of V1 neurons.

### 3.4 Global Fourier Transform (FFT)

**Neuroscience connection: Spatial-frequency representation in early visual processing**

V1 neurons exhibit selectivity for different spatial-frequency ranges, meaning that different neuronal populations respond preferentially to visual patterns with different levels of spatial detail.

Fourier analysis provides a mathematical way to describe the spatial-frequency composition of an image.

Although the FFT is not itself a biological neural mechanism, it provides a useful representation of the frequency content that is relevant to V1 spatial-frequency selectivity.

**Computational implementation:**

- Global spatial-frequency descriptors.
- Radial power-spectrum analysis.
- Low-, mid-, and high-frequency energy fractions.
- Spectral slope estimates.

**Research relevance:**

Characterizes the overall frequency composition of an image, providing global context for the localized spatial-frequency representations.

Global FFT descriptors characterize the image as a whole and are distinct from localized spatial-frequency maps.

### 3.5 Gradient Features

**Neuroscience connection: Edge structure and orientation-sensitive visual responses**

Edges and local changes in luminance provide important information about visual structure.

Changes in image intensity across space contribute to the formation of oriented patterns that can activate orientation-selective neurons in V1.

Gradient measurements therefore provide a computational description of local intensity transitions that contribute to the visual structures processed by early visual pathways.

**Computational implementation:**

- Horizontal and vertical image gradients.
- Gradient magnitude.
- Spatial edge-strength information.

**Research relevance:**

Measures the strength and direction of local intensity transitions, complementing Gabor-based orientation and spatial-frequency representations.

### 3.6 Center–Surround Interactions

**Neuroscience connection: Receptive-field organization and contextual modulation**

Visual neurons are influenced by information within their receptive fields, and their responses can also be modulated by stimuli in surrounding regions.

Center–surround organization is well established in the retina and LGN. In V1, contextual influences extend beyond the classical receptive field through mechanisms such as surround modulation and normalization.

This provides the biological motivation for investigating how the visual properties of a central region differ from those of its surrounding neighborhood.

**Computational implementation:**

Planned representations include:

- Gaussian-weighted center responses.
- Annular surround responses.
- Signed center–surround differences.
- Absolute center–surround differences.
- Center-versus-surround local contrast comparisons.

**Research relevance:**

Investigates whether the local visual properties of a location become more informative when considered relative to the surrounding image, rather than measured in isolation.

### 3.7 Orientation Contrast and Contextual Modulation

**Neuroscience connection: Orientation tuning, surround suppression, and iso-orientation suppression**

V1 neurons are selective for stimulus orientation, but their responses are also influenced by the orientation structure of surrounding regions.

Contextual modulation can include surround suppression, in which surrounding visual stimulation reduces the response to a central stimulus under certain conditions.

One relevant phenomenon is iso-orientation suppression, where surrounding stimuli with orientations similar to the central stimulus can influence its response.

These findings motivate investigating whether the orientation structure of a local region differs from that of its neighborhood.

**Computational implementation:**

Planned representations include:

- Local orientation differences.
- Orientation coherence.
- Center–surround orientation comparisons.
- Orientation-based feature contrast.

**Research relevance:**

Examines whether orientation differences between a location and its surrounding context provide information associated with fixation behavior.

The implementation is a simplified computational representation of orientation-related contextual differences, not a direct simulation of neuronal surround suppression.

### 3.8 Local Multi-scale Spatial-Frequency Analysis

**Neuroscience connection: Spatial-frequency selectivity and spatially localized receptive fields**

V1 neurons respond to visual information within spatially localized receptive fields and exhibit selectivity for different spatial-frequency ranges.

This suggests that frequency information should be considered not only at the level of the whole image, but also across different local regions and spatial scales.

**Computational implementation:**

Planned representations include:

- Overlapping local image windows.
- Multiple window sizes.
- Local low-, mid-, and high-frequency energy.
- Local frequency-band fractions.
- Window coverage and boundary-validity information.

**Research relevance:**

Investigates how spatial-frequency content varies across image locations and whether these local variations are associated with human fixation behavior.

Unlike global FFT descriptors, local FFT features retain spatial information about where different frequency components occur.

### 3.9 Feature Diagnostics and Validation

**Neuroscience connection: Ensuring meaningful computational representations**

The purpose of validation is to ensure that the computational representations behave consistently with their mathematical definitions and intended visual properties.

Although synthetic and numerical validation cannot establish biological equivalence to V1 neurons, it helps establish that the implemented feature maps reliably represent the selected image properties.

The feature pipeline includes or is being extended with:

- Configurable feature parameters.
- Per-family feature extraction.
- Feature-map storage and loading.
- Feature-map sampling at image coordinates.
- Cached extraction and dependency-aware invalidation.
- Numerical and structural validation.
- Synthetic-data tests.
- Feature visualization and diagnostic notebooks.

Derived features must remain consistent with their underlying dependencies. For example, Orientation Contrast depends on Gabor representations.

---

## Part 4 — Connecting V1-Inspired Features to Human Fixations

The final research stage investigates whether the extracted spatial features are associated with human fixation locations.

### From V1-Inspired Representations to Observable Gaze Behavior

The computational features developed in Part 3 represent selected properties of early visual processing. However, human fixation behavior is not determined by V1 alone.

Visual attention and eye movements emerge from interactions between multiple neural systems and cognitive influences, including bottom-up visual information, top-down goals, spatial biases, and oculomotor mechanisms.

Therefore, this project treats V1-inspired feature maps as computational descriptions of visual input rather than direct measurements of neural activity.

The fixation-versus-control analysis investigates whether these image representations are associated with observed gaze locations, while accounting for spatial position and center bias.

This provides a behavioral test of the explanatory relevance of early-vision-inspired image features without claiming a direct causal relationship between V1 neuronal activity and eye movements.

### 4.1 Fixation-versus-Control Comparison

The planned approach includes:

1. Extracting image features independently of gaze data.
2. Sampling feature values at observed fixation locations.
3. Generating control locations from the same image.
4. Matching control locations to fixation locations by eccentricity.
5. Comparing local feature values between fixation and control locations.
6. Evaluating whether image features provide information beyond spatial position and center bias.

This design helps distinguish local image-feature associations from simple spatial biases.

### 4.2 Model Comparisons

The planned interpretable models include:

- **Spatial baseline:** spatial position and center-bias information.
- **Image-feature model:** local visual feature information.
- **Combined model:** image features together with spatial position and center-bias information.

The image-feature representations will include relevant Gabor, contrast, orientation-contrast, center–surround, and local spatial-frequency measurements.

### 4.3 Evaluation Strategy

- Grouped evaluation by image to reduce image leakage.
- Participant-aware statistical analysis.
- Appropriate treatment of repeated observations.
- Consistent model comparisons.
- Uncertainty estimation and statistical reporting.

The aim is to determine whether V1-inspired image representations provide additional explanatory information about fixation locations beyond spatial biases.

This remains an empirical research question, not an assumed result.

---

## Dataset

This project uses **COCO-FreeView**, a free-viewing eye-tracking dataset associated with COCO-Search18 images.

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

*Note: The structure represents the intended expanded project. File names should be synchronized with the final integrated repository. The `data/` and `outputs/` directories are local and excluded from Git tracking.*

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

- `COCO_FreeView_Fixation_Data_Inspection.ipynb` — dataset inspection and validation.
- `02_gaze_behavior_analysis.ipynb` — fixation and gaze behavior analysis.
- `03_image_feature_extraction.ipynb` — image-feature extraction.
- `03_feature_visualization.ipynb` — feature-map visualization.
- `03_feature_diagnostics.ipynb` — feature diagnostics and contextual-feature validation.

Configure the local dataset and output paths before running the relevant notebook.

### Feature Extraction Considerations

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

This project connects computational neuroscience concepts, image processing, and human visual behavior.

Several distinctions are essential:

- V1 is a neural structure involved in early cortical visual processing; the project uses selected properties of its processing as computational inspiration.
- Gabor filters approximate certain orientation- and spatial-frequency-selective response properties; they are not complete models of simple or complex V1 neurons.
- Center–surround and orientation-contrast features are simplified computational representations of contextual interactions.
- Center–surround organization is also present in earlier visual pathways, including the retina and LGN; it should not be interpreted as an exclusively V1 mechanism.
- The project does not simulate the full neural circuitry of V1.
- Eye-tracking fixations are behavioral measurements, not direct measurements of neural activity.
- An association between a V1-inspired feature and fixation locations does not establish that V1 activity caused those fixations.
- Visual attention and eye movements involve multiple interacting neural systems and cognitive influences.
- Center bias and participant variability must be considered when interpreting the results.
- Global image descriptors and local spatial feature maps represent different types of information.
- Computational feature similarity to a neural response property does not establish biological equivalence.

The project is therefore best understood as a **V1-inspired computational investigation of the relationship between early visual features and human visual attention**, rather than a direct neural measurement or a complete biological model of visual saliency.

---

## Research Direction

The broader scientific motivation is to investigate how early visual representations and contextual interactions may relate to the allocation of visual attention.

By drawing on concepts from V1 physiology and computational models of early vision, the project aims to move beyond treating images as collections of independent pixels or relying exclusively on black-box saliency predictions.

Instead, it examines interpretable visual properties, their spatial relationships, and their association with human fixation behavior.

The project follows a progression from understanding the visual input, to representing selected properties of early visual processing computationally, to investigating how these representations relate to actual human gaze behavior.

**From Pixels to Gaze** aims to build a reproducible bridge between computational models inspired by early visual neuroscience and measurable human visual behavior.

---

## Scientific References

The following topics provide the theoretical foundation for the neuroscience concepts discussed in this project:

- Hubel and Wiesel — Receptive fields, orientation selectivity, and functional organization of the primary visual cortex.
- Jones and Palmer — An evaluation of the two-dimensional Gabor filter model of simple receptive fields in cat striate cortex.
- Carandini and Heeger — Normalization as a canonical neural computation.
- Allman, Miezin, and McGuinness — Stimulus-specific responses from beyond the classical receptive field.
- Li Zhaoping — A saliency map in primary visual cortex and its implications for visual attention.

These references motivate the computational framework but do not imply that the implemented image features reproduce the full biological mechanisms described in the literature.

---

## License

License and dataset redistribution terms are to be specified after reviewing the applicable source-dataset conditions.
