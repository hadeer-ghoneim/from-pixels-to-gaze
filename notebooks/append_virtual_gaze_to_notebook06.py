"""Append Virtual Gaze & Scanpath Evaluation to local Notebook 06.
Run from the project root: python append_virtual_gaze_to_notebook06.py
Only the local notebook is changed; a .bak backup is created first.
"""
from pathlib import Path
import shutil
import nbformat

NOTEBOOK = Path('notebooks/06_fixation_vs_control_analysis.ipynb')
if not NOTEBOOK.is_file():
    raise FileNotFoundError(f'Run this script from the project root; missing {NOTEBOOK.resolve()}')
nb = nbformat.read(NOTEBOOK, as_version=4)
marker = '## 14. Virtual Gaze & Scanpath Evaluation'
if any(c.cell_type == 'markdown' and marker in c.source for c in nb.cells):
    raise SystemExit('Virtual Gaze section already exists; no changes made.')

cells = [
nbformat.v4.new_markdown_cell("""## 14. Virtual Gaze & Scanpath Evaluation

This independent add-on generates a saliency-driven virtual scanpath for each eligible image and compares it with observed COCO-FreeView human scanpaths.

**Research safeguards**
- The virtual sequence is a computational simulation, not measured eye-tracking data.
- Maps are loaded from the repository's actual `.npz` format: `saliency_maps.npz`, key `integrated_equal_weight`.
- Spatial coordinates only: the current fixation loader does not interpret raw `T` or `length`, so no fixation durations or temporal metrics are invented.
- The 5-second presentation window is recorded as context only; it is not converted into artificial fixation durations.
- Each human trial is compared with the virtual path for the same image. Human-human comparisons provide a reference for observer variability.
- Trial pairs are nested within images; image-level summaries are reported to avoid pseudo-replication.

Default split is `valid`, preserving `train` for development. Report any deliberate change."""),
nbformat.v4.new_markdown_cell('### 14.1 Imports and evaluation settings'),
nbformat.v4.new_code_cell("""from src.gaze_analysis.virtual_gaze_generation import generate_virtual_fixations
from src.gaze_analysis.scanpath_evaluation import evaluate_virtual_against_humans, human_human_baseline, summarize_evaluation
from src.image_features.image_loader import load_manifest, load_image
from IPython.display import display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

VIRTUAL_RESULTS_DIR = ROOT / 'outputs' / 'virtual_gaze_evaluation'
SALIENCY_MAP_ROOT = ROOT / 'outputs' / 'integrated_saliency' / 'maps'
VIRTUAL_EVAL_SPLIT = 'valid'  # 'train', 'valid', or 'all'
VIRTUAL_FIXATION_COUNT = 8
VIRTUAL_MAX_IMAGES = None   # None = all eligible images; use e.g. 12 for a pilot
VIRTUAL_RANDOM_SEED = 2026
PRESENTATION_WINDOW_MS = 5000

print('Saliency map root:', SALIENCY_MAP_ROOT)
print('Map root exists:', SALIENCY_MAP_ROOT.is_dir())
print('Evaluation split:', VIRTUAL_EVAL_SPLIT)
"""),
nbformat.v4.new_markdown_cell('### 14.2 Load NPZ integrated saliency maps and generate virtual paths'),
nbformat.v4.new_code_cell("""def _find_integrated_map(image_id):
    image_key = str(image_id)
    candidates = [
        SALIENCY_MAP_ROOT / image_key / 'saliency_maps.npz',
        SALIENCY_MAP_ROOT / Path(image_key).stem / 'saliency_maps.npz',
    ]
    return next((p for p in candidates if p.is_file()), None)

virtual_human_source = fixations_all.copy()
virtual_human_source['image_id'] = virtual_human_source['image_id'].astype(str)
virtual_human_source['split'] = virtual_human_source['split'].astype(str).str.lower()
virtual_human_source = virtual_human_source[virtual_human_source['in_bounds'].astype(bool)].copy()
if VIRTUAL_EVAL_SPLIT.lower() != 'all':
    virtual_human_source = virtual_human_source[virtual_human_source['split'] == VIRTUAL_EVAL_SPLIT.lower()].copy()

eligible_image_ids = sorted(virtual_human_source['image_id'].unique())
rng = np.random.default_rng(VIRTUAL_RANDOM_SEED)
if VIRTUAL_MAX_IMAGES is not None and len(eligible_image_ids) > VIRTUAL_MAX_IMAGES:
    eligible_image_ids = sorted(rng.choice(eligible_image_ids, size=VIRTUAL_MAX_IMAGES, replace=False).tolist())

virtual_rows, missing_npz_maps, bad_npz_maps = [], [], []
for image_id in eligible_image_ids:
    map_path = _find_integrated_map(image_id)
    if map_path is None:
        missing_npz_maps.append(image_id)
        continue
    try:
        with np.load(map_path, allow_pickle=False) as archive:
            if 'integrated_equal_weight' not in archive.files:
                bad_npz_maps.append((image_id, 'missing key: integrated_equal_weight'))
                continue
            saliency = np.asarray(archive['integrated_equal_weight'], dtype=np.float32)
        points = generate_virtual_fixations(saliency, image_width=IMAGE_WIDTH, image_height=IMAGE_HEIGHT, count=VIRTUAL_FIXATION_COUNT)
        for point in points:
            virtual_rows.append({'image_id': image_id, 'participant': 'virtual_model', 'trial_id': f'virtual::{image_id}', **point})
    except Exception as exc:
        bad_npz_maps.append((image_id, repr(exc)))

virtual_fixations = pd.DataFrame(virtual_rows)
if virtual_fixations.empty:
    raise RuntimeError('No virtual paths generated. Check outputs/integrated_saliency/maps/<IMAGE_ID>/saliency_maps.npz and the integrated_equal_weight key.')
print(f'Eligible images: {len(eligible_image_ids):,}')
print(f'Images with virtual paths: {virtual_fixations.image_id.nunique():,}')
print(f'Missing maps: {len(missing_npz_maps):,}; unreadable/incompatible maps: {len(bad_npz_maps):,}')
"""),
nbformat.v4.new_markdown_cell('### 14.3 Quantitative comparison: virtual-human and human-human'),
nbformat.v4.new_code_cell("""human_for_scanpath = virtual_human_source[virtual_human_source.image_id.isin(virtual_fixations.image_id.unique())].copy()
virtual_vs_human = evaluate_virtual_against_humans(human_for_scanpath, virtual_fixations, width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
human_vs_human = human_human_baseline(human_for_scanpath, width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
scanpath_summary = summarize_evaluation(virtual_vs_human, human_vs_human)
display(scanpath_summary)
print('Virtual-human trial comparisons:', len(virtual_vs_human))
print('Human-human trial pairs:', len(human_vs_human))
print('Images represented:', virtual_vs_human.image_id.nunique() if not virtual_vs_human.empty else 0)
"""),
nbformat.v4.new_markdown_cell('### 14.4 Image-level summaries (avoid pseudo-replication)'),
nbformat.v4.new_code_cell("""distance_metrics = ['dtw_mean_distance', 'discrete_frechet_distance', 'symmetric_chamfer_distance', 'first_fixation_distance', 'last_fixation_distance', 'fixation_count_abs_error']
if not virtual_vs_human.empty:
    virtual_image_summary = virtual_vs_human.groupby('image_id')[distance_metrics].median().reset_index()
    display(virtual_image_summary.describe().T)
else:
    virtual_image_summary = pd.DataFrame(columns=['image_id', *distance_metrics])
    print('No matched virtual-human trials.')
if not human_vs_human.empty:
    human_image_summary = human_vs_human.groupby('image_id')[distance_metrics].median().reset_index()
    display(human_image_summary.describe().T)
else:
    human_image_summary = pd.DataFrame(columns=['image_id', *distance_metrics])
    print('Human-human baseline unavailable: at least two trials per image are required.')
if not virtual_image_summary.empty and not human_image_summary.empty:
    metric = 'dtw_mean_distance'
    plt.figure(figsize=(8, 5))
    plt.boxplot([virtual_image_summary[metric].dropna(), human_image_summary[metric].dropna()], labels=['Virtual vs human', 'Human vs human'])
    plt.ylabel('Mean-cost Euclidean DTW (normalized coordinates)')
    plt.title('Image-level scanpath distance distributions')
    plt.grid(axis='y', alpha=0.25)
    plt.show()
"""),
nbformat.v4.new_markdown_cell('### 14.5 Visual inspection: original image, human scanpath, and virtual scanpath'),
nbformat.v4.new_code_cell("""manifest_path = ROOT / 'data' / 'processed' / 'image_manifest.csv'
virtual_manifest = load_manifest(manifest_path, ROOT).set_index('image_name')

def plot_virtual_human_scanpaths(image_id, participant=None):
    image_id = str(image_id)
    if image_id not in virtual_fixations.image_id.unique():
        raise KeyError(f'No virtual scanpath for image {image_id}')
    human_trials = human_for_scanpath[human_for_scanpath.image_id == image_id]
    if participant is not None:
        human_trials = human_trials[human_trials.participant.astype(str) == str(participant)]
    if human_trials.empty:
        raise ValueError(f'No human trial for image {image_id}')
    trial_id = human_trials.trial_id.iloc[0]
    human_path = human_trials[human_trials.trial_id == trial_id].sort_values('fix_index')
    virtual_path = virtual_fixations[virtual_fixations.image_id == image_id].sort_values('fix_index')
    if image_id not in virtual_manifest.index:
        raise KeyError(f'{image_id} is absent from image_manifest.csv')
    original = load_image(virtual_manifest.loc[image_id, 'resolved_path']).pixels
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(original)
    ax.plot(human_path.x, human_path.y, '-o', color='#006C66', linewidth=2, markersize=5, label=f'Human ({human_path.participant.iloc[0]})')
    ax.plot(virtual_path.x, virtual_path.y, '-o', color='#D98245', linewidth=2, markersize=6, label='Virtual saliency-driven')
    for _, row in human_path.iterrows():
        ax.annotate(str(int(row.fix_index) + 1), (row.x, row.y), color='white', fontsize=8, xytext=(3, 3), textcoords='offset points')
    for _, row in virtual_path.iterrows():
        ax.annotate(str(int(row.fix_index) + 1), (row.x, row.y), color='#D98245', fontsize=8, xytext=(3, -9), textcoords='offset points')
    ax.set_title(f'Human vs virtual scanpath — {image_id}')
    ax.axis('off')
    ax.legend(loc='lower right')
    plt.show()

example_image_id = sorted(virtual_fixations.image_id.unique())[0]
plot_virtual_human_scanpaths(example_image_id)
"""),
nbformat.v4.new_markdown_cell('### 14.6 Save independent virtual-gaze outputs and reporting metadata'),
nbformat.v4.new_code_cell("""VIRTUAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
virtual_fixations.to_csv(VIRTUAL_RESULTS_DIR / 'virtual_fixations.csv', index=False)
human_for_scanpath.to_csv(VIRTUAL_RESULTS_DIR / 'human_fixations_used.csv', index=False)
virtual_vs_human.to_csv(VIRTUAL_RESULTS_DIR / 'virtual_vs_human_metrics.csv', index=False)
human_vs_human.to_csv(VIRTUAL_RESULTS_DIR / 'human_vs_human_baseline.csv', index=False)
scanpath_summary.to_csv(VIRTUAL_RESULTS_DIR / 'evaluation_summary.csv', index=False)
virtual_image_summary.to_csv(VIRTUAL_RESULTS_DIR / 'virtual_vs_human_image_level.csv', index=False)
human_image_summary.to_csv(VIRTUAL_RESULTS_DIR / 'human_vs_human_image_level.csv', index=False)
metadata = {
    'method': 'greedy integrated-saliency peak selection with spatial inhibition of return',
    'interpretation': 'virtual computational scanpath; not measured human gaze',
    'saliency_map_format': 'NPZ', 'saliency_map_key': 'integrated_equal_weight',
    'saliency_map_root': str(SALIENCY_MAP_ROOT),
    'image_presentation_window_ms': PRESENTATION_WINDOW_MS,
    'eye_tracker_sampling_rate_hz': 1000,
    'temporal_metrics': 'not computed: raw T/length are not interpreted; no durations fabricated',
    'split': VIRTUAL_EVAL_SPLIT, 'virtual_fixation_count': VIRTUAL_FIXATION_COUNT,
    'max_images': VIRTUAL_MAX_IMAGES, 'random_seed': VIRTUAL_RANDOM_SEED,
    'n_eligible_images': int(len(eligible_image_ids)),
    'n_images_with_virtual_paths': int(virtual_fixations.image_id.nunique()),
    'n_virtual_human_comparisons': int(len(virtual_vs_human)),
    'n_human_human_comparisons': int(len(human_vs_human)),
    'missing_map_image_ids': missing_npz_maps, 'bad_map_details': bad_npz_maps,
    'metrics': distance_metrics,
    'statistical_unit': 'image-level summaries; trial pairs are nested within images',
}
(VIRTUAL_RESULTS_DIR / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print('Saved virtual-gaze evaluation to:', VIRTUAL_RESULTS_DIR.resolve())
print('Existing Part 4 outputs were not overwritten.')
"""),
nbformat.v4.new_markdown_cell("""### 14.7 Interpretation checklist

- Lower scanpath distances indicate closer spatial agreement; they do not prove that the virtual model reproduces human cognition.
- Compare virtual-human distances with human-human distances to contextualize observer variability.
- DTW here is **mean-cost Euclidean Dynamic Time Warping**, not ScanMatch or MultiMatch.
- Discrete Fréchet preserves path order and geometry; symmetric Chamfer ignores order. Interpret them together.
- The 5,000 ms viewing window and 1,000 Hz tracker sampling rate do not imply 5 ms fixation durations. No temporal comparison is reported.
- Report split, evaluated image count, map coverage, virtual fixation count, and image-level distributions.
- For publication, repeat on a sufficiently large image-disjoint evaluation set and use image-clustered uncertainty estimates."""),
]

backup = NOTEBOOK.with_suffix(NOTEBOOK.suffix + '.bak')
shutil.copy2(NOTEBOOK, backup)
nb.cells.extend(cells)
nbformat.write(nb, NOTEBOOK)
print(f'Appended {len(cells)} cells to {NOTEBOOK}')
print(f'Original notebook backup: {backup}')
