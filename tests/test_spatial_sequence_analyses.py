from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gaze_analysis.sequence_analysis import scanpath_summary, fixation_order_summary
from src.gaze_analysis.displacement_analysis import compute_displacements, saccade_summary
from src.gaze_analysis.ior_analysis import revisit_events, revisit_summary

@pytest.fixture
def fixations():
    return pd.DataFrame({
        "trial_id": [1,1,1,1,2,2], "participant": [1,1,1,1,2,2],
        "image_id": ["a"]*4+["b"]*2, "split": ["train"]*6,
        "fix_index": [0,1,2,3,0,1],
        "x": [10.,80.,12.,11.,20.,40.], "y": [10.,80.,11.,12.,20.,30.],
    })

def test_scanpath_summary_is_spatial_and_ordered(fixations):
    out=scanpath_summary(fixations).set_index("trial_id")
    assert out.loc[1,"n_saccade_steps"] == 3
    assert out.loc[1,"path_length_px"] == pytest.approx(np.hypot(70,70)+np.hypot(-68,-69)+np.hypot(-1,1))
    assert out.loc[1,"first_x"] == 10 and out.loc[1,"last_x"] == 11
    assert "t" not in out.columns

def test_displacements_and_saccade_summary(fixations):
    d=compute_displacements(fixations)
    assert len(d)==4
    assert d.iloc[0]["saccade_amplitude_px"] == pytest.approx(np.hypot(70,70))
    summary=saccade_summary(d).iloc[0]
    assert summary["n_saccades"] == 4
    assert summary["total_path_px"] > 0

def test_ior_revisit_is_spatial_and_sequence_based(fixations):
    events=revisit_events(fixations,radius_px=5,min_intervening_fixations=1,max_intervening_fixations=2)
    assert ((events.trial_id==1)&(events.returned_from_index==0)&(events.returned_to_index==2)).any()
    trials=pd.DataFrame({"trial_id":[1,2],"participant":[1,2],"image_id":["a","b"],"split":["train","train"],"n_fixations":[4,2]})
    summary=revisit_summary(events,trials).set_index("trial_id")
    assert summary.loc[1,"n_revisits"] >= 1
    assert summary.loc[2,"n_revisits"] == 0

def test_ior_rejects_invalid_parameters(fixations):
    with pytest.raises(ValueError):
        revisit_events(fixations,radius_px=0)


def test_revisit_summary_denominator_follows_min_intervening():
    """Regression: eligible positions were hard-coded as n - 2 regardless of the configured minimum."""
    trials = pd.DataFrame({"trial_id": [1], "participant": [1], "image_id": ["a"],
                           "split": ["train"], "n_fixations": [6]})
    empty = revisit_events(pd.DataFrame({"trial_id": [], "participant": [], "image_id": [],
                                         "fix_index": [], "x": [], "y": []}))
    for min_gap, expected in ((1, 4), (2, 3), (3, 2), (6, 0)):
        out = revisit_summary(empty, trials, min_intervening_fixations=min_gap)
        assert out["eligible_return_positions"].iloc[0] == expected
    with pytest.raises(ValueError):
        revisit_summary(empty, trials, min_intervening_fixations=0)


def test_pipeline_ignores_out_of_bounds_fixations_in_spatial_statistics(tmp_path):
    """Regression: one off-screen fixation inflated saccade amplitude, path length and center distance."""
    from src.gaze_analysis.gaze_analysis_pipeline import GazeAnalysisConfig, run_gaze_analysis

    records = [{"name": "a.jpg", "subject": 1, "split": "train",
                "X": [800, 820, 5000, 840, 860], "Y": [500, 510, 500, 520, 530]}]
    loader = lambda _path: records
    cfg = GazeAnalysisConfig(output_dir=tmp_path, save_outputs=False, save_figures=False)
    results = run_gaze_analysis("unused", cfg, loader=loader)

    # The raw table still carries the off-screen sample, flagged but unchanged.
    assert results.fixations["x"].max() == 5000
    assert results.fixations["in_bounds"].tolist() == [True, True, False, True, True]

    summary = results.tables["all__saccade_summary"].iloc[0]
    assert summary["n_saccades"] == 2                       # only the two on-screen pairs
    assert summary["mean_amplitude_px"] < 30                # ~22 px, not ~2000 px
    path = results.tables["all__scanpath_summary"].iloc[0]
    assert path["n_valid_fixations"] == 4 and path["n_fixations"] == 5
    assert path["path_length_px"] < 100
    assert results.tables["all__center_distance_summary"].set_index("measure").loc[
        "center_dist_norm", "max"] < 1.0
