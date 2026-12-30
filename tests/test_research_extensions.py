"""Tests for fixation-control sampling and grouped model evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gaze_analysis.visualization import plot_feature_fixation_comparison
from src.gaze_analysis.fixation_models import build_fixation_control_samples, grouped_model_comparison
from src.image_features.feature_config import FeatureConfig, PreprocessingConfig
from src.image_features.feature_extraction_pipeline import run_extraction
from src.image_features.feature_maps import FeatureStore












def _tiny_project(root: Path):
    image_dir = root / "data/raw/stimuli/images"
    image_dir.mkdir(parents=True)
    rows=[]
    for i in range(3):
        yy,xx=np.mgrid[:24,:32]
        rgb=np.stack(((xx+i*3)%32*8, (yy*10)%256, ((xx+yy)*4)%256),axis=-1).astype(np.uint8)
        name=f"i{i}.png"; Image.fromarray(rgb).save(image_dir/name)
        rel=f"data/raw/stimuli/images/{name}"
        rows.append({"image_name":name,"representative_path":rel,"number_of_matches":1,"all_matching_paths":rel})
    proc=root/"data/processed"; proc.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(proc/"image_manifest.csv",index=False)


def test_fixation_control_sampler_matches_image_and_eccentricity(tmp_path):
    _tiny_project(tmp_path)
    config=FeatureConfig(preprocessing=PreprocessingConfig(expected_size=(32,24)))
    out=run_extraction(tmp_path, config, max_images=3, families=("luminance","gradients" )).output_dir
    store=FeatureStore(out,config)
    fix=pd.DataFrame({"trial_id":[1,2,3],"participant":[1,2,1],"image_id":["i0.png","i1.png","i2.png"],
                      "fix_index":[0,0,0],"x":[7.,15.,22.],"y":[8.,12.,17.]})
    samples=build_fixation_control_samples(fix,store,32,24,["luminance","grad_magnitude"],
                                            controls_per_fixation=2,seed=4)
    assert (samples.groupby("source_row")["label"].sum()==1).all()
    assert (samples.groupby("source_row").size()==3).all()
    assert samples.groupby("source_row")["image_id"].nunique().eq(1).all()
    assert np.all(np.abs(samples["center_dist_norm"] - samples.groupby("source_row")["center_dist_norm"].transform("first")) <= 5/np.hypot(16,12)+1e-6)


def test_grouped_models_hold_out_images_and_return_cluster_ci():
    rng=np.random.default_rng(10)
    rows=[]
    for image in range(8):
        for participant in range(3):
            for j in range(8):
                label=j%2
                feature=float(label+rng.normal(0,.25))
                rows.append({"image_id":f"im{image}","participant":participant,"label":label,
                             "x_norm":rng.random(),"y_norm":rng.random(),"center_dist_norm":rng.random(),
                             "local_feature":feature})
    summary,folds=grouped_model_comparison(pd.DataFrame(rows),["local_feature"],n_splits=4,
                                           n_bootstrap=40,random_state=3)
    assert set(summary["model"])=={"spatial_baseline","image_features","combined"}
    assert (folds["n_test_images"]>=1).all()
    import json
    for row in folds.itertuples():
        assert not (set(json.loads(row.train_image_ids)) & set(json.loads(row.test_image_ids)))
    assert summary["roc_auc_ci_low"].notna().all()




def test_feature_fixation_density_comparison_plot(tmp_path):
    _tiny_project(tmp_path)
    config=FeatureConfig(preprocessing=PreprocessingConfig(expected_size=(32,24)))
    out=run_extraction(tmp_path, config, max_images=1, families=("luminance",)).output_dir
    store=FeatureStore(out,config)
    fmap=store.load_maps("i0.png")["luminance"]
    original=np.zeros((24,32,3),dtype=np.float32)
    density=np.zeros((6,8),dtype=float); density[2,3]=1.0
    from matplotlib.figure import Figure
    assert isinstance(plot_feature_fixation_comparison(original,fmap,density,"test"),Figure)
