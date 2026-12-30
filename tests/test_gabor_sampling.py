import numpy as np

from src.image_features.feature_config import GaborConfig
from src.image_features.feature_maps import FeatureMap
from src.image_features.gabor_features import GaborBank
from src.image_features.gabor_selection import CANDIDATES, coverage_table, storage_table


def test_sample_energy_matches_full_resolution_maps():
    lum = np.random.default_rng(0).random((64, 80))
    bank = GaborBank(GaborConfig(n_orientations=4, wavelengths_px=(4.0, 8.0)))
    x, y = np.array([0.0, 10.3, 79.9]), np.array([0.0, 20.7, 63.9])
    full, _ = bank.energy_maps(lum, stride=1)
    expected = FeatureMap("g", full, 80, 64, 1).sample(x, y)
    np.testing.assert_allclose(bank.sample_energy(lum, x, y), expected, rtol=1e-5, atol=1e-7)


def test_twelve_orientations_improve_midpoint_coverage():
    table = coverage_table().groupby("candidate").midpoint_ratio.min()
    assert table["12ori_g0.5"] > 0.5 > table["current_8ori_g0.5"]


def test_storage_grows_with_finer_stride():
    table = storage_table(CANDIDATES["current_8ori_g0.5"],
                          {"a": (8,) * 4, "b": (4,) * 4}).set_index("plan")
    assert table.gb_total["b"] > table.gb_total["a"]
