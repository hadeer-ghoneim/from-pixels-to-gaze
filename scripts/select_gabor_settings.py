"""Write the Gabor decision tables to outputs/gabor_selection/.

Run from the project root:  python scripts/select_gabor_settings.py --images 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.image_features.feature_config import FeatureConfig  # noqa: E402
from src.image_features.gabor_selection import (  # noqa: E402
    CANDIDATES, coverage_table, image_evidence, storage_table,
)
from src.image_features.image_loader import load_image, load_manifest  # noqa: E402
from src.image_features.image_preprocessing import to_luminance  # noqa: E402

STRIDE_PLANS = {
    "uniform_8": (8, 8, 8, 8), "uniform_4": (4, 4, 4, 4),
    "uniform_2": (2, 2, 2, 2), "per_wavelength_2_2_4_8": (2, 2, 4, 8),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    config = FeatureConfig()
    manifest = load_manifest(ROOT / "data/processed/image_manifest.csv", ROOT)
    sample = manifest.sample(n=min(args.images, len(manifest)), random_state=args.seed)
    out = ROOT / "outputs/gabor_selection"
    out.mkdir(parents=True, exist_ok=True)

    coverage_table().to_csv(out / "orientation_coverage.csv", index=False)
    pd.concat([storage_table(c, STRIDE_PLANS).assign(candidate=n) for n, c in CANDIDATES.items()]
              ).to_csv(out / "storage_cost.csv", index=False)

    errors, periodic = [], []
    for row in sample.itertuples():
        image = load_image(row.resolved_path, config.preprocessing.expected_size)
        lum = to_luminance(image.pixels, config.preprocessing.luminance_weights,
                           config.preprocessing.linearize_srgb)
        for name, candidate in CANDIDATES.items():
            e, p = image_evidence(lum, candidate, config.preprocessing.boundary, seed=args.seed)
            errors.append(e.assign(candidate=name, image=row.image_name))
            periodic.append(p.assign(candidate=name, image=row.image_name))
        print("done:", row.image_name)

    errors = pd.concat(errors, ignore_index=True)
    periodic = pd.concat(periodic, ignore_index=True)
    errors.to_csv(out / "stride_error_raw.csv", index=False)
    periodic.to_csv(out / "periodicity_raw.csv", index=False)
    errors.groupby(["candidate", "wavelength_px", "stride"]).nrmse.agg(["median", "max"]).to_csv(
        out / "stride_error_summary.csv")
    periodic.groupby(["candidate", "wavelength_px", "axis_aligned"])[
        ["periodicity_8px", "periodicity_7px_control"]].mean().to_csv(out / "periodicity_summary.csv")


if __name__ == "__main__":
    main()
