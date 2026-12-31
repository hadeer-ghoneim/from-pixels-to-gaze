
import io
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import config
from backend.app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STORAGE_DIR", tmp_path)
    return TestClient(app)


def image_bytes(fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), "gray").save(buffer, fmt)
    return buffer.getvalue()


def test_health_and_info(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    home = client.get("/")
    assert home.status_code == 200
    assert "From Pixels" in home.text
    assert client.get("/api").json()["research_model_connected"] is True


@pytest.mark.parametrize(
    "name,fmt,mime",
    [("a.png", "PNG", "image/png"), ("a.jpg", "JPEG", "image/jpeg")],
)
def test_upload_analyze_retrieve(client, tmp_path, monkeypatch, name, fmt, mime):
    from backend.app.routes import analysis as analysis_routes

    def fake_features(image, folder):
        return {
            key: f"{key}.png"
            for key in (
                "luminance",
                "local_contrast",
                "gabor",
                "gradients",
                "color_opponency",
                "center_surround",
                "orientation_contrast",
                "local_fft",
            )
        }

    def fake_saliency(image, folder):
        import numpy as np

        np.save(
            folder / "integrated_saliency_raw.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        (folder / "integrated_predicted_saliency.png").write_bytes(b"png")
        return (
            "integrated_predicted_saliency.png",
            "equal-weight-feature-integration-v1",
        )

    def fake_virtual(image, folder, saliency, count=8):
        return {
            "virtual_gaze_map": "virtual_gaze_scanpath.png",
            "virtual_gaze_variants": {
                "feature_only": {
                    "label": "Feature-only",
                    "map": "feature.png",
                    "fixations": [],
                },
                "center_only": {
                    "label": "Center-only",
                    "map": "center.png",
                    "fixations": [],
                },
                "combined_feature_center": {
                    "label": "Combined",
                    "map": "combined.png",
                    "fixations": [
                        {
                            "index": 1,
                            "x": 2,
                            "y": 3,
                            "estimated_duration_ms": 250.0,
                        }
                    ],
                },
            },
            "virtual_fixations": [
                {
                    "index": 1,
                    "x": 2,
                    "y": 3,
                    "estimated_duration_ms": 250.0,
                }
            ],
            "virtual_gaze_method": "NMS ranked peaks",
            "virtual_gaze_note": "Feature-driven ranked virtual scanpath",
            "virtual_duration_method": "feature-driven heuristic",
        }

    monkeypatch.setattr(
        analysis_routes, "extract_feature_maps", fake_features
    )
    monkeypatch.setattr(
        analysis_routes, "predict_saliency", fake_saliency
    )
    monkeypatch.setattr(
        analysis_routes, "create_virtual_gaze", fake_virtual
    )
    monkeypatch.setattr(
        analysis_routes,
        "extract_detailed_visualizations",
        lambda image, folder: {},
    )

    uploaded = client.post(
        "/api/upload",
        files={"file": (name, image_bytes(fmt), mime)},
    )
    assert uploaded.status_code == 201

    key = uploaded.json()["analysis_id"]

    # The analyze endpoint now starts a background task.
    started = client.post(
        "/api/analyze",
        json={"analysis_id": key},
    )
    assert started.status_code == 200
    assert started.json()["status"] == "processing"

    # TestClient runs the background task before the request returns,
    # so the final result is available through the results endpoint.
    result_response = client.get(f"/api/results/{key}")
    assert result_response.status_code == 200
    result = result_response.json()

    assert result["status"] == "completed"
    assert result["is_placeholder"] is False
    assert result["progress"] == 100
    assert result["stage"] == "Completed"

    assert result["saliency_map"] == "integrated_predicted_saliency.png"
    assert result["virtual_fixations"][0]["estimated_duration_ms"] == 250.0
    assert result["virtual_duration_method"] == "feature-driven heuristic"

    assert set(result["virtual_gaze_variants"]) == {
        "feature_only",
        "center_only",
        "combined_feature_center",
    }

    assert client.get(f"/api/results/{key}").json() == result

    assert json.loads(
        (tmp_path / key / "metadata.json").read_text()
    ) == result

    assert client.get(
        f"/api/results/{key}/files/{result['stored_image']}"
    ).status_code == 200

    assert client.get(
        f"/api/results/{key}/files/metadata.json"
    ).status_code == 404


@pytest.mark.parametrize(
    "name,data,mime,code",
    [
        ("a.txt", b"hello", "text/plain", 415),
        ("a.png", b"not an image", "image/png", 400),
        ("a.png", image_bytes("JPEG"), "image/png", 415),
        (
            "a.png",
            b"0" * (config.MAX_UPLOAD_BYTES + 1),
            "image/png",
            413,
        ),
    ],
    ids=["type", "corrupt", "mismatch", "too-large"],
)
def test_rejects_invalid(client, name, data, mime, code):
    response = client.post(
        "/api/upload",
        files={"file": (name, data, mime)},
    )
    assert response.status_code == code


def test_unknown_id(client):
    assert client.get(
        "/api/results/" + "0" * 32
    ).status_code == 404

    assert client.post(
        "/api/analyze",
        json={"analysis_id": "../x"},
    ).status_code == 404


def test_cors(client):
    local = "http://localhost:5500"

    assert client.get(
        "/api/health",
        headers={"Origin": local},
    ).headers["access-control-allow-origin"] == local

    other = client.get(
        "/api/health",
        headers={"Origin": "http://example.com"},
    )
    assert "access-control-allow-origin" not in other.headers


def test_research_preprocessing_preserves_aspect_ratio_and_canonical_size(
    tmp_path,
):
    from backend.app.services.preprocessing_service import (
        prepare_research_input,
    )

    source = tmp_path / "wide.png"
    Image.new("RGB", (800, 400), "white").save(source)

    prepared = prepare_research_input(
        source,
        tmp_path / "processed",
    )

    with Image.open(prepared) as image:
        assert image.size == (1680, 1050)

        # A 2:1 image is contained in the 1.6:1 research canvas,
        # not stretched.
        assert image.getpixel((0, 0)) == (127, 127, 127)
        assert image.getpixel((840, 525)) == (255, 255, 255)


def test_ground_truth_overlay_requires_exact_stimulus_match(tmp_path):
    import pandas as pd

    from backend.app.services.ground_truth_service import (
        create_ground_truth_overlay,
    )

    root = tmp_path / "project"
    (root / "data/raw/fixations").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)

    stimulus_dir = root / "stimuli"
    stimulus_dir.mkdir()

    stimulus_path = stimulus_dir / "known.jpg"
    image = Image.new("RGB", (40, 30), (120, 80, 40))
    image.save(stimulus_path, format="JPEG")

    pd.DataFrame(
        [
            {
                "image_name": "known.jpg",
                "resolved_path": "stimuli/known.jpg",
            }
        ]
    ).to_csv(
        root / "data/processed/image_manifest.csv",
        index=False,
    )

    (
        root / "data/raw/fixations/COCOFreeView_fixations_trainval.json"
    ).write_text(
        json.dumps(
            [
                {
                    "name": "known.jpg",
                    "condition": "freeview",
                    "subject": "S1",
                    "X": [10, 20],
                    "Y": [12, 18],
                }
            ]
        ),
        encoding="utf-8",
    )

    upload_path = tmp_path / "upload.jpg"
    image.save(upload_path, format="JPEG")

    result = create_ground_truth_overlay(
        upload_path,
        "known.jpg",
        tmp_path / "out",
        project_root=root,
    )
    assert result == "recorded_human_fixations.png"
    assert (tmp_path / "out" / result).is_file()

    Image.new("RGB", (40, 30), "black").save(
        upload_path,
        format="JPEG",
    )

    mismatch = create_ground_truth_overlay(
        upload_path,
        "known.jpg",
        tmp_path / "out2",
        project_root=root,
    )
    assert mismatch is None


def test_virtual_gaze_backend_builds_three_center_prior_variants(
    tmp_path,
    monkeypatch,
):
    import numpy as np

    from backend.app.services import virtual_gaze_service

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (400, 400), "white").save(image_path)

    output = tmp_path / "analysis"
    output.mkdir()

    yy, xx = np.mgrid[0:40, 0:40]

    feature = np.exp(
        -(((xx - 8) ** 2 + (yy - 8) ** 2) / (2 * 3.0**2))
    )
    feature += 0.8 * np.exp(
        -(((xx - 31) ** 2 + (yy - 30) ** 2) / (2 * 4.0**2))
    )

    center = np.exp(
        -(((xx - 19.5) ** 2 + (yy - 19.5) ** 2) / (2 * 13.0**2))
    )

    combined = (
        0.85
        * (feature - feature.min())
        / (feature.max() - feature.min())
        + 0.15 * center
    )

    np.save(
        output / "feature_only_saliency_raw.npy",
        feature.astype(np.float32),
    )
    np.save(
        output / "gaussian_center_prior_raw.npy",
        center.astype(np.float32),
    )
    np.save(
        output / "integrated_saliency_raw.npy",
        combined.astype(np.float32),
    )

    monkeypatch.setattr(
        virtual_gaze_service,
        "_load_duration_feature_maps",
        lambda *args: {},
    )

    result = virtual_gaze_service.create_virtual_gaze(
        image_path,
        output,
        output / "integrated_saliency_raw.npy",
    )

    assert set(result["virtual_gaze_variants"]) == {
        "feature_only",
        "center_only",
        "combined_feature_center",
    }

    expected_counts = {
        "feature_only": 12,
        "center_only": 4,
        "combined_feature_center": 16,
    }

    for name, variant in result["virtual_gaze_variants"].items():
        assert (output / variant["map"]).is_file()
        assert len(variant["fixations"]) == expected_counts[name]

    assert (
        result["virtual_gaze_map"]
        == result["virtual_gaze_variants"]["combined_feature_center"]["map"]
    )
