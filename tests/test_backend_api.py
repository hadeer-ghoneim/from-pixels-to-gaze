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
    assert client.get("/").json()["research_model_connected"] is False


@pytest.mark.parametrize("name,fmt,mime", [("a.png", "PNG", "image/png"), ("a.jpg", "JPEG", "image/jpeg")])
def test_upload_analyze_retrieve(client, tmp_path, name, fmt, mime):
    uploaded = client.post("/api/upload", files={"file": (name, image_bytes(fmt), mime)})
    assert uploaded.status_code == 201
    key = uploaded.json()["analysis_id"]
    result = client.post("/api/analyze", json={"analysis_id": key}).json()
    assert result["is_placeholder"] and result["saliency_map"] is None
    assert set(result["feature_maps"].values()) == {None}
    assert client.get(f"/api/results/{key}").json() == result
    assert json.loads((tmp_path / key / "metadata.json").read_text()) == result
    assert client.get(f"/api/results/{key}/files/{result['stored_image']}").status_code == 200
    assert client.get(f"/api/results/{key}/files/metadata.json").status_code == 404


@pytest.mark.parametrize("name,data,mime,code", [
    ("a.txt", b"hello", "text/plain", 415),
    ("a.png", b"not an image", "image/png", 400),
    ("a.png", image_bytes("JPEG"), "image/png", 415),
    ("a.png", b"0" * (config.MAX_UPLOAD_BYTES + 1), "image/png", 413),
], ids=["type", "corrupt", "mismatch", "too-large"])
def test_rejects_invalid(client, name, data, mime, code):
    assert client.post("/api/upload", files={"file": (name, data, mime)}).status_code == code


def test_unknown_id(client):
    assert client.get("/api/results/" + "0" * 32).status_code == 404
    assert client.post("/api/analyze", json={"analysis_id": "../x"}).status_code == 404


def test_cors(client):
    local = "http://localhost:5500"
    assert client.get("/api/health", headers={"Origin": local}).headers["access-control-allow-origin"] == local
    other = client.get("/api/health", headers={"Origin": "http://example.com"})
    assert "access-control-allow-origin" not in other.headers
