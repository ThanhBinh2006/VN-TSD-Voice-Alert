"""Kiểm thử backend Flask gọn nhẹ (app/main.py) với cả InMemoryStore và SQLite."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from flask.testing import FlaskClient

from app.main import create_app
from app.store_memory import InMemoryStore
from ts_alert.runtime import video_io


def _video_bytes(tmp_path: Path, n: int = 30, fps: float = 10.0) -> bytes:
    p = tmp_path / "src.mp4"
    with video_io.VideoWriter(p, fps, (96, 64)) as wr:
        for i in range(n):
            wr.write(np.full((64, 96, 3), (i * 5) % 256, np.uint8))
    return p.read_bytes()


def _image_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "src.png"
    video_io.write_image(p, np.zeros((64, 96, 3), np.uint8))
    return p.read_bytes()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FlaskClient]:
    def _fake_synth(text: str, out_path: Path, cfg: dict) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ID3dummy")
        return p

    monkeypatch.setattr("ts_alert.postprocess.tts.synthesize", _fake_synth)
    out = tmp_path / "outputs"
    overrides = {
        "paths": {
            "outputs_dir": str(out),
            "uploads_dir": str(out / "uploads"),
            "db_path": str(out / "test.db"),
        }
    }
    app = create_app(fake=True, store=InMemoryStore(), sync=True, overrides=overrides)
    app.config["TESTING"] = True
    try:
        yield app.test_client()
    finally:
        app.extensions["tsd"]["shutdown"]()


def test_health_endpoint(client: FlaskClient) -> None:
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"
    assert body["fake"] is True
    assert body["models"] == ["yolo"]
    assert body["frame_stride"] == 15
    assert body["buffer_ahead_sec"] == pytest.approx(5.0)
    assert body["playback_rate"] == pytest.approx(1.0)


def test_upload_image_end_to_end(client: FlaskClient, tmp_path: Path) -> None:
    resp = client.post(
        "/api/jobs",
        data={"file": (io.BytesIO(_image_bytes(tmp_path)), "biển báo.png"), "model": "yolo"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 202
    body = resp.get_json()
    jid = body["job_id"]
    assert body["status"] == "done"
    assert body["input_type"] == "image"
    assert body["result_url"] == f"/api/jobs/{jid}/result"
    assert client.get(body["result_url"]).status_code == 200
    dets = client.get(f"/api/jobs/{jid}/detections").get_json()
    assert len(dets) == 1
    events = client.get(f"/api/jobs/{jid}/voice-events").get_json()
    assert len(events) == 1
    assert client.get(events[0]["audio_url"]).status_code == 200


def test_upload_video_playback_sse_and_history(client: FlaskClient, tmp_path: Path) -> None:
    resp = client.post(
        "/api/jobs",
        data={
            "file": (io.BytesIO(_video_bytes(tmp_path, n=30)), "hành trình.mp4"),
            "model": "yolo",
            "frame_stride": "10",
            "playback_rate": "1.25",
            "buffer_ahead_sec": "3.0",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 202
    body = resp.get_json()
    jid = body["job_id"]
    assert body["status"] == "done"
    assert body["frame_stride"] == 10
    assert body["playback_rate"] == pytest.approx(1.25)
    assert body["buffer_ahead_sec"] == pytest.approx(3.0)
    assert client.get(body["source_url"]).status_code == 200

    sse = client.get(body["events_url"])
    assert sse.status_code == 200
    sse_text = sse.get_data(as_text=True)
    assert "event: boxes" in sse_text
    assert '"detections":' in sse_text
    assert "event: done" in sse_text

    pb = client.post(f"/api/jobs/{jid}/playback", json={"playback_rate": 1.5, "playing": True})
    assert pb.status_code == 200
    assert pb.get_json()["playback_rate"] == pytest.approx(1.5)

    history = client.get("/api/jobs").get_json()
    assert any(item["id"] == jid for item in history)


def test_validation_and_error_cases(client: FlaskClient, tmp_path: Path) -> None:
    assert client.post("/api/jobs", data={}).status_code == 400
    bad_ext = client.post(
        "/api/jobs",
        data={"file": (io.BytesIO(b"hello"), "notes.txt"), "model": "yolo"},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400
    bad_model = client.post(
        "/api/jobs",
        data={"file": (io.BytesIO(_image_bytes(tmp_path)), "a.png"), "model": "unknown"},
        content_type="multipart/form-data",
    )
    assert bad_model.status_code == 400
    bad_stride = client.post(
        "/api/jobs",
        data={"file": (io.BytesIO(_image_bytes(tmp_path)), "a.png"), "frame_stride": "0"},
        content_type="multipart/form-data",
    )
    assert bad_stride.status_code == 400
    assert client.get("/api/jobs/9999").status_code == 404


def test_sqlite_store_persists_jobs_and_marks_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fake_synth(text: str, out_path: Path, cfg: dict) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ID3dummy")
        return p

    monkeypatch.setattr("ts_alert.postprocess.tts.synthesize", _fake_synth)
    out = tmp_path / "outputs"
    overrides: dict[str, Any] = {
        "paths": {
            "outputs_dir": str(out),
            "uploads_dir": str(out / "uploads"),
            "db_path": str(out / "app.db"),
        }
    }
    app1 = create_app(store_kind="sqlite", fake=True, sync=True, overrides=overrides)
    try:
        c1 = app1.test_client()
        res = c1.post(
            "/api/jobs",
            data={"file": (io.BytesIO(_video_bytes(tmp_path, n=20)), "db.mp4"), "frame_stride": "10"},
            content_type="multipart/form-data",
        )
        assert res.status_code == 202
        jid = res.get_json()["job_id"]
        orphan_id = app1.extensions["tsd"]["store"].create_job("video", "x.mp4", "yolo")
        app1.extensions["tsd"]["store"].set_status(orphan_id, "processing")
    finally:
        app1.extensions["tsd"]["shutdown"]()

    app2 = create_app(store_kind="sqlite", fake=True, sync=True, overrides=overrides)
    try:
        c2 = app2.test_client()
        assert c2.get(f"/api/jobs/{jid}").get_json()["status"] == "done"
        assert c2.get(f"/api/jobs/{orphan_id}").get_json()["status"] == "failed"
    finally:
        app2.extensions["tsd"]["shutdown"]()
