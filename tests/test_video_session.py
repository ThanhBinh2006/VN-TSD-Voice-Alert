"""Kiểm thử đơn vị và tích hợp cho VideoSessionManager hai luồng."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.store_memory import InMemoryStore
from ts_alert.runtime import video_io
from ts_alert.runtime.video_session import VideoSessionManager


def _make_video(path: Path, frames: int = 30, fps: float = 10.0) -> Path:
    with video_io.VideoWriter(path, fps, (96, 64)) as wr:
        for i in range(frames):
            wr.write(np.full((64, 96, 3), (i * 7) % 256, dtype=np.uint8))
    return path


def _base_cfg() -> dict[str, Any]:
    return {
        "classes": {0: {"name": "Cấm đỗ xe", "tts_text": "cấm đỗ xe"}},
        "postprocess": {
            "position": {"left_max": 0.33, "right_min": 0.66},
            "dedup": {"iou_match": 0.5, "lost_frames": 15},
            "tts": {"engine": "gtts", "lang": "vi", "cache_enabled": False},
        },
        "inference": {"frame_stride": 5, "context": {"enabled": False}},
        "realtime": {"buffer_ahead_sec": 2.0, "video_playback_rate": 1.0},
    }


@pytest.fixture(autouse=True)
def _mock_tts(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_synth(text: str, out_path: Path, cfg: dict) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ID3dummy-audio")
        return p

    monkeypatch.setattr("ts_alert.postprocess.tts.synthesize", _fake_synth)


def test_two_thread_video_session_streams_overlay_and_voice(tmp_path: Path) -> None:
    """Kiểm tra 2 luồng (suy luận + giọng nói) chạy đồng thời, phát SSE và lưu DB."""
    vid = _make_video(tmp_path / "demo.mp4", frames=20, fps=10.0)
    store = InMemoryStore()
    job_id = store.create_job("video", str(vid), "yolo")

    class _Det:
        def predict(self, frame: np.ndarray) -> list[dict[str, Any]]:
            return [{"bbox": [8.0, 8.0, 28.0, 28.0], "class_id": 0, "label": "Cấm đỗ xe", "confidence": 0.92}]

    mgr = VideoSessionManager(store, _base_cfg(), lambda _: _Det(), tmp_path / "out")
    try:
        mgr.start_session(job_id, vid, "yolo", frame_stride=5, buffer_ahead_sec=10.0, sync=False)
        events: list[tuple[str, dict[str, Any]]] = []
        for chunk in mgr.iter_sse(job_id):
            if chunk.startswith(":"):
                continue
            ev_name, data = "", {}
            for line in chunk.splitlines():
                if line.startswith("event: "):
                    ev_name = line[7:].strip()
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
            events.append((ev_name, data))
        names = [n for n, _ in events]
        assert "boxes" in names
        assert "alert" in names
        assert "done" in names
        boxes_payload = next(d for n, d in events if n == "boxes")
        assert boxes_payload["duration_sec"] > 0
        assert boxes_payload["detections"] and len(boxes_payload["detections"][0]["bbox"]) == 4
        assert "image_b64" not in boxes_payload
        alert_payload = next(d for n, d in events if n == "alert")
        assert alert_payload["status"] == "ready"
        assert alert_payload["position"] == "left"
        assert mgr.get_audio_path(job_id, alert_payload["alert_id"]).is_file()
        job = store.get_job(job_id)
        assert job["status"] == "done"
        assert job["unique_sign_count"] >= 1
        assert job["voice_play_count"] >= 1
    finally:
        mgr.shutdown(wait=True)


def test_catch_up_skips_frames_when_inference_lags_playback(tmp_path: Path) -> None:
    """Khi video đã phát qua mốc thời gian mà suy luận chưa tới kịp, luồng 1 phải bỏ qua frame."""
    vid = _make_video(tmp_path / "lag.mp4", frames=60, fps=10.0)
    store = InMemoryStore()
    job_id = store.create_job("video", str(vid), "yolo")
    gate = threading.Event()
    calls: list[int] = []

    class _SlowDet:
        def predict(self, frame: np.ndarray) -> list[dict[str, Any]]:
            calls.append(1)
            if len(calls) == 1:
                gate.wait(timeout=2.0)
            return []

    mgr = VideoSessionManager(store, _base_cfg(), lambda _: _SlowDet(), tmp_path / "out")
    try:
        mgr.start_session(job_id, vid, "yolo", frame_stride=5, buffer_ahead_sec=1.0, sync=False)
        deadline = time.monotonic() + 3.0
        while not calls and time.monotonic() < deadline:
            time.sleep(0.01)
        # Giả lập trình duyệt đã phát tới giây 3.5 (frame 35) trong khi backend mới ở frame 0
        mgr.update_playback(job_id, 3.5, playing=True, playback_rate=1.0)
        gate.set()
        for _ in mgr.iter_sse(job_id):
            pass
        status = mgr.get_status(job_id)
        assert status["status"] == "done"
        assert status["dropped_frames"] >= 5
    finally:
        mgr.shutdown(wait=True)


def test_buffer_ahead_throttle_and_cancel(tmp_path: Path) -> None:
    """Luồng 1 dừng chờ khi đã đệm đủ t giây phía trước và hủy sạch khi cancel_session."""
    vid = _make_video(tmp_path / "buf.mp4", frames=100, fps=10.0)
    store = InMemoryStore()
    job_id = store.create_job("video", str(vid), "yolo")

    class _EmptyDet:
        def predict(self, frame: np.ndarray) -> list[dict[str, Any]]:
            return []

    mgr = VideoSessionManager(store, _base_cfg(), lambda _: _EmptyDet(), tmp_path / "out")
    try:
        mgr.start_session(job_id, vid, "yolo", frame_stride=5, buffer_ahead_sec=2.0, sync=False)
        time.sleep(0.25)
        st = mgr.get_status(job_id)
        assert st["status"] == "processing"
        # Đệm 2.0s ở 10fps -> chỉ xử lý tối đa quanh frame 20 (không chạy hết 100 frame)
        assert st["frame_index"] <= 25
        assert mgr.cancel_session(job_id) is True
        for _ in mgr.iter_sse(job_id):
            pass
        assert mgr.get_status(job_id)["status"] == "cancelled"
    finally:
        mgr.shutdown(wait=True)


def test_moving_same_label_respects_cooldown_and_project_local_cache(tmp_path: Path) -> None:
    """Biển báo dịch chuyển nhanh (IoU=0 giữa các keyframe) chỉ đọc 1 lần trong khoảng cooldown."""
    import os
    from ts_alert.config.resolve import PROJECT_ROOT
    from ts_alert.postprocess.tts import _get_cache_dir

    # Kiểm tra toàn bộ cache mặc định nằm trong thư mục outputs của dự án.
    for env_key in ("XDG_CACHE_HOME", "YOLO_CONFIG_DIR", "MPLCONFIGDIR", "TORCH_HOME"):
        val = Path(os.environ[env_key]).resolve()
        assert PROJECT_ROOT.resolve() in val.parents
    rel_cache = _get_cache_dir({}, {"paths": {"outputs_dir": "outputs"}})
    assert rel_cache == PROJECT_ROOT / "outputs" / "tts_cache"

    vid = _make_video(tmp_path / "moving.mp4", frames=30, fps=10.0)
    store = InMemoryStore()
    job_id = store.create_job("video", str(vid), "yolo")
    step = {"i": 0}

    class _MovingSignDet:
        def predict(self, frame: np.ndarray) -> list[dict[str, Any]]:
            # Mỗi keyframe dịch bbox sang vùng không giao nhau (IoU = 0)
            x = (step["i"] * 18) % 70
            step["i"] += 1
            return [{"bbox": [float(x), 8.0, float(x + 14), 28.0], "class_id": 0, "label": "Cấm đỗ xe", "confidence": 0.9}]

    mgr = VideoSessionManager(store, _base_cfg(), lambda _: _MovingSignDet(), tmp_path / "out")
    try:
        mgr.start_session(job_id, vid, "yolo", frame_stride=5, sync=True)
        events = store.get_voice_events(job_id)
        assert len(events) == 1
    finally:
        mgr.shutdown(wait=True)
