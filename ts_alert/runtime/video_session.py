"""Xử lý video bằng hai luồng; SSE chỉ truyền hộp và cảnh báo âm thanh."""

from __future__ import annotations

import copy
import json
import logging
import math
import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from ts_alert.config.resolve import resolve_path
from ts_alert.db.interface import ResultStore
from ts_alert.postprocess import position, tts
from ts_alert.postprocess.context_refiner import build_context_refiner
from ts_alert.postprocess.dedup import Deduplicator
from ts_alert.types import Detection, SpeechEvent
from ts_alert.utils.io import load_classes

LOGGER = logging.getLogger(__name__)
Synthesizer = Callable[[str, Path, dict[str, Any]], str | Path | None]


class _Detector(Protocol):
    """Detector nhận một khung hình BGR."""

    def predict(self, frame: NDArray[np.uint8]) -> list[Detection]:
        """Trả về các biển báo của khung hình."""
        ...


def _number(value: object, *, positive: bool = False) -> float:
    """Kiểm tra số hữu hạn, không âm; có thể yêu cầu lớn hơn không."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Không chấp nhận bool thay cho số.")
    result = float(value)  # type: ignore[arg-type]
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError("Giá trị số nằm ngoài phạm vi cho phép.")
    return result


class _SSEBus:
    """Bus nhiều người đọc, giữ tối đa 1.000 sự kiện gần nhất."""

    def __init__(self) -> None:
        """Khởi tạo lịch sử và khóa điều kiện."""
        self._condition = threading.Condition()
        self._history: deque[str] = deque(maxlen=1000)
        self.base_seq = 1
        self._closed = False

    def publish(self, name: str, data: Mapping[str, Any]) -> None:
        """Phát JSON với ID tăng liên tục, kể cả khi lịch sử đầy."""
        if "\n" in name or "\r" in name:
            raise ValueError("Tên sự kiện không được chứa xuống dòng.")
        payload = json.dumps(dict(data), ensure_ascii=False, allow_nan=False)
        with self._condition:
            if self._closed:
                return
            seq = self.base_seq + len(self._history)
            if len(self._history) == self._history.maxlen:
                self.base_seq += 1
            self._history.append(f"id: {seq}\nevent: {name}\ndata: {payload}\n\n")
            self._condition.notify_all()

    def close(self) -> None:
        """Đánh thức người đọc; cho phép đọc hết lịch sử trước khi dừng."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def iter_sse(self, heartbeat_sec: float = 0.5) -> Iterator[str]:
        """Đọc lịch sử rồi chờ sự kiện mới, gửi heartbeat khi rảnh."""
        heartbeat = _number(heartbeat_sec, positive=True)
        with self._condition:
            cursor = self.base_seq
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: cursor < self.base_seq + len(self._history) or self._closed,
                    timeout=heartbeat,
                )
                cursor = max(cursor, self.base_seq)
                if cursor < self.base_seq + len(self._history):
                    message = self._history[cursor - self.base_seq]
                    cursor += 1
                elif self._closed:
                    return
                else:
                    message = ": keepalive\n\n"
            yield message


@dataclass
class _Session:
    """Dữ liệu một phiên; giữ lock khi truy cập trạng thái chia sẻ."""

    job_id: int
    video_path: Path
    model_name: str
    cfg: dict[str, Any]
    classes: dict[Any, Any]
    frame_stride: int
    buffer_ahead_sec: float
    playback_rate: float
    sync: bool
    lock: Any = field(default_factory=threading.RLock)
    bus: _SSEBus = field(default_factory=_SSEBus)
    cancel: threading.Event = field(default_factory=threading.Event)
    wake_event: threading.Event = field(default_factory=threading.Event)
    tts_queue: queue.Queue[tuple[int, SpeechEvent] | None] = field(default_factory=queue.Queue)
    threads: list[threading.Thread] = field(default_factory=list)
    audio_paths: dict[str, Path] = field(default_factory=dict)
    pending_seek: float | None = None
    generation: int = 0
    playback_time: float = 0.0
    updated_at: float = field(default_factory=time.monotonic)
    started_at: float = field(default_factory=time.perf_counter)
    playing: bool = False
    metrics: dict[str, Any] = field(default_factory=lambda: {
        "status": "processing", "error": None, "frame_index": -1,
        "timestamp_sec": 0.0, "fps": 0.0, "total_frames": 0, "duration_sec": 0.0,
        "progress_pct": 0.0, "infer_fps": 0.0, "dropped_frames": 0,
        "unique_sign_count": 0, "voice_play_count": 0, "pending_tts": 0,
        "tts_time_ms": 0.0,
    })

    def live_time(self) -> float:
        """Ước lượng đồng hồ video; bên gọi phải giữ lock."""
        elapsed = max(0.0, time.monotonic() - self.updated_at)
        return self.playback_time + (elapsed * self.playback_rate if self.playing else 0.0)


class VideoSessionManager:
    """Quản lý hai daemon mỗi phiên; chế độ sync không tạo luồng."""

    def __init__(
        self, store: ResultStore, cfg: Mapping[str, Any],
        detector_provider: Callable[[str], _Detector], outputs_dir: str | Path,
        *, tts_synthesizer: Synthesizer | None = None,
    ) -> None:
        """Nhận kho log, cấu hình, bộ cấp detector và hàm TTS tùy chọn."""
        self.store, self.cfg = store, copy.deepcopy(dict(cfg))
        self.detector_provider, self.outputs_dir = detector_provider, resolve_path(outputs_dir)
        self._tts_synthesizer = tts_synthesizer
        self._lock = threading.RLock()
        self._sessions: dict[int, _Session] = {}
        self._closed = False

    def start_session(
        self, job_id: int, video_path: str | Path, model_name: str = "yolo", *,
        frame_stride: int | None = None, buffer_ahead_sec: float | None = None,
        playback_rate: float = 1.0, sync: bool = False,
    ) -> dict[str, Any]:
        """Khởi chạy phiên và trả trạng thái; job_id phải chưa được sử dụng."""
        cfg = copy.deepcopy(self.cfg)
        inference = cfg.setdefault("inference", {})
        stride = _number(
            frame_stride if frame_stride is not None else inference.get("frame_stride", 1),
            positive=True,
        )
        if not stride.is_integer():
            raise ValueError("frame_stride phải là số nguyên dương.")
        inference["frame_stride"] = int(stride)
        ahead = (cfg.get("realtime") or {}).get(
            "buffer_ahead_sec", inference.get("buffer_ahead_sec", 5.0),
        )
        csv_path = (cfg.get("paths") or {}).get("classes_csv")
        classes = load_classes(resolve_path(csv_path)) if csv_path else cfg.get("classes", {})
        s = _Session(
            job_id, Path(video_path), model_name, cfg, classes or {}, int(stride),
            _number(buffer_ahead_sec if buffer_ahead_sec is not None else ahead),
            _number(playback_rate, positive=True), sync,
        )
        with self._lock:
            if self._closed or job_id in self._sessions:
                raise ValueError("Manager đã đóng hoặc job_id đã tồn tại.")
            self.store.set_status(job_id, "processing")
            self._sessions[job_id] = s
            s.bus.publish("status", {"status": "processing"})
            if not sync:
                s.threads = [
                    threading.Thread(target=self._tts_loop, args=(s,), daemon=True),
                    threading.Thread(target=self._inference_loop, args=(s,), daemon=True),
                ]
                for thread in s.threads:
                    thread.start()
        if sync:
            self._inference_loop(s)
        return self.get_status(job_id) or {}

    def _inference_loop(self, s: _Session) -> None:
        """Giải mã các keyframe, nhận diện và phát hộp theo thời gian nguồn."""
        capture, error = None, None
        try:
            capture = cv2.VideoCapture(str(s.video_path))
            if not capture.isOpened():
                raise OSError(f"Không mở được video: {s.video_path}")
            raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
            fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 25.0
            raw_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            count = max(0, int(raw_count)) if math.isfinite(raw_count) else 0
            with s.lock:
                s.metrics.update(fps=fps, total_frames=count, duration_sec=count / fps)
            detector = self.detector_provider(s.model_name)
            refiner, dedup = build_context_refiner(s.cfg), Deduplicator(s.cfg)
            label_cooldown = float((s.cfg.get("realtime") or {}).get("tts_cooldown_sec", 4.0))
            last_spoken: dict[str, float] = {}
            frame_idx, cap_pos = 0, 0
            while not s.cancel.is_set():
                with s.lock:
                    if s.pending_seek is not None:
                        frame_idx = max(0, int(s.pending_seek * fps))
                        s.pending_seek, s.generation = None, s.generation + 1
                        dedup.reset()
                        last_spoken.clear()
                        while True:
                            try:
                                if s.tts_queue.get_nowait() is not None:
                                    s.metrics["pending_tts"] -= 1
                                s.tts_queue.task_done()
                            except queue.Empty:
                                break
                    live, generation = s.live_time(), s.generation
                    if not s.sync and s.playing and frame_idx / fps < live - 0.15:
                        target = math.ceil((live + 0.25) * fps / s.frame_stride) * s.frame_stride
                        target = max(target, frame_idx + s.frame_stride)
                        s.metrics["dropped_frames"] += (target - frame_idx) // s.frame_stride
                        frame_idx = target
                    throttled = not s.sync and frame_idx / fps > live + s.buffer_ahead_sec
                    s.wake_event.clear()
                if count and frame_idx >= count:
                    break
                if throttled:
                    s.wake_event.wait(0.05)
                    continue
                jumped = frame_idx < cap_pos or frame_idx - cap_pos > 60
                if jumped:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                else:
                    while cap_pos < frame_idx:
                        if not capture.grab():
                            break
                        cap_pos += 1
                    if cap_pos < frame_idx:
                        break
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                actual_pos = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
                if jumped and math.isfinite(actual_pos) and actual_pos >= 1:
                    frame_idx = int(actual_pos) - 1
                cap_pos = frame_idx + 1
                msec = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                actual_ts = 0.0 if frame_idx == 0 else (
                    msec / 1000.0 if math.isfinite(msec) and msec > 0 else frame_idx / fps
                )
                started = time.perf_counter()
                detections = copy.deepcopy(detector.predict(frame))
                if refiner is not None and len(detections) > 1:
                    detections = refiner.refine(detections)
                height, width = frame.shape[:2]
                position.add_positions(detections, width, s.cfg)
                with s.lock:
                    if s.pending_seek is not None or s.cancel.is_set():
                        continue
                    self.store.add_detections(s.job_id, frame_idx, actual_ts, detections)
                    for event in dedup.update(detections, frame_idx, actual_ts):
                        label_key = str(event.get("label", "")).strip().casefold()
                        prev_ts = last_spoken.get(label_key)
                        if prev_ts is not None and (actual_ts - prev_ts) < label_cooldown:
                            continue
                        last_spoken[label_key] = actual_ts
                        s.metrics["unique_sign_count"] += 1
                        s.metrics["pending_tts"] += 1
                        s.tts_queue.put((generation, event))
                    boxes = [{
                        "bbox": [float(v) for v in det["bbox"]],
                        "label": str(det["label"]), "class_id": int(det["class_id"]),
                        "confidence": float(det["confidence"]), "position": str(det["position"]),
                    } for det in detections]
                    s.metrics.update(
                        frame_index=frame_idx, timestamp_sec=actual_ts,
                        progress_pct=min(100.0, 100 * (frame_idx + 1) / count) if count else 0.0,
                        infer_fps=1.0 / max(time.perf_counter() - started, 1e-9),
                    )
                    keys = ("duration_sec", "fps", "progress_pct", "infer_fps",
                            "dropped_frames", "unique_sign_count", "voice_play_count", "pending_tts")
                    s.bus.publish("boxes", {
                        **{key: s.metrics[key] for key in keys},
                        "frame_index": frame_idx, "timestamp_sec": actual_ts,
                        "width": width, "height": height, "generation": generation,
                        "ttl_sec": max(1.0, (s.frame_stride / fps) * 1.4),
                        "detections": boxes,
                    })
                if s.sync:
                    self._tts_loop(s)
                frame_idx += s.frame_stride
        except Exception as exc:
            error = str(exc)
            LOGGER.exception("Lỗi xử lý video job %s", s.job_id)
        finally:
            if capture is not None:
                capture.release()
            s.tts_queue.put(None)
            if s.sync:
                self._tts_loop(s)
            else:
                s.threads[0].join()
            with s.lock:
                cancelled = s.cancel.is_set() and not error
                status = "failed" if error else ("cancelled" if cancelled else "done")
                fail_msg = error or ("Phiên đã bị hủy." if cancelled else None)
                try:
                    if fail_msg:
                        self.store.fail_job(s.job_id, fail_msg)
                    else:
                        self.store.finish_job(
                            s.job_id, "", s.metrics["unique_sign_count"],
                            s.metrics["voice_play_count"], 0.0, s.metrics["tts_time_ms"],
                            (time.perf_counter() - s.started_at) * 1000,
                        )
                        self.store.set_status(s.job_id, "done")
                except Exception as exc:
                    status, error = "failed", str(exc)
                    LOGGER.exception("Không thể ghi kết quả job %s", s.job_id)
                s.metrics.update(status=status, error=error)
                if status == "done":
                    s.metrics["progress_pct"] = 100.0
                s.bus.publish("status", dict(s.metrics))
                if status == "done":
                    s.bus.publish("done", dict(s.metrics))
                s.bus.close()

    def _tts_loop(self, s: _Session) -> None:
        """Tổng hợp cảnh báo; dự phòng offline rồi đến Web Speech API."""
        while True:
            try:
                item = s.tts_queue.get(block=not s.sync)
            except queue.Empty:
                return
            if item is None:
                s.tts_queue.task_done()
                return
            generation, event = item
            started, alert = time.perf_counter(), None
            try:
                with s.lock:
                    if s.cancel.is_set() or generation != s.generation or s.pending_seek is not None:
                        continue
                text = tts.build_speech_text(event["label"], event["position"], s.classes, s.cfg)
                alert_id = uuid.uuid4().hex
                folder = self.outputs_dir / "audio"
                engine = s.cfg["postprocess"]["tts"]["engine"]
                path: Path | None = folder / f"job{s.job_id}_{alert_id}{'.wav' if engine == 'pyttsx3' else '.mp3'}"
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    out_p = (self._tts_synthesizer or tts.synthesize)(text, path, s.cfg)
                    path = Path(out_p) if out_p else path
                    if not path.is_file() or path.stat().st_size == 0:
                        raise OSError("TTS không tạo được âm thanh.")
                except Exception:
                    if self._tts_synthesizer is not None:
                        raise
                    # Chỉ dùng pyttsx3 dự phòng nếu máy có gói giọng tiếng Việt (tránh giọng tiếng Anh David/Zira)
                    has_vi = False
                    try:
                        import pyttsx3
                        _eng = pyttsx3.init()
                        try:
                            has_vi = any(
                                "vi" in (str(getattr(v, "id", "")) + " " + str(getattr(v, "name", "")) + " " + str(getattr(v, "languages", ""))).lower()
                                for v in (_eng.getProperty("voices") or [])
                            )
                        finally:
                            _eng.stop()
                    except Exception:
                        has_vi = False
                    if has_vi:
                        fallback = copy.deepcopy(s.cfg)
                        fallback["postprocess"]["tts"]["engine"] = "pyttsx3"
                        path = folder / f"job{s.job_id}_{alert_id}.wav"
                        try:
                            out_p = tts.synthesize(text, path, fallback)
                            path = Path(out_p) if out_p else path
                            if not path.is_file() or path.stat().st_size == 0:
                                raise OSError("TTS offline không tạo được âm thanh.")
                        except Exception:
                            LOGGER.warning("Bỏ qua TTS offline cho job %s", s.job_id)
                            path = None
                    else:
                        LOGGER.warning("gTTS lỗi và máy không có giọng tiếng Việt offline cho job %s", s.job_id)
                        path = None
                with s.lock:
                    if s.cancel.is_set() or generation != s.generation or s.pending_seek is not None:
                        continue
                    self.store.add_voice_event(
                        s.job_id, event["detection"].get("db_id"), text,
                        event["timestamp_sec"], str(path) if path is not None else "",
                    )
                    s.metrics["voice_play_count"] += 1
                    if path is not None:
                        s.audio_paths[alert_id] = path
                    det = event.get("detection") or {}
                    alert = {
                        "status": "ready", "alert_id": alert_id, "id": alert_id,
                        "spoken_text": text, "text": text, "position": event["position"],
                        "label": str(event.get("label", det.get("label", ""))),
                        "class_id": det.get("class_id"),
                        "timestamp_sec": event["timestamp_sec"], "generation": generation,
                        "audio_url": f"/api/jobs/{s.job_id}/runtime-audio/{alert_id}" if path else None,
                    }
            except Exception:
                LOGGER.exception("Lỗi cảnh báo job %s", s.job_id)
            finally:
                with s.lock:
                    s.metrics["pending_tts"] -= 1
                    s.metrics["tts_time_ms"] += (time.perf_counter() - started) * 1000
                    if alert and not s.cancel.is_set() and generation == s.generation and s.pending_seek is None:
                        s.bus.publish("alert", {**alert, "pending_tts": s.metrics["pending_tts"]})
                    if s.metrics["pending_tts"] == 0:
                        s.bus.publish("tts_idle", {"pending_tts": 0})
                s.tts_queue.task_done()

    def _get(self, job_id: int) -> _Session | None:
        """Tra cứu phiên dưới khóa của manager."""
        with self._lock:
            return self._sessions.get(job_id)

    def update_playback(
        self, job_id: int, timestamp_sec: float, *, playing: bool | None = None,
        playback_rate: float | None = None, seek: bool = False,
        buffer_ahead_sec: float | None = None,
    ) -> dict[str, Any] | None:
        """Nhận đồng hồ HTML5 video và đánh thức luồng suy luận."""
        timestamp = _number(timestamp_sec)
        rate = None if playback_rate is None else _number(playback_rate, positive=True)
        ahead = None if buffer_ahead_sec is None else _number(buffer_ahead_sec)
        s = self._get(job_id)
        if s is None:
            return None
        with s.lock:
            s.playback_time, s.updated_at = timestamp, time.monotonic()
            if playing is not None:
                s.playing = playing
            if rate is not None:
                s.playback_rate = rate
            if ahead is not None:
                s.buffer_ahead_sec = ahead
            if seek and s.metrics["status"] == "processing":
                s.pending_seek = timestamp
            s.wake_event.set()
        return self.get_status(job_id)

    def cancel_session(self, job_id: int) -> bool:
        """Yêu cầu hủy phiên đang chạy; worker tự giải phóng tài nguyên."""
        s = self._get(job_id)
        if s is None:
            return False
        with s.lock:
            if s.metrics["status"] != "processing" or s.cancel.is_set():
                return False
            s.cancel.set()
            s.wake_event.set()
            return True

    def get_status(self, job_id: int) -> dict[str, Any] | None:
        """Trả bản chụp trạng thái an toàn giữa các luồng."""
        s = self._get(job_id)
        if s is None:
            return None
        with s.lock:
            return {
                **s.metrics, "job_id": job_id, "generation": s.generation,
                "playback_time": s.live_time(), "playing": s.playing,
                "playback_rate": s.playback_rate, "frame_stride": s.frame_stride,
                "buffer_ahead_sec": s.buffer_ahead_sec,
            }

    def get_audio_path(self, job_id: int, alert_id: str) -> Path | None:
        """Chỉ trả tệp âm thanh đã đăng ký trong đúng phiên."""
        s = self._get(job_id)
        if s is None:
            return None
        with s.lock:
            return s.audio_paths.get(alert_id)

    def iter_sse(self, job_id: int) -> Iterator[str]:
        """Đăng ký SSE; phiên không tồn tại trả iterator rỗng."""
        s = self._get(job_id)
        return s.bus.iter_sse() if s is not None else iter(())

    def has_session(self, job_id: int) -> bool:
        """Kiểm tra manager có giữ phiên tương ứng hay không."""
        return self._get(job_id) is not None

    def shutdown(self, wait: bool = False) -> None:
        """Ngừng nhận phiên, hủy worker và tùy chọn chờ chúng kết thúc."""
        with self._lock:
            self._closed = True
            sessions = list(self._sessions.values())
        for s in sessions:
            self.cancel_session(s.job_id)
        if wait:
            current = threading.current_thread()
            for s in sessions:
                if current not in s.threads:
                    for thread in reversed(s.threads):
                        thread.join()
