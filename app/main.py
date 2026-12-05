"""Backend Flask cho nhận diện biển báo, cảnh báo giọng nói và phiên video."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import math
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from flask import (
    Flask, Response, abort, jsonify, render_template, request,
    send_file, stream_with_context, url_for,
)
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from app.fake import _fake_synthesize, fake_detector_factory, install_fakes
from app.store_memory import InMemoryStore
from ts_alert.config.resolve import resolve_config, resolve_path
from ts_alert.db.repository import Repository
from ts_alert.pipeline import process_media
from ts_alert.runtime.video_session import VideoSessionManager
from ts_alert.types import MODEL_NAMES

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ACCEPT_EXT = sorted(IMAGE_EXT | VIDEO_EXT)


def _number(value: object, name: str, *, positive: bool = False) -> float:
    """Đọc số hữu hạn, không âm; tùy chọn yêu cầu lớn hơn không."""
    try:
        if isinstance(value, bool):
            raise ValueError
        result = float(value)  # type: ignore[arg-type]
        if not math.isfinite(result) or result < 0 or (positive and result == 0):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        abort(400, description=f"{name} phải là số hữu hạn {'> 0' if positive else '>= 0'}.")
    return result


def _integer(value: object, name: str, minimum: int, maximum: int | None = None) -> int:
    """Đọc số nguyên trong giới hạn, không chấp nhận boolean hoặc số lẻ."""
    result = _number(value, name)
    if not result.is_integer() or result < minimum:
        abort(400, description=f"{name} phải là số nguyên >= {minimum}.")
    if maximum is not None and result > maximum:
        abort(400, description=f"{name} phải <= {maximum}.")
    return int(result)


def _as_epoch(value: object) -> float | None:
    """Chuyển chuỗi thời gian SQLite (UTC) sang số giây epoch cho giao diện."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _contained_file(value: str | Path | None, root: Path) -> Path | None:
    """Chỉ chấp nhận file tồn tại bên trong thư mục gốc sau khi giải symlink."""
    if not value:
        return None
    try:
        path = resolve_path(value).resolve()
        if path.is_relative_to(root) and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def create_app(
    *,
    store: Any = None,
    store_kind: str = "auto",
    fake: bool = False,
    sync: bool = False,
    runtime: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Flask:
    """Tạo ứng dụng, kho kết quả và bộ quản lý video hai luồng."""
    app = Flask(__name__)
    base_cfg = resolve_config(None, runtime, overrides)
    paths = base_cfg["paths"]
    outputs_dir = resolve_path(paths["outputs_dir"]).resolve()
    uploads_dir = resolve_path(paths.get("uploads_dir", outputs_dir / "uploads")).resolve()
    for directory in (outputs_dir, uploads_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if store is None:
        store = (
            Repository(resolve_path(paths["db_path"]))
            if store_kind in ("auto", "sqlite") else InMemoryStore()
        )
    store_name = type(store).__name__
    for job in store.get_jobs(limit=500):
        if job["status"] in {"queued", "processing"}:
            store.fail_job(job["id"], "Server khởi động lại trước khi hoàn tất — hãy gửi lại file.")

    app_cfg = base_cfg.get("app") or {}
    inference = base_cfg.get("inference") or {}
    realtime = base_cfg.get("realtime") or {}
    max_upload_mb = _number(app_cfg.get("max_upload_mb", 200), "max_upload_mb", positive=True)
    max_bytes = max(1, int(max_upload_mb * 1024 * 1024))
    app.config["MAX_CONTENT_LENGTH"] = max_bytes + 1024 * 1024
    defaults = {
        "frame_stride": _integer(inference.get("frame_stride") or 1, "frame_stride", 1, 300),
        "buffer_ahead_sec": _number(
            realtime.get("buffer_ahead_sec", inference.get("buffer_ahead_sec", 5.0)),
            "buffer_ahead_sec",
        ),
        "playback_rate": _number(
            realtime.get("playback_rate", realtime.get("video_playback_rate", 1.0)),
            "playback_rate", positive=True,
        ),
    }
    restore_fakes: Callable[[], None] | None = None
    if fake:
        restore_fakes, _ = install_fakes()
    detectors: dict[str, Any] = {}
    detector_lock = threading.Lock()

    def get_cached_detector(model_name: str) -> Any:
        """Nạp detector một lần cho mỗi model dưới khóa."""
        with detector_lock:
            if model_name not in detectors:
                cfg = resolve_config(model_name, runtime, overrides)
                if fake:
                    detectors[model_name] = fake_detector_factory(model_name, cfg)
                else:
                    from ts_alert.pipelines import get_detector

                    detectors[model_name] = get_detector(model_name, cfg)
            return detectors[model_name]

    video_manager = VideoSessionManager(
        store=store, cfg=resolve_config("yolo", runtime, overrides),
        detector_provider=get_cached_detector, outputs_dir=outputs_dir,
        tts_synthesizer=_fake_synthesize if fake else None,
    )
    lifecycle_lock = threading.RLock()
    workers: list[threading.Thread] = []
    metadata: dict[int, dict[str, Any]] = {}
    closed = False

    def shutdown() -> None:
        """Ngừng nhận việc, chờ worker kết thúc rồi khôi phục hậu xử lý."""
        nonlocal closed
        with lifecycle_lock:
            if closed:
                return
            closed = True
            pending = tuple(workers)
        try:
            video_manager.shutdown(wait=True)
            for worker in pending:
                if worker is not threading.current_thread():
                    worker.join()
        finally:
            if restore_fakes is not None:
                restore_fakes()

    app.extensions["tsd"] = {
        "store": store, "video_manager": video_manager, "cfg": base_cfg,
        "outputs_dir": outputs_dir, "uploads_dir": uploads_dir,
        "fake": fake, "sync": sync, "shutdown": shutdown,
        "restore_fakes": restore_fakes,
    }

    def require_job(job_id: int) -> dict[str, Any]:
        """Tra cứu job hoặc trả lỗi không tìm thấy."""
        job = store.get_job(job_id)
        if job is None:
            abort(404, description="Không tìm thấy job.")
        return dict(job)

    def serialize(job: Mapping[str, Any]) -> dict[str, Any]:
        """Bổ sung metadata, URL và trạng thái video hiện hành."""
        data = dict(job)
        for ts_key in ("created_at", "finished_at"):
            if ts_key in data:
                data[ts_key] = _as_epoch(data[ts_key])
        job_id = int(data["id"])
        with lifecycle_lock:
            options = dict(metadata.get(job_id, {}))
        data.update(defaults)
        data.update(options)
        live = video_manager.get_status(job_id)
        if live is not None:
            data.update(live)
            data["progress"] = {
                "stage": live["status"],
                "percent": live["progress_pct"],
                "frames_done": max(0, live["frame_index"] + 1),
                "frame_count": live["total_frames"],
                "fps": live["fps"],
                "unique_sign_count": live["unique_sign_count"],
                "voice_play_count": live["voice_play_count"],
                "dropped_frames": live["dropped_frames"],
            }
        data["job_id"] = job_id
        data.setdefault("input_name", Path(str(data.get("input_path", ""))).name)
        data["status_url"] = url_for("get_job", job_id=job_id)
        data["source_url"] = url_for("job_source", job_id=job_id)
        for name in ("events", "playback", "cancel"):
            data[f"{name}_url"] = (
                url_for(f"job_{name}", job_id=job_id)
                if data.get("input_type") == "video" else None
            )
        if _contained_file(data.get("output_path"), outputs_dir):
            data["result_url"] = url_for("job_result", job_id=job_id)
            data["download_url"] = data["result_url"]
        elif data.get("input_type") == "video" and data.get("status") == "done":
            data["result_url"] = url_for("job_source", job_id=job_id)
            data["download_url"] = None
        else:
            data["result_url"] = None
            data["download_url"] = None
        return data

    def serve(value: str | Path | None, root: Path) -> Response:
        """Gửi file thuộc thư mục cho phép, hỗ trợ HTTP Range."""
        path = _contained_file(value, root)
        if path is None:
            abort(404, description="File không tồn tại hoặc nằm ngoài thư mục cho phép.")
        return send_file(path, conditional=True)

    def run_image(job_id: int, saved: Path, model: str, cfg: dict[str, Any]) -> None:
        """Xử lý ảnh và ghi nhận cả lỗi xảy ra khi khởi tạo detector."""
        try:
            process_media(
                saved, model_name=model, cfg=cfg, repo=store, job_id=job_id,
                detector=get_cached_detector(model), out_dir=outputs_dir,
            )
        except Exception as exc:
            app.logger.exception("Xử lý ảnh thất bại: job %s", job_id)
            store.fail_job(job_id, f"{type(exc).__name__}: {exc}")

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_: RequestEntityTooLarge) -> tuple[Response, int]:
        """Trả lỗi JSON khi request hoặc file vượt giới hạn."""
        return jsonify(error=f"File vượt giới hạn {max_upload_mb:g} MB."), 413

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException) -> tuple[Response, int]:
        """Chuẩn hóa lỗi HTTP thành JSON."""
        return jsonify(error=exc.description), exc.code or 500

    @app.get("/")
    def index() -> str:
        """Hiển thị giao diện chính."""
        return render_template("index.html", default_frame_stride=defaults["frame_stride"])

    @app.get("/api/health")
    def health() -> Response:
        """Trả cấu hình công khai và trạng thái dịch vụ."""
        return jsonify(
            status="ok", models=list(MODEL_NAMES), default_model=MODEL_NAMES[0],
            fake=fake, fake_mode=fake, store=store_name, accept=ACCEPT_EXT,
            image_ext=sorted(IMAGE_EXT), video_ext=sorted(VIDEO_EXT),
            max_upload_mb=max_upload_mb, **defaults,
            realtime={
                "buffer_ahead_sec": defaults["buffer_ahead_sec"],
                "video_playback_rate": defaults["playback_rate"],
                "tts": {
                    "playback_rate": float(realtime.get("tts_playback_rate", 1.8)),
                    "cutoff_on_pass": bool(realtime.get("tts_cutoff_on_pass", True)),
                    "cutoff_grace_sec": float(realtime.get("tts_cutoff_grace_sec", 0.25)),
                    "cache_enabled": bool(
                        ((base_cfg.get("postprocess") or {}).get("tts") or {}).get("cache_enabled", True)
                    ),
                },
            },
        )

    @app.post("/api/jobs")
    def create_job() -> tuple[Response, int]:
        """Kiểm tra upload và khởi chạy pipeline ảnh hoặc phiên video."""
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            abort(400, description="Thiếu file upload.")
        orig_name = upload.filename
        extension = Path(orig_name).suffix.lower()
        if extension not in ACCEPT_EXT:
            abort(400, description="Định dạng file không được hỗ trợ.")
        stem = secure_filename(Path(orig_name).stem) or "upload"
        model = (
            request.form.get("model")
            or request.form.get("model_name")
            or "yolo"
        ).strip()
        if model not in MODEL_NAMES:
            abort(400, description="Model không hợp lệ.")
        raw_stride = request.form.get("frame_stride")
        raw_rate = request.form.get("playback_rate")
        raw_buffer = request.form.get("buffer_ahead_sec")
        options = {
            "frame_stride": _integer(
                raw_stride if raw_stride not in (None, "") else defaults["frame_stride"],
                "frame_stride", 1, 300,
            ),
            "playback_rate": _number(
                raw_rate if raw_rate not in (None, "") else defaults["playback_rate"],
                "playback_rate", positive=True,
            ),
            "buffer_ahead_sec": _number(
                raw_buffer if raw_buffer not in (None, "") else defaults["buffer_ahead_sec"],
                "buffer_ahead_sec",
            ),
        }
        saved = uploads_dir / f"{uuid.uuid4().hex[:8]}_{stem}{extension}"
        try:
            size = 0
            with saved.open("xb") as destination:
                while chunk := upload.stream.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise RequestEntityTooLarge()
                    destination.write(chunk)
            if size == 0:
                abort(400, description="File upload rỗng.")
        except Exception:
            saved.unlink(missing_ok=True)
            raise
        input_type = "image" if extension in IMAGE_EXT else "video"
        with lifecycle_lock:
            if closed:
                saved.unlink(missing_ok=True)
                abort(503, description="Server đang dừng.")
            job_id = store.create_job(input_type, str(saved), model)
            metadata[job_id] = {"input_name": upload.filename, **options}
            try:
                if input_type == "video":
                    video_manager.start_session(job_id, saved, model, sync=sync, **options)
                else:
                    img_cfg = copy.deepcopy(resolve_config(model, runtime, overrides))
                    img_cfg.setdefault("inference", {})["frame_stride"] = options["frame_stride"]
                    if sync:
                        run_image(job_id, saved, model, img_cfg)
                    else:
                        worker = threading.Thread(
                            target=run_image, args=(job_id, saved, model, img_cfg), daemon=True,
                        )
                        worker.start()
                        workers.append(worker)
            except Exception as exc:
                store.fail_job(job_id, f"{type(exc).__name__}: {exc}")
                app.logger.exception("Không khởi chạy được job %s", job_id)
                abort(500, description="Không khởi chạy được tác vụ.")
        return jsonify(serialize(require_job(job_id))), 202

    @app.get("/api/jobs")
    def list_jobs() -> Response:
        """Liệt kê job với phân trang và bộ lọc."""
        limit = _integer(request.args.get("limit", 20), "limit", 1)
        offset = _integer(request.args.get("offset", 0), "offset", 0)
        model, status = request.args.get("model_name"), request.args.get("status")
        if model is not None and model not in MODEL_NAMES:
            abort(400, description="Model không hợp lệ.")
        if status is not None and status not in {"queued", "processing", "done", "failed"}:
            abort(400, description="Trạng thái không hợp lệ.")
        return jsonify([
            serialize(job) for job in store.get_jobs(
                limit=limit, offset=offset, model_name=model, status=status,
            )
        ])

    @app.get("/api/jobs/<int:job_id>")
    def get_job(job_id: int) -> Response:
        """Trả chi tiết job cùng tiến độ video hiện tại."""
        return jsonify(serialize(require_job(job_id)))

    @app.get("/api/jobs/<int:job_id>/detections")
    def detections(job_id: int) -> Response:
        """Trả các detection đã lưu của job, chuẩn hóa bbox dạng [x1, y1, x2, y2]."""
        require_job(job_id)
        rows = []
        for row in store.get_detections(job_id):
            item = dict(row)
            if "bbox" not in item and all(k in item for k in ("x1", "y1", "x2", "y2")):
                item["bbox"] = [
                    float(item["x1"]), float(item["y1"]),
                    float(item["x2"]), float(item["y2"]),
                ]
            rows.append(item)
        return jsonify(rows)

    @app.get("/api/jobs/<int:job_id>/voice-events")
    def voice_events(job_id: int) -> Response:
        """Bổ sung vị trí và URL âm thanh cho các sự kiện giọng nói."""
        require_job(job_id)
        positions = {d["id"]: d.get("position") or "front" for d in store.get_detections(job_id)}
        return jsonify([
            {
                **event, "position": positions.get(event.get("detection_id"), "front"),
                "audio_url": url_for("voice_audio", job_id=job_id, event_id=event["id"]),
            }
            for event in store.get_voice_events(job_id)
        ])

    @app.get("/api/jobs/<int:job_id>/voice-events/<int:event_id>/audio")
    def voice_audio(job_id: int, event_id: int) -> Response:
        """Phục vụ âm thanh của sự kiện thuộc đúng job."""
        require_job(job_id)
        for event in store.get_voice_events(job_id):
            if event["id"] == event_id:
                return serve(event.get("audio_path"), outputs_dir)
        abort(404, description="Không tìm thấy sự kiện giọng nói.")

    @app.get("/api/jobs/<int:job_id>/runtime-audio/<alert_id>")
    def runtime_audio(job_id: int, alert_id: str) -> Response:
        """Phục vụ file âm thanh đã đăng ký trong phiên video."""
        require_job(job_id)
        return serve(video_manager.get_audio_path(job_id, alert_id), outputs_dir)

    @app.get("/api/jobs/<int:job_id>/result")
    def job_result(job_id: int) -> Response:
        """Phục vụ file kết quả bên trong outputs_dir."""
        return serve(require_job(job_id).get("output_path"), outputs_dir)

    @app.get("/api/jobs/<int:job_id>/source")
    def job_source(job_id: int) -> Response:
        """Phục vụ file upload gốc bên trong uploads_dir."""
        return serve(require_job(job_id).get("input_path"), uploads_dir)

    @app.get("/api/jobs/<int:job_id>/events")
    def job_events(job_id: int) -> Response:
        """Phát lịch sử và sự kiện mới của phiên video bằng SSE."""
        if not video_manager.has_session(job_id):
            abort(404, description="Không tìm thấy phiên video.")
        return Response(
            stream_with_context(video_manager.iter_sse(job_id)),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/jobs/<int:job_id>/playback")
    def job_playback(job_id: int) -> Response:
        """Kiểm tra heartbeat và cập nhật trạng thái trình phát."""
        if not video_manager.has_session(job_id):
            abort(404, description="Không tìm thấy phiên video.")
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="Cần JSON object.")
        options: dict[str, Any] = {}
        for name in ("playing", "seek"):
            if name in payload:
                if not isinstance(payload[name], bool):
                    abort(400, description=f"{name} phải là boolean.")
                options[name] = payload[name]
        if "seeked" in payload and "seek" not in options:
            if not isinstance(payload["seeked"], bool):
                abort(400, description="seeked phải là boolean.")
            options["seek"] = payload["seeked"]
        for name in ("playback_rate", "buffer_ahead_sec"):
            if name in payload:
                options[name] = _number(payload[name], name, positive=name == "playback_rate")
        current = video_manager.get_status(job_id)
        if current is None:
            abort(404, description="Không tìm thấy phiên video.")
        raw_ts = payload.get("timestamp_sec", current.get("playback_time", 0.0))
        timestamp = _number(raw_ts, "timestamp_sec")
        state = video_manager.update_playback(job_id, timestamp, **options)
        if state is None:
            abort(404, description="Không tìm thấy phiên video.")
        return jsonify(state)

    @app.post("/api/jobs/<int:job_id>/cancel")
    def job_cancel(job_id: int) -> Response:
        """Yêu cầu hủy phiên video; gọi lặp lại vẫn thành công."""
        require_job(job_id)
        return jsonify(ok=True, job_id=job_id, cancelled=video_manager.cancel_session(job_id))

    return app


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho server Flask."""
    parser = argparse.ArgumentParser(description="VN-TSD-Voice-Alert")
    parser.add_argument("--store", choices=("sqlite", "memory"), default="sqlite")
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--runtime", default=None)
    return parser.parse_args(argv)


def main() -> None:
    """Chạy server và thu hồi worker khi thoát."""
    args = parse_args()
    app = create_app(store_kind=args.store, fake=args.fake, runtime=args.runtime)
    app_cfg = app.extensions["tsd"]["cfg"].get("app") or {}
    try:
        app.run(
            host=args.host or app_cfg.get("host", "127.0.0.1"),
            port=args.port if args.port is not None else app_cfg.get("port", 5000),
            threaded=True, use_reloader=False,
        )
    finally:
        app.extensions["tsd"]["shutdown"]()


if __name__ == "__main__":
    main()
