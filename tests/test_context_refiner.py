"""Kiểm thử unit test cho module ma trận ngữ cảnh và ContextRefiner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ts_alert.data.helpers.context import (
    compute_cooccurrence_matrix,
    plot_cooccurrence_heatmap,
    save_context_artifacts,
)
from ts_alert.postprocess.context_refiner import ContextRefiner
from ts_alert.types import Detection


def test_compute_cooccurrence_matrix_logic(tmp_path: Path) -> None:
    """Kiểm tra logic tính ma trận đồng xuất hiện, phân bố box và làm trơn Laplace."""
    # 3 ảnh:
    # img1: 2 box class 0, 1 box class 1 (class 0 chỉ tính 1 lần cho ảnh này) -> [0, 1]
    # img2: 1 box class 1, 1 box class 2 -> [1, 2]
    # img3: 1 box class 0 -> [0]
    train_stems = {
        "img1": [0, 0, 1],  # 3 boxes, 2 unique classes (0, 1)
        "img2": [1, 2],     # 2 boxes, 2 unique classes (1, 2)
        "img3": [0],        # 1 box, 1 unique class (0)
        "img4": [],         # empty image
    }
    num_classes = 4
    class_names = ["Sign_0", "Sign_1", "Sign_2", "Sign_3"]

    matrix, prob_matrix, meta = compute_cooccurrence_matrix(
        train_stems,
        num_classes=num_classes,
        smoothing_alpha=1.0,
        class_names=class_names,
    )

    # 1. Kích thước
    assert matrix.shape == (4, 4)
    assert prob_matrix.shape == (4, 4)

    # 2. Tần suất từng class trên đường chéo:
    # class 0 xuất hiện ở img1, img3 -> 2
    # class 1 xuất hiện ở img1, img2 -> 2
    # class 2 xuất hiện ở img2 -> 1
    # class 3 xuất hiện ở 0 ảnh -> 0
    assert matrix[0, 0] == 2
    assert matrix[1, 1] == 2
    assert matrix[2, 2] == 1
    assert matrix[3, 3] == 0

    # 3. Đồng xuất hiện ngoài đường chéo (đối xứng):
    # (0, 1): xuất hiện ở img1 -> 1
    assert matrix[0, 1] == 1 and matrix[1, 0] == 1
    # (1, 2): xuất hiện ở img2 -> 1
    assert matrix[1, 2] == 1 and matrix[2, 1] == 1
    # (0, 2): không cùng xuất hiện ảnh nào -> 0
    assert matrix[0, 2] == 0 and matrix[2, 0] == 0

    # 4. Phân bố box
    assert meta["bbox_count_distribution"]["1"] == 1  # img3
    assert meta["bbox_count_distribution"]["2"] == 1  # img2
    assert meta["bbox_count_distribution"]["3"] == 1  # img1
    assert meta["bbox_count_distribution"]["4"] == 0
    assert meta["bbox_count_distribution"]["5+"] == 0
    assert meta["num_empty_images"] == 1
    assert meta["total_bounding_boxes"] == 6

    # 5. Xác suất Laplace smoothing: P[i, j] = (C[i, j] + alpha) / (N[j] + alpha * num_classes)
    # Với j = 0: N[0] = 2, alpha = 1.0, num_classes = 4 -> mẫu = 2 + 4 = 6
    # P[1, 0] = (C[1, 0] + 1) / 6 = (1 + 1) / 6 = 2/6 = 1/3
    assert pytest.approx(prob_matrix[1, 0], rel=1e-5) == 2.0 / 6.0
    # P[2, 0] = (C[2, 0] + 1) / 6 = (0 + 1) / 6 = 1/6
    assert pytest.approx(prob_matrix[2, 0], rel=1e-5) == 1.0 / 6.0


def test_save_and_plot_artifacts(tmp_path: Path) -> None:
    """Kiểm tra lưu các artifact NPY, JSON và heatmap PNG."""
    matrix = np.array([[5, 2], [2, 3]], dtype=np.int64)
    prob = np.array([[0.7, 0.3], [0.3, 0.5]], dtype=np.float64)
    meta = {
        "num_images": 5,
        "num_classes": 2,
        "total_bounding_boxes": 10,
        "bbox_count_distribution": {"1": 2, "2": 3, "3": 0, "4": 0, "5+": 0},
        "class_frequencies": [5, 3],
        "smoothing_alpha": 1.0,
        "conditional_probability_orientation": "row_given_column",
        "top_cooccurring_pairs": [],
    }
    names = ["Sign_A", "Sign_B"]

    paths = save_context_artifacts(
        tmp_path,
        matrix,
        prob,
        meta,
        class_names=names,
    )

    assert paths["cooccurrence_matrix"].is_file()
    assert paths["prob_matrix"].is_file()
    assert paths["metadata"].is_file()
    assert paths["heatmap"].is_file()

    loaded_mat = np.load(paths["cooccurrence_matrix"])
    assert np.array_equal(loaded_mat, matrix)

    loaded_prob = np.load(paths["prob_matrix"])
    assert np.array_equal(loaded_prob, prob)

    loaded_meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert loaded_meta["class_names"] == names


def test_context_refiner_single_detection(tmp_path: Path) -> None:
    """Nếu chỉ có một detection trong ảnh, giữ nguyên 100% không đổi."""
    matrix = np.array([[10, 5], [5, 10]], dtype=np.int64)
    prob = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    meta = {
        "num_classes": 2,
        "class_frequencies": [10, 10],
        "smoothing_alpha": 1.0,
        "conditional_probability_orientation": "row_given_column",
    }
    save_context_artifacts(tmp_path, matrix, prob, meta, class_names=["A", "B"])

    refiner = ContextRefiner(
        matrix_path=tmp_path / "context_matrix.npy",
        prob_matrix_path=tmp_path / "context_prob_matrix.npy",
        meta_path=tmp_path / "context_meta.json",
        lambda_context=0.30,
        min_context_conf=0.40,
    )
    assert refiner.enabled

    single_det: list[Detection] = [
        {
            "bbox": [10, 10, 50, 50],
            "label": "A",
            "class_id": 0,
            "confidence": 0.85,
            "candidates": [
                {"class_id": 0, "label": "A", "confidence": 0.85},
                {"class_id": 1, "label": "B", "confidence": 0.60},
            ],
        }
    ]

    refined = refiner.refine(single_det)
    assert len(refined) == 1
    assert refined[0]["class_id"] == 0
    assert refined[0]["confidence"] == 0.85
    assert refined[0]["label"] == "A"


def test_context_refiner_no_reliable_context(tmp_path: Path) -> None:
    """Nếu các detection khác đều có confidence < min_context_conf, giữ nguyên."""
    matrix = np.array([[10, 8], [8, 10]], dtype=np.int64)
    prob = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    meta = {
        "num_classes": 2,
        "class_frequencies": [10, 10],
        "smoothing_alpha": 1.0,
        "conditional_probability_orientation": "row_given_column",
    }
    save_context_artifacts(tmp_path, matrix, prob, meta, class_names=["A", "B"])

    refiner = ContextRefiner(
        matrix_path=tmp_path / "context_matrix.npy",
        prob_matrix_path=tmp_path / "context_prob_matrix.npy",
        meta_path=tmp_path / "context_meta.json",
        lambda_context=0.30,
        min_context_conf=0.50,
    )

    dets: list[Detection] = [
        {
            "bbox": [10, 10, 50, 50],
            "label": "A",
            "class_id": 0,
            "confidence": 0.35,  # < 0.50
        },
        {
            "bbox": [100, 100, 150, 150],
            "label": "B",
            "class_id": 1,
            "confidence": 0.30,  # < 0.50
        },
    ]

    refined = refiner.refine(dets)
    # Không có detection nào đạt min_context_conf -> giữ nguyên
    assert refined[0]["class_id"] == 0 and refined[0]["confidence"] == 0.35
    assert refined[1]["class_id"] == 1 and refined[1]["confidence"] == 0.30


def test_context_refiner_resolves_ambiguity(tmp_path: Path) -> None:
    """Kiểm tra ngữ cảnh mạnh từ biển báo đáng tin cậy giúp phân giải nhãn mơ hồ.

    Tình huống:
    - Detection 0 là biển báo ngữ cảnh rất rõ ràng: Class 2 (Đi về bên phải) với conf = 0.95.
    - Detection 1 là biển báo hơi mờ:
      Candidate 1: Class 0 (Cấm đi ngược chiều) với conf = 0.42.
      Candidate 2: Class 1 (Giới hạn tốc độ) với conf = 0.40.
    - Trong ma trận ngữ cảnh thực tế: Class 2 thường xuyên đi kèm Class 0 (Cấm ngược chiều),
      nhưng hầu như không đi kèm Class 1.
    -> ContextRefiner củng cố Class 0 vượt trội so với Class 1.
    """
    # 3 classes: 0, 1, 2
    # Matrix:
    # Class 0 và 2 đồng xuất hiện 100 lần!
    # Class 1 và 2 đồng xuất hiện 0 lần.
    matrix = np.array(
        [
            [100, 5, 100],  # 0
            [5, 50, 0],     # 1
            [100, 0, 100],  # 2
        ],
        dtype=np.int64,
    )
    # Conditional probability P[i | j]
    prob = np.array(
        [
            [0.50, 0.05, 0.85],  # P(0|0), P(0|1), P(0|2)=0.85 (rất cao)
            [0.05, 0.50, 0.01],  # P(1|0), P(1|1), P(1|2)=0.01 (rất thấp)
            [0.45, 0.01, 0.50],  # P(2|0), P(2|1), P(2|2)
        ],
        dtype=np.float64,
    )
    meta = {
        "num_classes": 3,
        "class_frequencies": [100, 50, 100],
        "smoothing_alpha": 1.0,
        "conditional_probability_orientation": "row_given_column",
    }
    class_names = ["CamNguocChieu", "TocDo", "BenPhai"]
    save_context_artifacts(
        tmp_path, matrix, prob, meta, class_names=class_names
    )

    refiner = ContextRefiner(
        matrix_path=tmp_path / "context_matrix.npy",
        prob_matrix_path=tmp_path / "context_prob_matrix.npy",
        meta_path=tmp_path / "context_meta.json",
        lambda_context=0.30,
        min_context_conf=0.50,
        damping_beta=5.0,
    )

    # Đưa vào 2 detections:
    # Det 0: Class 2 với conf 0.95 (làm ngữ cảnh đáng tin cậy)
    # Det 1: mơ hồ giữa Class 0 (0.42) và Class 1 (0.40)
    dets: list[Detection] = [
        {
            "bbox": [10, 10, 50, 50],
            "label": "BenPhai",
            "class_id": 2,
            "confidence": 0.95,
        },
        {
            "bbox": [100, 100, 150, 150],
            "label": "TocDo",
            "class_id": 1,
            "confidence": 0.40,
            "candidates": [
                {"class_id": 1, "label": "TocDo", "confidence": 0.40},
                {"class_id": 0, "label": "CamNguocChieu", "confidence": 0.38},
            ],
        },
    ]

    refined = refiner.refine(dets)

    # Det 1 ban đầu class 1 dẫn đầu (0.40 vs 0.38).
    # Nhưng Class 0 có sự hỗ trợ ngữ cảnh mạnh mẽ từ Class 2 (0.85 vs 0.01).
    # Do đó, sau khi tinh chỉnh, Class 0 phải vượt lên vị trí số 1!
    det1 = refined[1]
    assert det1["class_id"] == 0
    assert det1["label"] == "CamNguocChieu"
    assert det1["confidence"] > 0.40


def test_context_refiner_damping_on_rare_pairs(tmp_path: Path) -> None:
    """Kiểm tra hệ số giảm chấn damping_beta làm suy giảm tác động của cặp ít mẫu."""
    # Class 0 và 1 chỉ đồng xuất hiện 1 lần (cặp rất hiếm)
    matrix = np.array([[10, 1], [1, 10]], dtype=np.int64)
    prob = np.array([[0.5, 0.4], [0.4, 0.5]], dtype=np.float64)
    meta = {
        "num_classes": 2,
        "class_frequencies": [10, 10],
        "smoothing_alpha": 1.0,
        "conditional_probability_orientation": "row_given_column",
    }
    save_context_artifacts(tmp_path, matrix, prob, meta, class_names=["A", "B"])

    # Với damping_beta = 50.0 (giảm chấn cực mạnh):
    # w = 1 / (1 + 50) = 0.0196 -> gần như chuyển hoàn toàn về prior
    refiner_damped = ContextRefiner(
        matrix_path=tmp_path / "context_matrix.npy",
        prob_matrix_path=tmp_path / "context_prob_matrix.npy",
        meta_path=tmp_path / "context_meta.json",
        lambda_context=0.50,
        damping_beta=50.0,
    )

    refiner_undamped = ContextRefiner(
        matrix_path=tmp_path / "context_matrix.npy",
        prob_matrix_path=tmp_path / "context_prob_matrix.npy",
        meta_path=tmp_path / "context_meta.json",
        lambda_context=0.50,
        damping_beta=0.0,
    )

    dets_damped: list[Detection] = [
        {"bbox": [0, 0, 10, 10], "label": "A", "class_id": 0, "confidence": 0.8},
        {"bbox": [20, 20, 30, 30], "label": "B", "class_id": 1, "confidence": 0.5},
    ]
    dets_undamped = [dict(d) for d in dets_damped]

    res_damped = refiner_damped.refine(dets_damped)
    res_undamped = refiner_undamped.refine(dets_undamped)

    # Kết quả khi giảm chấn khác biệt và an toàn hơn (sát với prior)
    assert res_damped[1]["confidence"] != res_undamped[1]["confidence"]


def test_context_refiner_passthrough_on_missing_files() -> None:
    """Khi không tìm thấy file ma trận, ContextRefiner chạy passthrough không báo lỗi."""
    refiner = ContextRefiner(
        matrix_path="non_existent_matrix.npy",
        prob_matrix_path="non_existent_prob.npy",
        meta_path="non_existent_meta.json",
    )
    assert not refiner.enabled

    dets: list[Detection] = [
        {"bbox": [0, 0, 10, 10], "label": "A", "class_id": 0, "confidence": 0.9},
        {"bbox": [20, 20, 30, 30], "label": "B", "class_id": 1, "confidence": 0.8},
    ]
    res = refiner.refine(dets)
    assert res[0]["confidence"] == 0.9
    assert res[1]["confidence"] == 0.8


def _write_strong_pair_artifacts(art_dir: Path) -> None:
    """Tạo ma trận ngữ cảnh có cặp (0, 2) đồng xuất hiện rất mạnh."""
    art_dir.mkdir(parents=True, exist_ok=True)
    counts = np.array(
        [
            [50.0, 0.0, 50.0],
            [0.0, 50.0, 0.0],
            [50.0, 0.0, 50.0],
        ],
        dtype=np.float64,
    )
    probs = np.array(
        [
            [1.0, 0.01, 0.98],
            [0.01, 1.0, 0.01],
            [0.98, 0.01, 1.0],
        ],
        dtype=np.float64,
    )
    np.save(art_dir / "context_matrix.npy", counts)
    np.save(art_dir / "context_prob_matrix.npy", probs)
    (art_dir / "context_meta.json").write_text(
        json.dumps(
            {
                "num_classes": 3,
                "class_names": ["Sign_0", "Sign_1", "Sign_2"],
                "smoothing_alpha": 1.0,
            }
        ),
        encoding="utf-8",
    )


def test_build_context_refiner_enabled_and_disabled(tmp_path: Path) -> None:
    """Kiểm tra factory build_context_refiner bật/tắt đúng theo inference.context."""
    from ts_alert.postprocess.context_refiner import build_context_refiner

    _write_strong_pair_artifacts(tmp_path)
    cfg_on = {
        "inference": {
            "context": {
                "enabled": True,
                "matrix_dir": str(tmp_path),
                "lambda_context": 0.25,
                "min_context_conf": 0.40,
                "damping_beta": 5.0,
            }
        }
    }
    refiner = build_context_refiner(cfg_on)
    assert refiner is not None and refiner.enabled is True

    cfg_off = {"inference": {"context": {"enabled": False, "matrix_dir": str(tmp_path)}}}
    assert build_context_refiner(cfg_off) is None


def test_realtime_service_refine_raw_reranks_without_mutating(tmp_path: Path) -> None:
    """Kiểm tra luồng realtime áp dụng ContextRefiner mà không làm biến đổi đầu vào."""
    from ts_alert.postprocess.context_refiner import build_context_refiner
    from ts_alert.runtime.realtime_service import RealtimeSessionManager

    _write_strong_pair_artifacts(tmp_path)
    refiner = build_context_refiner(
        {
            "inference": {
                "context": {
                    "enabled": True,
                    "matrix_dir": str(tmp_path),
                    "lambda_context": 0.40,
                    "min_context_conf": 0.40,
                    "damping_beta": 1.0,
                }
            }
        }
    )
    raw = [
        {"bbox": [0, 0, 20, 20], "class_id": 0, "label": "Sign_0", "confidence": 0.90},
        {
            "bbox": [30, 0, 50, 20],
            "class_id": 1,
            "label": "Sign_1",
            "confidence": 0.55,
            "candidates": [
                {"class_id": 1, "label": "Sign_1", "confidence": 0.55},
                {"class_id": 2, "label": "Sign_2", "confidence": 0.52},
            ],
        },
        "invalid_entry",
    ]
    refined = RealtimeSessionManager._refine_raw(raw, refiner)
    # Ứng viên lớp 2 đồng xuất hiện mạnh với lớp 0 nên vượt lên thành top-1
    assert refined[1]["class_id"] == 2
    assert refined[1]["label"] == "Sign_2"
    # Đầu vào gốc không bị mutate và phần tử sai định dạng được giữ nguyên cho _sanitize lọc
    assert raw[1]["class_id"] == 1
    assert refined[2] == "invalid_entry"


def test_synchronized_pipeline_applies_context_refiner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra SynchronizedPipeline tinh chỉnh ngữ cảnh khi bật và bỏ qua khi tắt."""
    from app.store_memory import InMemoryStore
    from ts_alert.runtime.synchronized_processor import (
        SynchronizedPipeline,
        VoiceAlertManager,
    )

    _write_strong_pair_artifacts(tmp_path)

    def _fake_synth(text: str, out_path: Path, cfg: dict) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ID3dummy")
        return p

    monkeypatch.setattr("ts_alert.postprocess.tts.synthesize", _fake_synth)

    class _PairDetector:
        def predict(self, frame: np.ndarray) -> list[Detection]:
            return [
                {"bbox": [5.0, 5.0, 25.0, 25.0], "class_id": 0, "label": "Sign_0", "confidence": 0.90},
                {
                    "bbox": [50.0, 5.0, 70.0, 25.0],
                    "class_id": 1,
                    "label": "Sign_1",
                    "confidence": 0.55,
                    "candidates": [
                        {"class_id": 1, "label": "Sign_1", "confidence": 0.55},
                        {"class_id": 2, "label": "Sign_2", "confidence": 0.52},
                    ],
                },
            ]

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    classes = {0: "Sign_0", 1: "Sign_1", 2: "Sign_2"}

    store_on = InMemoryStore()
    job_on = store_on.create_job("video", "v.mp4", "yolo")
    cfg_on = {
        "tts": {"engine": "mock"},
        "inference": {
            "context": {
                "enabled": True,
                "matrix_dir": str(tmp_path),
                "lambda_context": 0.40,
                "min_context_conf": 0.40,
                "damping_beta": 1.0,
            }
        },
    }
    pipe_on = SynchronizedPipeline(_PairDetector(), cfg_on, classes, store_on, tmp_path / "a1")
    vm_on = VoiceAlertManager(cfg_on, classes, store_on, tmp_path / "a1", job_on, 1)
    sync_on, _ = pipe_on._process_frame(frame, 0, 0.0, 10.0, 50.0, job_on, vm_on)
    assert sync_on.detections[1]["class_id"] == 2

    store_off = InMemoryStore()
    job_off = store_off.create_job("video", "v.mp4", "yolo")
    cfg_off = {"tts": {"engine": "mock"}, "inference": {"context": {"enabled": False, "matrix_dir": str(tmp_path)}}}
    pipe_off = SynchronizedPipeline(_PairDetector(), cfg_off, classes, store_off, tmp_path / "a2")
    vm_off = VoiceAlertManager(cfg_off, classes, store_off, tmp_path / "a2", job_off, 1)
    sync_off, _ = pipe_off._process_frame(frame, 0, 0.0, 10.0, 50.0, job_off, vm_off)
    assert sync_off.detections[1]["class_id"] == 1
