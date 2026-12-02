"""Tinh chỉnh kết quả nhận diện bằng thống kê đồng xuất hiện biển báo."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from ts_alert.types import Detection

LOGGER = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]


class Candidate(TypedDict):
    """Một lớp ứng viên và độ tin cậy tương ứng."""

    class_id: int
    label: str
    confidence: float


class _ContextDetection(Detection, total=False):
    """Mở rộng Detection với danh sách các lớp ứng viên."""

    candidates: list[Candidate]


class ContextRefiner:
    """Tinh chỉnh tối đa ba ứng viên bằng ngữ cảnh từ các detection khác.

    ``candidates`` gồm các dict có ``class_id``, ``confidence`` và ``label``.
    Chấp nhận ``score`` thay cho ``confidence`` khi đọc ứng viên.

    ``cfg`` có thể cung cấp đường dẫn artifact và ``class_names`` dự phòng.
    Tham số đường dẫn truyền trực tiếp được ưu tiên hơn cấu hình.

    Artifact thiếu hoặc không hợp lệ sẽ bật chế độ passthrough. Khi thiếu
    metadata, sử dụng đường chéo ma trận và smoothing_alpha mặc định 1.0.

    Các phương thức refine cập nhật detection tại chỗ và trả lại danh sách
    đầu vào. Ngữ cảnh luôn lấy từ dữ liệu trước khi tinh chỉnh.
    """

    def __init__(
        self,
        matrix_path: str | Path | None = None,
        prob_matrix_path: str | Path | None = None,
        meta_path: str | Path | None = None,
        lambda_context: float = 0.25,
        min_context_conf: float = 0.40,
        damping_beta: float = 5.0,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        """Kiểm tra tham số, nạp artifact và xây dựng phân phối prior."""
        self.lambda_context = self._number(
            lambda_context, "lambda_context", upper=1.0
        )
        self.min_context_conf = self._number(
            min_context_conf, "min_context_conf", upper=1.0
        )
        self.damping_beta = self._number(damping_beta, "damping_beta")

        self.cooccurrence_matrix: FloatArray = np.empty((0, 0))
        self.prob_matrix: FloatArray = np.empty((0, 0))
        self.prior: FloatArray = np.empty(0)
        self.metadata: dict[str, Any] = {}
        self.class_names: list[str] = []
        self.enabled = False

        options = dict(cfg or {})
        root = Path(__file__).resolve().parents[2]
        custom_dir = (
            options.get("matrix_dir")
            or (options.get("context") or {}).get("matrix_dir")
            or (options.get("inference") or {}).get("context", {}).get("matrix_dir")
            or (options.get("paths") or {}).get("context_dir")
        )
        directories = [
            Path(custom_dir).resolve() if custom_dir else None,
            root / "models" / "context",
            root / "data" / "processed",
            root / "outputs" / "context",
        ]
        directories = [d for d in directories if d is not None]

        count_path = self._find_path(
            matrix_path if matrix_path is not None else options.get("matrix_path"),
            "context_matrix.npy",
            directories,
        )
        # Ưu tiên các artifact cùng thư mục với ma trận đếm.
        companions = (
            [count_path.parent, *directories]
            if count_path is not None
            else directories
        )
        probability_path = self._find_path(
            prob_matrix_path
            if prob_matrix_path is not None
            else options.get("prob_matrix_path"),
            "context_prob_matrix.npy",
            companions,
        )
        metadata_path = self._find_path(
            meta_path if meta_path is not None else options.get("meta_path"),
            "context_meta.json",
            companions,
        )

        if count_path is None or probability_path is None:
            LOGGER.warning(
                "Thiếu ma trận ngữ cảnh; ContextRefiner chạy passthrough."
            )
            return

        try:
            counts = self._load_matrix(count_path)
            probabilities = self._load_matrix(probability_path)

            if counts.shape != probabilities.shape:
                raise ValueError("Hai ma trận phải có cùng kích thước.")
            if np.any(probabilities > 1.0):
                raise ValueError("Ma trận xác suất phải nằm trong [0, 1].")

            metadata = self._load_metadata(metadata_path)
            orientation = metadata.get(
                "conditional_probability_orientation", "row_given_column"
            )
            if orientation != "row_given_column":
                raise ValueError("Ma trận xác suất phải có định hướng P[c|c_j].")

            num_classes = counts.shape[0]
            if metadata.get("num_classes", num_classes) != num_classes:
                raise ValueError("num_classes trong metadata không khớp ma trận.")

            frequencies = np.asarray(
                metadata.get("class_frequencies", np.diag(counts)),
                dtype=np.float64,
            )
            if (
                frequencies.shape != (num_classes,)
                or not np.all(np.isfinite(frequencies))
                or np.any(frequencies < 0)
            ):
                raise ValueError("class_frequencies không hợp lệ.")

            alpha = self._number(
                metadata.get("smoothing_alpha", 1.0), "smoothing_alpha"
            )

            # Chuẩn hóa theo cùng một hệ số để tránh tràn số khi cộng.
            scale = max(float(frequencies.max()), alpha)
            if scale == 0.0:
                raise ValueError(
                    "Không thể tính prior khi mọi tần suất và alpha đều bằng 0."
                )
            weights = frequencies / scale + alpha / scale
            prior = weights / weights.sum()

            names = metadata.get("class_names", options.get("class_names"))
            if names is not None and (
                not isinstance(names, list)
                or len(names) != num_classes
                or any(not isinstance(name, str) for name in names)
            ):
                raise ValueError("class_names phải chứa đúng một tên cho mỗi lớp.")

            self.cooccurrence_matrix = counts
            self.prob_matrix = probabilities
            self.prior = prior
            self.metadata = metadata
            self.class_names = (
                list(names)
                if names is not None
                else [str(index) for index in range(num_classes)]
            )
            self.enabled = True
        except (OSError, ValueError, TypeError, OverflowError, EOFError) as exc:
            LOGGER.warning(
                "Không thể nạp artifact ngữ cảnh; chạy passthrough: %s", exc
            )

    @staticmethod
    def _number(
        value: object,
        name: str,
        *,
        upper: float | None = None,
    ) -> float:
        """Đọc số thực hữu hạn, không âm và kiểm tra giới hạn trên."""
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} phải là số thực.")
        try:
            result = float(cast(Any, value))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} phải là số thực hữu hạn.") from exc

        if (
            not np.isfinite(result)
            or result < 0.0
            or (upper is not None and result > upper)
        ):
            interval = "[0, +∞)" if upper is None else f"[0, {upper}]"
            raise ValueError(f"{name} phải hữu hạn và thuộc {interval}.")
        return result

    @staticmethod
    def _find_path(
        explicit_path: str | Path | None,
        filename: str,
        directories: list[Path],
    ) -> Path | None:
        """Giữ đường dẫn chỉ định hoặc tìm tên tệp trong các thư mục mặc định."""
        if explicit_path is not None:
            return Path(explicit_path).expanduser()
        return next(
            (
                directory / filename
                for directory in directories
                if (directory / filename).is_file()
            ),
            None,
        )

    @staticmethod
    def _load_matrix(path: Path) -> FloatArray:
        """Nạp ma trận vuông, hữu hạn, không âm và chuyển sang float64."""
        loaded = np.load(path, allow_pickle=False)
        if not isinstance(loaded, np.ndarray):
            loaded.close()
            raise ValueError(f"{path}: yêu cầu tệp NPY chứa một ma trận.")

        if (
            loaded.ndim != 2
            or loaded.shape[0] == 0
            or loaded.shape[0] != loaded.shape[1]
            or loaded.dtype.kind not in "iuf"
        ):
            raise ValueError(f"{path}: ma trận phải vuông, không rỗng và chứa số.")

        matrix = np.asarray(loaded, dtype=np.float64)
        if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
            raise ValueError(f"{path}: ma trận phải hữu hạn và không âm.")
        return matrix

    @staticmethod
    def _load_metadata(path: Path | None) -> dict[str, Any]:
        """Nạp metadata JSON; dùng mặc định nếu tệp không tồn tại."""
        if path is None or not path.is_file():
            LOGGER.warning(
                "Thiếu metadata ngữ cảnh; dùng đường chéo và alpha=1.0."
            )
            return {}

        with path.open("r", encoding="utf-8-sig") as stream:
            metadata = json.load(stream)
        if not isinstance(metadata, dict):
            raise ValueError("Metadata ngữ cảnh phải là một JSON object.")
        return metadata

    def _class_id(self, value: object) -> int:
        """Kiểm tra mã lớp nguyên nằm trong phạm vi ma trận."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError("class_id phải là số nguyên.")

        class_id = int(value)
        if not 0 <= class_id < self.prior.size:
            raise ValueError(f"class_id ngoài phạm vi ma trận: {class_id}.")
        return class_id

    def _candidates(self, detection: Detection) -> list[Candidate]:
        """Đọc tối đa ba ứng viên có điểm gốc cao nhất, giữ thứ tự khi hòa."""
        source = cast(Mapping[str, Any], detection)
        raw_candidates = (
            source["candidates"] if "candidates" in source else [source]
        )
        if not isinstance(raw_candidates, list):
            raise ValueError("candidates phải là danh sách.")

        candidates: list[Candidate] = []
        for raw in raw_candidates:
            if not isinstance(raw, Mapping):
                raise ValueError("Mỗi candidate phải là một mapping.")

            class_id = self._class_id(raw.get("class_id"))
            confidence = self._number(
                raw.get("confidence", raw.get("score")),
                "candidate.confidence",
                upper=1.0,
            )
            label = raw.get("label", self.class_names[class_id])
            if not isinstance(label, str):
                raise ValueError("Nhãn candidate phải là chuỗi.")

            candidates.append(
                {
                    "class_id": class_id,
                    "label": label,
                    "confidence": confidence,
                }
            )

        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        return candidates[:3]

    def refine(self, detections: list[Detection]) -> list[Detection]:
        """Tinh chỉnh tại chỗ bằng ngữ cảnh đáng tin cậy từ các detection khác.

        Detection thiếu dữ liệu hợp lệ được giữ nguyên và không được dùng
        làm ngữ cảnh. Khi tổng trọng số ngữ cảnh bằng 0, giữ nguyên detection.
        """
        if (
            len(detections) <= 1
            or self.lambda_context <= 0.0
            or not self.enabled
        ):
            return detections

        # Chụp dữ liệu trước mọi cập nhật để tránh phụ thuộc thứ tự xử lý.
        context: list[tuple[int, int, float]] = []
        for index, detection in enumerate(detections):
            try:
                class_id = self._class_id(detection.get("class_id"))
                score = self._number(
                    detection.get("confidence"), "confidence", upper=1.0
                )
            except ValueError as exc:
                LOGGER.warning("Bỏ qua ngữ cảnh detection %d: %s", index, exc)
                continue
            if score >= self.min_context_conf:
                context.append((index, class_id, score))

        if not context:
            return detections

        updates: list[tuple[int, list[Candidate]]] = []
        for index, detection in enumerate(detections):
            neighbors = [
                (class_id, score)
                for neighbor, class_id, score in context
                if neighbor != index
            ]
            total_score = sum(score for _, score in neighbors)
            if total_score <= 0.0:
                continue

            try:
                candidates = self._candidates(detection)
            except ValueError as exc:
                LOGGER.warning("Giữ nguyên detection %d: %s", index, exc)
                continue

            for candidate in candidates:
                class_id = candidate["class_id"]
                context_score = 0.0

                for neighbor_class, neighbor_score in neighbors:
                    count = float(
                        self.cooccurrence_matrix[class_id, neighbor_class]
                    )
                    # Tương đương C/(C+beta), tránh tràn số tại mẫu số.
                    scale = max(count, self.damping_beta)
                    damping = (
                        (count / scale)
                        / (count / scale + self.damping_beta / scale)
                        if scale > 0.0
                        else 0.0
                    )
                    support = (
                        damping * self.prob_matrix[class_id, neighbor_class]
                        + (1.0 - damping) * self.prior[class_id]
                    )
                    context_score += (neighbor_score / total_score) * support

                candidate["confidence"] = float(
                    (1.0 - self.lambda_context) * candidate["confidence"]
                    + self.lambda_context * context_score
                )

            candidates.sort(key=lambda item: item["confidence"], reverse=True)
            if candidates:
                updates.append((index, candidates))

        for index, candidates in updates:
            target = cast(_ContextDetection, detections[index])
            best = candidates[0]
            target["class_id"] = best["class_id"]
            target["label"] = best["label"]
            target["confidence"] = best["confidence"]
            target["candidates"] = candidates

        return detections

    def refine_batch(
        self,
        batch_detections: list[list[Detection]],
    ) -> list[list[Detection]]:
        """Tinh chỉnh độc lập từng ảnh hoặc khung hình trong batch."""
        for detections in batch_detections:
            self.refine(detections)
        return batch_detections


def build_context_refiner(
    cfg: Mapping[str, Any] | None,
) -> ContextRefiner | None:
    """Khởi tạo ContextRefiner theo mục inference.context trong cấu hình."""
    options = dict(cfg or {})
    inference_cfg = options.get("inference")
    context_cfg = (
        inference_cfg.get("context")
        if isinstance(inference_cfg, Mapping)
        else None
    )
    if not isinstance(context_cfg, Mapping):
        context_cfg = {}
    if not context_cfg.get("enabled", True):
        return None
    refiner = ContextRefiner(
        lambda_context=float(context_cfg.get("lambda_context", 0.25)),
        min_context_conf=float(context_cfg.get("min_context_conf", 0.40)),
        damping_beta=float(context_cfg.get("damping_beta", 5.0)),
        cfg=options,
    )
    return refiner if refiner.enabled else None
