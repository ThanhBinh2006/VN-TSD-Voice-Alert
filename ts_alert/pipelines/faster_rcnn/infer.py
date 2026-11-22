"""Suy luận biển báo bằng Faster R-CNN trên ảnh BGR."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ts_alert.config.resolve import get_num_classes, resolve_path
from ts_alert.pipelines.base import BaseDetector
from ts_alert.pipelines.faster_rcnn.model import load_checkpoint
from ts_alert.types import Detection
from ts_alert.utils.io import load_classes


_LOCK_INIT = threading.Lock()


class FasterRCNNDetector(BaseDetector):
    """Phát hiện biển báo và trả về tọa độ theo ảnh gốc."""

    name: str = "faster_rcnn"

    def __init__(self, weights: str | Path, cfg: dict) -> None:
        """Nạp trọng số, ngưỡng suy luận, danh mục lớp và thiết bị."""
        self._predict_lock = threading.RLock()
        self.weights_path = Path(weights)

        inference = cfg.get("inference", {})
        self.conf: float = float(inference.get("conf_threshold", 0.25))
        self.iou: float = float(inference.get("iou_threshold", 0.5))
        self.classes = load_classes(resolve_path(cfg["paths"]["classes_csv"]))

        requested = str(cfg.get("device", "cuda")).strip().lower()
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and requested != "cpu" else "cpu"
        )
        self.model = load_checkpoint(
            weights,
            num_classes=get_num_classes(cfg) + 1,
            device=str(self.device),
        )

        if hasattr(self.model, "roi_heads") and hasattr(
            self.model.roi_heads, "nms_thresh"
        ):
            self.model.roi_heads.nms_thresh = self.iou

        cpu_cfg = inference.get("cpu") or {}
        if bool(cpu_cfg.get("apply_on_load", False)):
            self.apply_cpu_optimization(cpu_cfg)

    def _guard(self) -> threading.RLock:
        """Trả về khóa suy luận, khởi tạo an toàn nếu chưa tồn tại."""
        lock = getattr(self, "_predict_lock", None)
        if lock is None:
            with _LOCK_INIT:
                lock = getattr(self, "_predict_lock", None)
                if lock is None:
                    lock = threading.RLock()
                    self._predict_lock = lock
        return lock

    def apply_cpu_optimization(
        self,
        cpu_cfg: dict | str | None = None,
    ) -> dict[str, Any]:
        """Áp dụng cấu hình CPU dưới khóa dùng chung với suy luận."""
        from ts_alert.runtime.cpu_opt import apply_faster_rcnn_cpu_tuning

        with self._guard():
            return apply_faster_rcnn_cpu_tuning(self, cpu_cfg)

    def restore_cpu_optimization(self) -> bool:
        """Khôi phục cấu hình đã lưu, đồng bộ với các lần suy luận."""
        from ts_alert.runtime.cpu_opt import restore_cpu_tuning

        with self._guard():
            return restore_cpu_tuning(self)

    def get_runtime_profile(self) -> dict[str, Any]:
        """Trả về bản chụp thông số suy luận thực tế của mô hình."""
        with self._guard():
            transform = getattr(self.model, "transform", None)
            rpn = getattr(self.model, "rpn", None)
            roi_heads = getattr(self.model, "roi_heads", None)
            pre_nms = getattr(rpn, "_pre_nms_top_n", None)
            post_nms = getattr(rpn, "_post_nms_top_n", None)
            return {
                "model": self.name,
                "min_size": getattr(transform, "min_size", None),
                "max_size": getattr(transform, "max_size", None),
                "rpn_pre_nms_top_n": pre_nms.get("testing") if isinstance(pre_nms, dict) else None,
                "rpn_post_nms_top_n": post_nms.get("testing") if isinstance(post_nms, dict) else None,
                "detections_per_img": getattr(roi_heads, "detections_per_img", None),
                "device": str(self.device),
                "cpu_profile": getattr(self, "_cpu_profile", None),
            }

    def _ensure_candidate_hook(self) -> None:
        """Đăng ký hook postprocess_detections trên roi_heads để trích xuất Top-3 candidate."""
        roi_heads = getattr(self.model, "roi_heads", None)
        if roi_heads is None or getattr(roi_heads, "_context_candidate_hooked", False):
            return

        orig_postprocess = getattr(roi_heads, "postprocess_detections", None)
        if not callable(orig_postprocess):
            return

        def _hooked_postprocess(class_logits, box_regression, proposals, image_shapes):
            try:
                import torch
                from torchvision.ops import boxes as box_ops

                device = class_logits.device
                num_classes = class_logits.shape[-1]
                num_fg = num_classes - 1
                boxes_per_image = [b.shape[0] for b in proposals]
                pred_boxes = roi_heads.box_coder.decode(box_regression, proposals)
                pred_scores = torch.softmax(class_logits, -1)

                all_boxes, all_scores, all_labels = [], [], []
                all_candidates = []
                for boxes, scores, image_shape in zip(
                    pred_boxes.split(boxes_per_image, 0),
                    pred_scores.split(boxes_per_image, 0),
                    image_shapes,
                ):
                    boxes = box_ops.clip_boxes_to_image(boxes, image_shape)
                    labels = (
                        torch.arange(num_classes, device=device)
                        .view(1, -1)
                        .expand_as(scores)
                    )
                    fg_scores_matrix = scores[:, 1:]
                    boxes = boxes[:, 1:].reshape(-1, 4)
                    scores = fg_scores_matrix.reshape(-1)
                    labels = labels[:, 1:].reshape(-1)

                    inds = torch.where(scores > roi_heads.score_thresh)[0]
                    boxes, scores, labels = boxes[inds], scores[inds], labels[inds]
                    keep = box_ops.remove_small_boxes(boxes, min_size=1e-2)
                    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
                    inds = inds[keep]

                    keep2 = box_ops.batched_nms(
                        boxes, scores, labels, roi_heads.nms_thresh
                    )
                    keep2 = keep2[: roi_heads.detections_per_img]
                    boxes, scores, labels = boxes[keep2], scores[keep2], labels[keep2]
                    final_inds = inds[keep2]

                    prop_idxs = final_inds // num_fg
                    cands_per_img = []
                    for p in prop_idxs:
                        p_scores = fg_scores_matrix[p]
                        topk_vals, topk_cls = p_scores.topk(min(3, num_fg))
                        cands_per_img.append(
                            list(zip(topk_cls.tolist(), topk_vals.tolist()))
                        )

                    all_boxes.append(boxes)
                    all_scores.append(scores)
                    all_labels.append(labels)
                    all_candidates.append(cands_per_img)

                roi_heads._last_candidates = all_candidates
                return all_boxes, all_scores, all_labels
            except Exception:
                roi_heads._last_candidates = None
                return orig_postprocess(
                    class_logits, box_regression, proposals, image_shapes
                )

        roi_heads.postprocess_detections = _hooked_postprocess
        roi_heads._context_candidate_hooked = True

    def predict(
        self,
        frame: NDArray[np.uint8] | None,
        conf_threshold: float | None = None,
    ) -> list[Detection]:
        """Suy luận ảnh BGR và trả về detection theo DATA_CONTRACT.

        Ảnh không tồn tại hoặc rỗng trả về danh sách rỗng. Ngưỡng
        score nội bộ được tạm hạ khi cần và luôn được khôi phục.

        Raises:
            ValueError: Nếu conf_threshold là bool, không chuyển được
                thành float hữu hạn hoặc nằm ngoài khoảng [0, 1].
        """
        threshold = self.conf
        if conf_threshold is not None:
            if isinstance(conf_threshold, (bool, np.bool_)):
                raise ValueError("conf_threshold không được là bool.")

            try:
                threshold = float(conf_threshold)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "conf_threshold phải là số hữu hạn trong khoảng [0, 1]."
                ) from exc

            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    "conf_threshold phải là số hữu hạn trong khoảng [0, 1]."
                )

        if frame is None or frame.size == 0:
            return []

        rgb = np.ascontiguousarray(frame[:, :, ::-1], dtype=np.float32)
        rgb /= np.float32(255.0)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device)

        with self._guard(), torch.inference_mode():
            self._ensure_candidate_hook()
            roi_heads = None
            original_score_thresh: float | None = None
            if hasattr(self.model, "roi_heads") and hasattr(
                self.model.roi_heads, "score_thresh"
            ):
                roi_heads = self.model.roi_heads
                original_score_thresh = roi_heads.score_thresh

            lower_score_thresh = (
                original_score_thresh is not None
                and threshold < original_score_thresh
            )

            try:
                if lower_score_thresh:
                    roi_heads.score_thresh = threshold
                prediction = self.model([tensor])[0]
            finally:
                if lower_score_thresh:
                    roi_heads.score_thresh = original_score_thresh

            keep = (
                (prediction["scores"] >= threshold)
                & (prediction["labels"] >= 1)
            )
            boxes = prediction["boxes"][keep].cpu().tolist()
            scores = prediction["scores"][keep].cpu().tolist()
            labels = prediction["labels"][keep].cpu().tolist()

        raw_candidates_list = (
            getattr(roi_heads, "_last_candidates", None)
            if roi_heads is not None
            else None
        )
        img_candidates = (
            raw_candidates_list[0]
            if (raw_candidates_list and len(raw_candidates_list) > 0)
            else None
        )

        detections: list[Detection] = []
        for i, (box, confidence, label) in enumerate(zip(boxes, scores, labels)):
            class_id = int(label) - 1
            lbl_str = str(
                self.classes.get(class_id, {}).get(
                    "name", f"Class_{class_id}"
                )
            )

            candidates: list[dict[str, Any]] | None = None
            if img_candidates is not None and i < len(img_candidates):
                try:
                    candidates = [
                        {
                            "class_id": int(cid),
                            "label": str(
                                self.classes.get(int(cid), {}).get(
                                    "name", f"Class_{int(cid)}"
                                )
                            ),
                            "confidence": float(val),
                        }
                        for cid, val in img_candidates[i]
                    ]
                except Exception:
                    candidates = None

            if not candidates:
                candidates = [
                    {
                        "class_id": class_id,
                        "label": lbl_str,
                        "confidence": float(confidence),
                    }
                ]

            detections.append(
                {
                    "bbox": [float(coordinate) for coordinate in box],
                    "label": lbl_str,
                    "class_id": class_id,
                    "confidence": float(confidence),
                    "candidates": candidates,
                }
            )

        return detections
