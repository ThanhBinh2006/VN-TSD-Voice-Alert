"""Thống kê đồng xuất hiện và xác suất có điều kiện của biển báo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _validate_class_names(
    class_names: list[str] | None,
    num_classes: int,
) -> None:
    """Kiểm tra danh sách tên lớp tương ứng với số lớp."""
    if class_names is not None:
        if len(class_names) != num_classes:
            raise ValueError("class_names phải có đúng num_classes phần tử.")
        if any(not isinstance(name, str) for name in class_names):
            raise TypeError("Mỗi tên lớp phải là chuỗi.")


def compute_cooccurrence_matrix(
    train_stems_to_classes: dict[str, list[int]],
    num_classes: int,
    smoothing_alpha: float = 1.0,
    class_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Tính ma trận đồng xuất hiện và xác suất có điều kiện từ nhãn train.

    Mỗi phần tử trong danh sách lớp biểu diễn một bounding box. Số bounding
    box được thống kê trước khi loại bỏ lớp trùng; mỗi lớp chỉ được tính
    một lần trong từng ảnh.

    Hàng i, cột j của ma trận xác suất được tính theo công thức:
        P[i, j] = (C[i, j] + alpha) / (N[j] + alpha * num_classes).

    Khi alpha bằng 0 và lớp điều kiện chưa xuất hiện, cột tương ứng bằng 0.
    Công thức này không đảm bảo tổng mỗi cột bằng 1 vì ảnh có thể chứa
    nhiều lớp đồng thời.

    Trả về:
        Ma trận đếm int64, ma trận xác suất float64 và metadata có thể
        ghi trực tiếp thành JSON.
    """
    if (
        isinstance(num_classes, bool)
        or not isinstance(num_classes, (int, np.integer))
        or num_classes <= 0
    ):
        raise ValueError("num_classes phải là số nguyên dương.")
    num_classes = int(num_classes)

    alpha = float(smoothing_alpha)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("smoothing_alpha phải hữu hạn và không âm.")

    _validate_class_names(class_names, num_classes)

    cooccurrence_matrix = np.zeros(
        (num_classes, num_classes), dtype=np.int64
    )
    bbox_distribution = {key: 0 for key in ("1", "2", "3", "4", "5+")}
    num_empty_images = 0
    total_bounding_boxes = 0

    for stem, classes in train_stems_to_classes.items():
        for class_id in classes:
            if isinstance(class_id, bool) or not isinstance(
                class_id, (int, np.integer)
            ):
                raise TypeError(f"Ảnh {stem!r}: mã lớp phải là số nguyên.")
            if not 0 <= class_id < num_classes:
                raise ValueError(
                    f"Ảnh {stem!r}: mã lớp {class_id} ngoài khoảng "
                    f"[0, {num_classes})."
                )

        num_boxes = len(classes)
        total_bounding_boxes += num_boxes

        if num_boxes == 0:
            num_empty_images += 1
            continue

        bucket = "5+" if num_boxes >= 5 else str(num_boxes)
        bbox_distribution[bucket] += 1

        unique_classes = np.asarray(sorted(set(classes)), dtype=np.intp)
        cooccurrence_matrix[np.ix_(unique_classes, unique_classes)] += 1

    class_frequencies = np.diag(cooccurrence_matrix).copy()
    with np.errstate(over="ignore"):
        denominators = class_frequencies.astype(np.float64) + (
            alpha * num_classes
        )
    if not np.all(np.isfinite(denominators)):
        raise ValueError("smoothing_alpha quá lớn để tính bằng float64.")

    prob_matrix = np.zeros_like(cooccurrence_matrix, dtype=np.float64)
    np.divide(
        cooccurrence_matrix.astype(np.float64) + alpha,
        denominators[np.newaxis, :],
        out=prob_matrix,
        where=denominators[np.newaxis, :] > 0,
    )

    rows, columns = np.triu_indices(num_classes, k=1)
    counts = cooccurrence_matrix[rows, columns]
    positive = counts > 0
    rows, columns, counts = rows[positive], columns[positive], counts[positive]

    # Ưu tiên số lần xuất hiện giảm dần; hòa điểm theo mã lớp tăng dần.
    ranking = np.lexsort((columns, rows, -counts))[:20]
    top_pairs: list[dict[str, Any]] = []

    for index in ranking:
        first, second = int(rows[index]), int(columns[index])
        pair: dict[str, Any] = {
            "class_1": first,
            "class_2": second,
            "count": int(counts[index]),
        }
        if class_names is not None:
            pair["class_1_name"] = class_names[first]
            pair["class_2_name"] = class_names[second]
        top_pairs.append(pair)

    metadata: dict[str, Any] = {
        "num_images": len(train_stems_to_classes),
        "num_classes": num_classes,
        "num_empty_images": num_empty_images,
        "total_bounding_boxes": total_bounding_boxes,
        "bbox_count_distribution": bbox_distribution,
        "class_frequencies": class_frequencies.tolist(),
        "smoothing_alpha": alpha,
        "conditional_probability_orientation": "row_given_column",
        "top_cooccurring_pairs_limit": 20,
        "top_cooccurring_pairs": top_pairs,
    }
    if class_names is not None:
        metadata["class_names"] = list(class_names)

    return cooccurrence_matrix, prob_matrix, metadata


def plot_cooccurrence_heatmap(
    cooccurrence_matrix: np.ndarray,
    out_path: Path | str,
    class_names: list[str] | None = None,
    top_k: int = 30,
) -> Path:
    """Lưu heatmap của tối đa top_k lớp có tần suất xuất hiện cao nhất.

    Đường chéo được giữ nguyên để thể hiện tần suất từng lớp. Sử dụng
    matplotlib với backend Agg để hoạt động trong môi trường không có GUI.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    matrix = np.asarray(cooccurrence_matrix)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
    ):
        raise ValueError("cooccurrence_matrix phải là ma trận vuông không rỗng.")
    if matrix.dtype.kind not in "iuf":
        raise TypeError("cooccurrence_matrix phải chứa số thực hoặc số nguyên.")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("cooccurrence_matrix phải hữu hạn và không âm.")
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, (int, np.integer))
        or top_k <= 0
    ):
        raise ValueError("top_k phải là số nguyên dương.")

    _validate_class_names(class_names, matrix.shape[0])

    selected = np.argsort(
        -np.diag(matrix).astype(np.float64), kind="stable"
    )[: min(int(top_k), matrix.shape[0])]
    displayed = matrix[np.ix_(selected, selected)]
    labels = [
        f"{int(index)}: {class_names[int(index)]}"
        if class_names is not None
        else str(int(index))
        for index in selected
    ]

    size = max(8.0, len(selected) * 0.38 + 4.0)
    figure = Figure(figsize=(size, size), layout="constrained")
    FigureCanvasAgg(figure)

    try:
        axes = figure.add_subplot(111)
        heatmap = axes.imshow(
            displayed,
            cmap="YlOrRd",
            interpolation="nearest",
            vmin=0,
            vmax=max(1.0, float(displayed.max())),
            aspect="equal",
        )
        ticks = np.arange(len(selected))
        axes.set_xticks(ticks, labels=labels, rotation=90)
        axes.set_yticks(ticks, labels=labels)
        axes.tick_params(axis="both", labelsize=8)
        axes.set_xlabel("Lớp biển báo")
        axes.set_ylabel("Lớp biển báo")
        axes.set_title(
            f"Đồng xuất hiện biển báo — {len(selected)} lớp phổ biến nhất"
        )

        colorbar = figure.colorbar(heatmap, ax=axes, shrink=0.8)
        colorbar.set_label("Số ảnh")
        colorbar.locator = MaxNLocator(integer=True)
        colorbar.update_ticks()

        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, format="png", dpi=180, bbox_inches="tight")
    finally:
        figure.clear()

    return path


def save_context_artifacts(
    out_dir: Path | str,
    cooccurrence_matrix: np.ndarray,
    prob_matrix: np.ndarray,
    metadata: dict[str, Any],
    class_names: list[str] | None = None,
) -> dict[str, Path]:
    """Lưu hai ma trận NPY, metadata JSON và heatmap PNG.

    Trả về ánh xạ tên artifact sang đường dẫn tệp đã lưu.
    """
    matrix = np.asarray(cooccurrence_matrix)
    probabilities = np.asarray(prob_matrix)

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
    ):
        raise ValueError("cooccurrence_matrix phải là ma trận vuông không rỗng.")
    if probabilities.shape != matrix.shape:
        raise ValueError("Hai ma trận phải có cùng kích thước.")

    for name, values in (
        ("cooccurrence_matrix", matrix),
        ("prob_matrix", probabilities),
    ):
        if values.dtype.kind not in "iuf":
            raise TypeError(f"{name} phải chứa số thực hoặc số nguyên.")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"{name} phải hữu hạn và không âm.")

    if np.any(probabilities > 1):
        raise ValueError("prob_matrix phải chứa xác suất trong khoảng [0, 1].")

    _validate_class_names(class_names, matrix.shape[0])

    saved_metadata = dict(metadata)
    if class_names is not None:
        saved_metadata["class_names"] = list(class_names)
    metadata_json = json.dumps(
        saved_metadata,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "cooccurrence_matrix": directory / "context_matrix.npy",
        "prob_matrix": directory / "context_prob_matrix.npy",
        "metadata": directory / "context_meta.json",
        "heatmap": directory / "context_heatmap.png",
    }

    plot_cooccurrence_heatmap(
        matrix,
        paths["heatmap"],
        class_names=class_names,
    )
    np.save(paths["cooccurrence_matrix"], matrix, allow_pickle=False)
    np.save(paths["prob_matrix"], probabilities, allow_pickle=False)
    paths["metadata"].write_text(metadata_json + "\n", encoding="utf-8")

    return paths
