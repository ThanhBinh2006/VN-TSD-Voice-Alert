"""Tạo ma trận ngữ cảnh từ nhãn YOLO của tập train."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any, Sequence

# Cho phép chạy trực tiếp: python tools/build_context_matrix.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ts_alert.data.helpers.augmentation import _read_raw_labels
from ts_alert.data.helpers.context import (
    compute_cooccurrence_matrix,
    plot_cooccurrence_heatmap,
    save_context_artifacts,
)


def nonnegative_float(value: str) -> float:
    """Chuyển đối số CLI thành số thực hữu hạn, không âm."""
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Phải là số thực.") from exc

    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("Phải hữu hạn và không âm.")
    return result


def positive_int(value: str) -> int:
    """Chuyển đối số CLI thành số nguyên dương."""
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Phải là số nguyên.") from exc

    if result <= 0:
        raise argparse.ArgumentTypeError("Phải là số nguyên dương.")
    return result


def load_class_names(csv_path: Path) -> list[str]:
    """Đọc tên lớp, bảo đảm ID duy nhất và liên tiếp từ 0."""
    names_by_id: dict[int, str] = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "name"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{csv_path}: thiếu cột id hoặc name.")

        for row in reader:
            location = f"{csv_path}:{reader.line_num}"
            try:
                class_id = int(row.get("id") or "")
            except ValueError as exc:
                raise ValueError(
                    f"{location}: ID lớp phải là số nguyên."
                ) from exc

            name = (row.get("name") or "").strip()
            if class_id < 0:
                raise ValueError(f"{location}: ID lớp phải không âm.")
            if class_id in names_by_id:
                raise ValueError(f"{location}: trùng ID lớp {class_id}.")
            if not name:
                raise ValueError(f"{location}: tên lớp không được rỗng.")

            names_by_id[class_id] = name

    if not names_by_id:
        raise ValueError(f"{csv_path}: không có lớp nào.")

    if sorted(names_by_id) != list(range(len(names_by_id))):
        raise ValueError(f"{csv_path}: ID lớp phải liên tiếp từ 0.")

    return [names_by_id[index] for index in range(len(names_by_id))]


def load_train_annotations(
    labels_dir: Path,
    num_classes: int,
) -> dict[str, list[int]]:
    """Đọc các tệp TXT trực tiếp trong thư mục nhãn train.

    Mỗi dòng không rỗng có dạng ``class_id cx cy bw bh``.
    Giữ nguyên các ID trùng nhau để thống kê đúng số bounding box.
    Tệp nhãn rỗng biểu diễn ảnh không có bounding box.
    """
    if not labels_dir.is_dir():
        raise NotADirectoryError(
            f"Không tìm thấy thư mục nhãn: {labels_dir}"
        )

    label_paths = sorted(
        path
        for path in labels_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".txt"
    )
    if not label_paths:
        raise ValueError(f"{labels_dir}: không có tệp nhãn TXT.")

    annotations: dict[str, list[int]] = {}

    for path in label_paths:
        boxes = _read_raw_labels(path)
        class_ids = [
            b[0]
            for b in boxes
            if 0 <= b[0] < num_classes
        ]
        annotations[path.stem] = class_ids

    return annotations


def print_report(
    metadata: dict[str, Any],
    paths: dict[str, Path],
) -> None:
    """In thống kê tập train, các cặp đồng xuất hiện và artifact."""
    print(f"Tổng số ảnh train: {metadata['num_images']}")
    print(f"Số ảnh rỗng: {metadata['num_empty_images']}")
    print(f"Tổng số box: {metadata['total_bounding_boxes']}")

    print("\nPhân bố số biển báo trên ảnh:")
    distribution = metadata["bbox_count_distribution"]
    for bucket in ("1", "2", "3", "4", "5+"):
        print(f"  {bucket} biển báo: {distribution[bucket]} ảnh")

    print("\nTop 20 cặp biển báo đồng xuất hiện:")
    pairs = metadata["top_cooccurring_pairs"]
    if not pairs:
        print("  Không có cặp biển báo đồng xuất hiện.")

    for rank, pair in enumerate(pairs, start=1):
        print(
            f"  {rank:2d}. "
            f"[{pair['class_1']}] {pair['class_1_name']} — "
            f"[{pair['class_2']}] {pair['class_2_name']}: "
            f"{pair['count']} lần"
        )

    print("\nĐã lưu artifact:")
    for name, path in paths.items():
        print(f"  {name}: {path.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    """Tạo bộ phân tích đối số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Tạo ma trận ngữ cảnh từ nhãn YOLO của tập train.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--labels-dir",
        type=Path,
        help="Thư mục nhãn train; mặc định data/raw/labels/train.",
    )
    source.add_argument(
        "--raw-dir",
        type=Path,
        help="Thư mục dữ liệu gốc; đọc nhãn tại RAW_DIR/labels/train.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "context",
        help="Thư mục artifact; mặc định models/context (được git track).",
    )
    parser.add_argument(
        "--classes-csv",
        type=Path,
        default=PROJECT_ROOT / "configs" / "classes.csv",
        help="Tệp CSV chứa các cột id, name.",
    )
    parser.add_argument(
        "--alpha",
        type=nonnegative_float,
        default=1.0,
        help="Hệ số làm trơn xác suất.",
    )
    parser.add_argument(
        "--top-k-heatmap",
        type=positive_int,
        default=30,
        help="Số lớp phổ biến nhất được hiển thị trên heatmap.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Thực thi CLI; trả về 0 khi thành công, 2 khi dữ liệu lỗi."""
    parser = build_parser()
    args = parser.parse_args(argv)

    labels_dir = args.labels_dir
    if labels_dir is None:
        raw_dir = (
            args.raw_dir
            if args.raw_dir is not None
            else PROJECT_ROOT / "data" / "raw"
        )
        labels_dir = raw_dir / "labels" / "train"

    try:
        class_names = load_class_names(args.classes_csv)
        annotations = load_train_annotations(
            labels_dir,
            num_classes=len(class_names),
        )
        matrix, probabilities, metadata = compute_cooccurrence_matrix(
            annotations,
            num_classes=len(class_names),
            smoothing_alpha=args.alpha,
            class_names=class_names,
        )
        paths = save_context_artifacts(
            args.out_dir,
            matrix,
            probabilities,
            metadata,
            class_names=class_names,
        )

        # Helper lưu artifact hiện chỉ hỗ trợ heatmap mặc định 30 lớp.
        if args.top_k_heatmap != 30:
            plot_cooccurrence_heatmap(
                matrix,
                paths["heatmap"],
                class_names=class_names,
                top_k=args.top_k_heatmap,
            )

        print_report(metadata, paths)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(status=2, message=f"Lỗi: {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
