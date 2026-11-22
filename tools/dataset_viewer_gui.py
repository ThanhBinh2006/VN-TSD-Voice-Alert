"""Ứng dụng Desktop GUI duyệt và trực quan hóa tập dữ liệu biển báo giao thông (YOLO).

Chạy từ thư mục gốc dự án hoặc thư mục tools/:
    python tools/dataset_viewer_gui.py
    python tools/dataset_viewer_gui.py --dataset-dir ../raw_balanced
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tkinter as tk
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageOps, ImageTk
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Thiếu thư viện Pillow (PIL). Hãy cài đặt bằng: pip install pillow"
    ) from exc


# Hỗ trợ DPI sắc nét trên Windows
if sys.platform.startswith("win"):
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
SPLIT_LABELS = {
    "all": "Tất cả",
    "train": "Train",
    "val": "Val",
    "test": "Test",
}

# Bảng màu giao diện hiện đại (Modern Slate Studio)
PALETTE = {
    "bg": "#F1F5F9",
    "card": "#FFFFFF",
    "border": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#64748B",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_soft": "#DBEAFE",
    "canvas_bg": "#111827",
    "canvas_empty_card": "#1E293B",
    "canvas_text": "#F8FAFC",
    "box_selected": "#22FF66",       # Xanh neon nổi bật cho class đang chọn
    "box_selected_bg": "#052E16",
    "box_other": "#FACC15",          # Vàng amber cho các class khác
    "box_other_bg": "#1E293B",
    "box_highlight_row": "#DCFCE7",
}


@dataclass(frozen=True)
class ClassInfo:
    id: int
    name: str
    tts_text: str = ""


@dataclass(frozen=True)
class BBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass
class ImageSample:
    stem: str
    split: str
    image_path: Path
    label_path: Path
    boxes: List[BBox] = field(default_factory=list)


@dataclass
class DatasetIndex:
    dataset_dir: Path
    classes: Dict[int, ClassInfo]
    samples_by_split: Dict[str, List[ImageSample]]
    class_samples: Dict[int, Dict[str, List[ImageSample]]]
    class_box_counts: Dict[int, Dict[str, int]]
    total_images_by_split: Dict[str, int]


def strip_accents(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về dạng không dấu, chữ thường để tìm kiếm nhanh."""
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    without_marks = "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Mn"
    )
    return without_marks.lower().strip()


def truncate_text(text: str, max_len: int = 28) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


def project_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_default_dataset_dir(explicit_dir: Optional[str] = None) -> Path:
    """Xác định thư mục dataset mặc định theo thứ tự ưu tiên."""
    if explicit_dir:
        return Path(explicit_dir).expanduser().resolve()

    root = project_root_dir()
    candidates = [
        Path("../raw_balanced"),
        root.parent / "raw_balanced",
        Path("../raw"),
        root.parent / "raw",
        Path("./data/raw"),
        root / "data" / "raw",
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_dir() and (resolved / "images").is_dir():
            return resolved
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_dir():
            return resolved
    return (root.parent / "raw_balanced").resolve()


def discover_dataset_presets(active_dir: Path) -> Dict[str, Path]:
    """Tìm các thư mục dataset có sẵn (raw_balanced, raw, data/raw, hoặc thư mục tùy chọn)."""
    root = project_root_dir()
    candidates = [
        ("raw_balanced", [Path("../raw_balanced"), root.parent / "raw_balanced"]),
        ("raw", [Path("../raw"), root.parent / "raw", Path("./data/raw"), root / "data" / "raw"]),
    ]
    presets: Dict[str, Path] = {}
    for label, paths in candidates:
        for p in paths:
            rp = p.resolve()
            if rp.is_dir():
                presets[label] = rp
                break

    active_resolved = active_dir.resolve()
    matched_key = next((k for k, v in presets.items() if v == active_resolved), None)
    if matched_key is None:
        custom_name = active_resolved.name or str(active_resolved)
        if custom_name in presets:
            custom_name = f"{custom_name} (tùy chọn)"
        presets[custom_name] = active_resolved
    return presets


def load_classes_csv(dataset_dir: Path) -> Dict[int, ClassInfo]:
    """Đọc danh sách lớp biển báo từ classes.csv (id,name,tts_text)."""
    classes: Dict[int, ClassInfo] = {}
    csv_path = dataset_dir / "classes.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row:
                    continue
                raw_id = (row.get("id") or "").strip()
                if not raw_id:
                    continue
                try:
                    cid = int(raw_id)
                except ValueError:
                    continue
                name = (row.get("name") or f"Class {cid}").strip()
                tts_text = (row.get("tts_text") or "").strip()
                classes[cid] = ClassInfo(id=cid, name=name, tts_text=tts_text)

    if not classes:
        # Fallback đọc names từ data.yaml nếu thiếu classes.csv
        yaml_path = dataset_dir / "data.yaml"
        if yaml_path.is_file():
            try:
                in_names = False
                for line in yaml_path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped.startswith("names:"):
                        in_names = True
                        continue
                    if in_names:
                        if not stripped or not (line.startswith(" ") or line.startswith("\t")):
                            if ":" in stripped and not stripped[0].isdigit():
                                break
                        if ":" in stripped:
                            k, v = stripped.split(":", 1)
                            try:
                                cid = int(k.strip())
                                classes[cid] = ClassInfo(
                                    id=cid,
                                    name=v.strip().strip("'\""),
                                    tts_text="",
                                )
                            except ValueError:
                                pass
            except OSError:
                pass

    return classes


def _parse_yolo_label_file(label_path: Path) -> List[BBox]:
    boxes: List[BBox] = []
    try:
        with open(label_path, "rb") as f:
            raw = f.read()
        content = raw.decode("utf-8-sig", errors="replace")
    except OSError:
        return boxes

    for line in content.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            xc = float(parts[1])
            yc = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            continue
        boxes.append(BBox(class_id=cid, x_center=xc, y_center=yc, width=w, height=h))
    return boxes


def load_dataset_index(dataset_dir: Path) -> DatasetIndex:
    """Quét labels/{train,val,test} và ánh xạ với images/{train,val,test}."""
    classes = load_classes_csv(dataset_dir)
    samples_by_split: Dict[str, List[ImageSample]] = {s: [] for s in SPLITS}
    total_images_by_split: Dict[str, int] = {s: 0 for s in SPLITS}

    split_entries: Dict[str, Tuple[Dict[str, Path], List[Tuple[str, Path]]]] = {}
    all_label_paths: List[Path] = []

    for split in SPLITS:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue

        # Lập bản đồ stem -> image_path một lần bằng os.scandir để tối ưu tốc độ
        image_map: Dict[str, Path] = {}
        try:
            with os.scandir(img_dir) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext in IMAGE_EXTENSIONS:
                        stem = os.path.splitext(entry.name)[0]
                        image_map.setdefault(stem, Path(entry.path))
        except OSError:
            continue

        total_images_by_split[split] = len(image_map)

        label_entries: List[Tuple[str, Path]] = []
        try:
            with os.scandir(lbl_dir) as it:
                for entry in it:
                    if entry.is_file() and entry.name.lower().endswith(".txt"):
                        stem = os.path.splitext(entry.name)[0]
                        if stem in image_map:
                            lbl_path = Path(entry.path)
                            label_entries.append((stem, lbl_path))
                            all_label_paths.append(lbl_path)
        except OSError:
            continue

        label_entries.sort(key=lambda item: item[0])
        split_entries[split] = (image_map, label_entries)

    # Đọc song song toàn bộ file nhãn YOLO để tăng tốc đáng kể trên Windows/HDD
    parsed_map: Dict[Path, List[BBox]] = {}
    if all_label_paths:
        with ThreadPoolExecutor(max_workers=16) as executor:
            parsed_results = executor.map(_parse_yolo_label_file, all_label_paths)
            for lbl_path, boxes in zip(all_label_paths, parsed_results):
                parsed_map[lbl_path] = boxes

    for split in SPLITS:
        if split not in split_entries:
            continue
        image_map, label_entries = split_entries[split]
        split_samples: List[ImageSample] = []
        for stem, lbl_path in label_entries:
            boxes = parsed_map.get(lbl_path, [])
            for box in boxes:
                if box.class_id not in classes:
                    classes[box.class_id] = ClassInfo(
                        id=box.class_id,
                        name=f"Class {box.class_id}",
                        tts_text="",
                    )
            split_samples.append(
                ImageSample(
                    stem=stem,
                    split=split,
                    image_path=image_map[stem],
                    label_path=lbl_path,
                    boxes=boxes,
                )
            )
        samples_by_split[split] = split_samples

    # Đảm bảo nếu thiếu classes.csv và không có box nào, vẫn có khung 0..82 nếu cần
    if not classes:
        for cid in range(83):
            classes[cid] = ClassInfo(id=cid, name=f"Class {cid}", tts_text="")

    class_samples: Dict[int, Dict[str, List[ImageSample]]] = {
        cid: {"all": [], "train": [], "val": [], "test": []} for cid in classes
    }
    class_box_counts: Dict[int, Dict[str, int]] = {
        cid: {"all": 0, "train": 0, "val": 0, "test": 0} for cid in classes
    }

    for split in SPLITS:
        for sample in samples_by_split[split]:
            seen_classes_in_image = set()
            for box in sample.boxes:
                cid = box.class_id
                class_box_counts[cid][split] += 1
                class_box_counts[cid]["all"] += 1
                if cid not in seen_classes_in_image:
                    seen_classes_in_image.add(cid)
                    class_samples[cid][split].append(sample)
                    class_samples[cid]["all"].append(sample)

    total_images_by_split["all"] = sum(total_images_by_split[s] for s in SPLITS)

    return DatasetIndex(
        dataset_dir=dataset_dir,
        classes=dict(sorted(classes.items(), key=lambda kv: kv[0])),
        samples_by_split=samples_by_split,
        class_samples=class_samples,
        class_box_counts=class_box_counts,
        total_images_by_split=total_images_by_split,
    )


class DatasetViewerApp:
    """Ứng dụng GUI trực quan hóa tập dữ liệu YOLO biển báo giao thông."""

    def __init__(self, root: tk.Tk, initial_dataset_dir: Path) -> None:
        self.root = root
        self.root.title("TSD-Voice-Alert — Trình duyệt Tập dữ liệu Biển báo (YOLO)")
        self._configure_initial_geometry()

        self.dataset_presets = discover_dataset_presets(initial_dataset_dir)
        self.dataset_index: Optional[DatasetIndex] = None

        # Trạng thái duyệt dữ liệu
        self.current_dataset_var = tk.StringVar()
        self.current_split_var = tk.StringVar(value="all")
        self.search_var = tk.StringVar()
        self.selected_class_display_var = tk.StringVar()
        self.show_boxes_var = tk.BooleanVar(value=True)
        self.show_labels_var = tk.BooleanVar(value=True)
        self.jump_index_var = tk.StringVar()

        self.filtered_class_ids: List[int] = []
        self.current_class_id: Optional[int] = None
        self.current_samples: List[ImageSample] = []
        self.current_image_idx: int = 0

        # Cache ảnh & trạng thái vẽ để resize mượt không bị nháy
        self._cached_image_path: Optional[Path] = None
        self._cached_pil_image: Optional[Image.Image] = None
        self._image_load_error: Optional[str] = None
        self._tk_photo: Optional[ImageTk.PhotoImage] = None
        self._resize_after_id: Optional[str] = None
        self._last_canvas_size: Tuple[int, int] = (0, 0)
        self._canvas_box_tag_map: Dict[str, int] = {}

        # Biến hiển thị thông tin Sidebar & Navigation
        self.progress_var = tk.StringVar(value="Ảnh 0 / 0")
        self.stem_badge_var = tk.StringVar(value="")
        self.status_hint_var = tk.StringVar(
            value="Phím tắt: ←/→ hoặc A/D đổi ảnh  •  ↑/↓ đổi lớp  •  Ctrl+F tìm kiếm"
        )
        self.cls_title_var = tk.StringVar(value="—")
        self.cls_tts_var = tk.StringVar(value="—")
        self.cls_stats_var = tk.StringVar(value="Train: 0 | Val: 0 | Test: 0 | Tổng: 0")

        self.img_stem_var = tk.StringVar(value="—")
        self.img_size_var = tk.StringVar(value="—")
        self.img_split_var = tk.StringVar(value="—")
        self.img_box_count_var = tk.StringVar(value="0")

        self._setup_styles()
        self._build_ui()
        self._bind_events()

        # Nạp dataset ban đầu sau khi UI sẵn sàng
        initial_key = self._preset_key_for_path(initial_dataset_dir)
        self.current_dataset_var.set(initial_key)
        self.load_dataset(initial_dataset_dir)

    def _configure_initial_geometry(self) -> None:
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        width = min(1420, max(1060, int(sw * 0.88)))
        height = min(880, max(680, int(sh * 0.86)))
        x = max(0, (sw - width) // 2)
        y = max(0, (sh - height) // 2 - 20)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(1020, 660)
        self.root.configure(bg=PALETTE["bg"])

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        available = style.theme_names()
        if "clam" in available:
            style.theme_use("clam")

        base_font = ("Segoe UI", 10)
        bold_font = ("Segoe UI", 10, "bold")
        small_font = ("Segoe UI", 9)

        style.configure(".", font=base_font, background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("Card.TFrame", background=PALETTE["card"], relief="flat")
        style.configure("Toolbar.TFrame", background=PALETTE["card"])
        style.configure("Card.TLabel", background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure(
            "Muted.TLabel",
            background=PALETTE["card"],
            foreground=PALETTE["muted"],
            font=small_font,
        )
        style.configure(
            "SectionTitle.TLabel",
            background=PALETTE["card"],
            foreground=PALETTE["text"],
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "AppTitle.TLabel",
            background=PALETTE["card"],
            foreground=PALETTE["accent"],
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "Primary.TButton",
            font=bold_font,
            padding=(12, 6),
            background=PALETTE["accent"],
            foreground="#FFFFFF",
            borderwidth=0,
        )
        style.map(
            "Primary.TButton",
            background=[("active", PALETTE["accent_hover"]), ("disabled", "#94A3B8")],
            foreground=[("disabled", "#E2E8F0")],
        )
        style.configure(
            "Secondary.TButton",
            font=base_font,
            padding=(10, 5),
            background="#E2E8F0",
            foreground=PALETTE["text"],
            borderwidth=0,
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#CBD5E1"), ("disabled", "#F1F5F9")],
            foreground=[("disabled", "#94A3B8")],
        )
        style.configure(
            "Split.TRadiobutton",
            background=PALETTE["card"],
            foreground=PALETTE["text"],
            font=base_font,
            padding=(6, 3),
        )
        style.configure(
            "Card.TCheckbutton",
            background=PALETTE["card"],
            foreground=PALETTE["text"],
            font=small_font,
        )
        style.configure(
            "Modern.Treeview",
            background=PALETTE["card"],
            fieldbackground=PALETTE["card"],
            foreground=PALETTE["text"],
            rowheight=26,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Modern.Treeview.Heading",
            background="#E2E8F0",
            foreground=PALETTE["text"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(6, 5),
        )
        style.map(
            "Modern.Treeview",
            background=[("selected", PALETTE["accent_soft"])],
            foreground=[("selected", PALETTE["text"])],
        )

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # ── 1. TOP TOOLBAR ───────────────────────────────────────────────────
        toolbar_outer = tk.Frame(
            self.root,
            bg=PALETTE["card"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        toolbar_outer.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        toolbar_outer.grid_columnconfigure(0, weight=1)

        # Row 1: Dataset + Split + Options + Legend
        row1 = ttk.Frame(toolbar_outer, style="Toolbar.TFrame", padding=(12, 8, 12, 4))
        row1.grid(row=0, column=0, sticky="ew")

        ttk.Label(row1, text="TSD Dataset Viewer", style="AppTitle.TLabel").pack(
            side="left", padx=(0, 14)
        )

        ttk.Separator(row1, orient="vertical").pack(side="left", fill="y", padx=(0, 12), pady=2)

        ttk.Label(row1, text="Dataset:", style="SectionTitle.TLabel").pack(
            side="left", padx=(0, 6)
        )
        self.dataset_combo = ttk.Combobox(
            row1,
            textvariable=self.current_dataset_var,
            values=list(self.dataset_presets.keys()),
            state="readonly",
            width=18,
        )
        self.dataset_combo.pack(side="left", padx=(0, 6))

        self.browse_btn = ttk.Button(
            row1,
            text="Chọn thư mục…",
            style="Secondary.TButton",
            command=self._on_browse_dataset,
        )
        self.browse_btn.pack(side="left", padx=(0, 14))

        ttk.Separator(row1, orient="vertical").pack(side="left", fill="y", padx=(0, 12), pady=2)

        ttk.Label(row1, text="Tập (Split):", style="SectionTitle.TLabel").pack(
            side="left", padx=(0, 6)
        )
        self.split_radios: Dict[str, ttk.Radiobutton] = {}
        for split_key in ("all", "train", "val", "test"):
            rb = ttk.Radiobutton(
                row1,
                text=SPLIT_LABELS[split_key],
                value=split_key,
                variable=self.current_split_var,
                style="Split.TRadiobutton",
                command=self._on_split_changed,
            )
            rb.pack(side="left", padx=2)
            self.split_radios[split_key] = rb

        # Legend & toggles bên phải row 1
        legend_frame = ttk.Frame(row1, style="Toolbar.TFrame")
        legend_frame.pack(side="right")

        ttk.Checkbutton(
            legend_frame,
            text="Hiện BBox",
            variable=self.show_boxes_var,
            style="Card.TCheckbutton",
            command=self._redraw_canvas,
        ).pack(side="left", padx=(0, 8))

        ttk.Checkbutton(
            legend_frame,
            text="Hiện nhãn",
            variable=self.show_labels_var,
            style="Card.TCheckbutton",
            command=self._redraw_canvas,
        ).pack(side="left", padx=(0, 12))

        self._add_legend_chip(legend_frame, PALETTE["box_selected"], "Lớp đang chọn")
        self._add_legend_chip(legend_frame, PALETTE["box_other"], "Lớp khác")

        # Row 2: Search + Class Combobox + Quick Class Arrows
        row2 = ttk.Frame(toolbar_outer, style="Toolbar.TFrame", padding=(12, 4, 12, 9))
        row2.grid(row=1, column=0, sticky="ew")
        row2.grid_columnconfigure(4, weight=1)

        ttk.Label(row2, text="Tìm kiếm lớp:", style="SectionTitle.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )

        search_box_wrap = ttk.Frame(row2, style="Toolbar.TFrame")
        search_box_wrap.grid(row=0, column=1, sticky="w", padx=(0, 12))

        self.search_entry = ttk.Entry(search_box_wrap, textvariable=self.search_var, width=26)
        self.search_entry.pack(side="left")

        self.clear_search_btn = ttk.Button(
            search_box_wrap,
            text="✕",
            width=3,
            style="Secondary.TButton",
            command=self._clear_search,
        )
        self.clear_search_btn.pack(side="left", padx=(4, 0))

        ttk.Label(row2, text="Chọn lớp biển báo:", style="SectionTitle.TLabel").grid(
            row=0, column=2, sticky="w", padx=(0, 6)
        )

        self.class_combo = ttk.Combobox(
            row2,
            textvariable=self.selected_class_display_var,
            state="readonly",
            width=48,
            height=18,
        )
        self.class_combo.grid(row=0, column=3, columnspan=2, sticky="ew", padx=(0, 6))

        class_nav_frame = ttk.Frame(row2, style="Toolbar.TFrame")
        class_nav_frame.grid(row=0, column=5, sticky="e")

        self.prev_class_btn = ttk.Button(
            class_nav_frame,
            text="▲ Lớp trước",
            style="Secondary.TButton",
            command=lambda: self._step_class(-1),
        )
        self.prev_class_btn.pack(side="left", padx=(0, 4))

        self.next_class_btn = ttk.Button(
            class_nav_frame,
            text="▼ Lớp sau",
            style="Secondary.TButton",
            command=lambda: self._step_class(1),
        )
        self.next_class_btn.pack(side="left")

        # ── 2. MAIN WORKSPACE (CENTER CANVAS + RIGHT SIDEBAR) ────────────────
        main_frame = tk.Frame(self.root, bg=PALETTE["bg"])
        main_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=2)
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=0)

        # Center Canvas Container
        canvas_container = tk.Frame(
            main_frame,
            bg=PALETTE["canvas_bg"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        canvas_container.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        canvas_container.grid_rowconfigure(0, weight=1)
        canvas_container.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_container,
            bg=PALETTE["canvas_bg"],
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        # Right Sidebar (Fixed comfortable width)
        sidebar = tk.Frame(main_frame, bg=PALETTE["bg"], width=390)
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(2, weight=1)

        # Card 1: Thông tin lớp đang chọn
        cls_card = self._create_sidebar_card(sidebar, "Thông tin lớp đang chọn", row=0)
        ttk.Label(
            cls_card,
            textvariable=self.cls_title_var,
            style="Card.TLabel",
            font=("Segoe UI", 10, "bold"),
            wraplength=350,
        ).pack(anchor="w", pady=(2, 3))
        ttk.Label(
            cls_card,
            textvariable=self.cls_tts_var,
            style="Muted.TLabel",
            wraplength=350,
        ).pack(anchor="w", pady=(0, 6))
        ttk.Label(
            cls_card,
            textvariable=self.cls_stats_var,
            style="Card.TLabel",
            font=("Segoe UI", 9, "bold"),
            foreground=PALETTE["accent"],
        ).pack(anchor="w")

        # Card 2: Thông tin ảnh hiện tại
        img_card = self._create_sidebar_card(sidebar, "Thông tin ảnh hiện tại", row=1)
        info_grid = ttk.Frame(img_card, style="Card.TFrame")
        info_grid.pack(fill="x", pady=(2, 0))
        info_grid.grid_columnconfigure(1, weight=1)

        self._add_kv_row(info_grid, 0, "Tên tệp (stem):", self.img_stem_var)
        self._add_kv_row(info_grid, 1, "Kích thước thực:", self.img_size_var)
        self._add_kv_row(info_grid, 2, "Tập dữ liệu:", self.img_split_var)
        self._add_kv_row(info_grid, 3, "Số biển báo:", self.img_box_count_var)

        # Card 3: Danh sách các biển báo có trong ảnh
        table_card = self._create_sidebar_card(
            sidebar,
            "Danh sách biển báo trong ảnh (nhấp đúp để chuyển lớp)",
            row=2,
            expand=True,
        )
        table_wrap = ttk.Frame(table_card, style="Card.TFrame")
        table_wrap.pack(fill="both", expand=True, pady=(4, 0))
        table_wrap.grid_rowconfigure(0, weight=1)
        table_wrap.grid_columnconfigure(0, weight=1)

        columns = ("box_idx", "class_id", "class_name", "bbox")
        self.box_tree = ttk.Treeview(
            table_wrap,
            columns=columns,
            show="headings",
            style="Modern.Treeview",
            selectmode="browse",
        )
        self.box_tree.heading("box_idx", text="#")
        self.box_tree.heading("class_id", text="ID")
        self.box_tree.heading("class_name", text="Tên biển báo")
        self.box_tree.heading("bbox", text="Tọa độ (xc, yc, w, h)")

        self.box_tree.column("box_idx", width=34, minwidth=30, anchor="center", stretch=False)
        self.box_tree.column("class_id", width=40, minwidth=35, anchor="center", stretch=False)
        self.box_tree.column("class_name", width=155, minwidth=100, anchor="w", stretch=True)
        self.box_tree.column("bbox", width=130, minwidth=110, anchor="center", stretch=False)

        self.box_tree.tag_configure(
            "selected_class",
            background=PALETTE["box_highlight_row"],
            font=("Segoe UI", 9, "bold"),
        )

        tree_scroll_y = ttk.Scrollbar(table_wrap, orient="vertical", command=self.box_tree.yview)
        self.box_tree.configure(yscrollcommand=tree_scroll_y.set)
        self.box_tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll_y.grid(row=0, column=1, sticky="ns")

        # ── 3. BOTTOM NAVIGATION BAR ─────────────────────────────────────────
        nav_bar = tk.Frame(
            self.root,
            bg=PALETTE["card"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        nav_bar.grid(row=2, column=0, sticky="ew", padx=10, pady=(6, 10))

        nav_inner = ttk.Frame(nav_bar, style="Card.TFrame", padding=(12, 8))
        nav_inner.pack(fill="x")

        self.prev_img_btn = ttk.Button(
            nav_inner,
            text="<< Ảnh trước",
            style="Secondary.TButton",
            command=lambda: self._step_image(-1),
        )
        self.prev_img_btn.pack(side="left")

        self.progress_label = ttk.Label(
            nav_inner,
            textvariable=self.progress_var,
            style="Card.TLabel",
            font=("Segoe UI", 10, "bold"),
            width=16,
            anchor="center",
        )
        self.progress_label.pack(side="left", padx=10)

        self.next_img_btn = ttk.Button(
            nav_inner,
            text="Ảnh tiếp theo >>",
            style="Primary.TButton",
            command=lambda: self._step_image(1),
        )
        self.next_img_btn.pack(side="left")

        ttk.Separator(nav_inner, orient="vertical").pack(
            side="left", fill="y", padx=14, pady=2
        )

        ttk.Label(nav_inner, text="Nhảy tới ảnh số:", style="Card.TLabel").pack(
            side="left", padx=(0, 6)
        )
        self.jump_entry = ttk.Entry(nav_inner, textvariable=self.jump_index_var, width=7)
        self.jump_entry.pack(side="left", padx=(0, 6))

        self.jump_btn = ttk.Button(
            nav_inner,
            text="Đi",
            style="Secondary.TButton",
            command=self._on_jump_to_index,
        )
        self.jump_btn.pack(side="left")

        ttk.Label(
            nav_inner,
            textvariable=self.stem_badge_var,
            style="Muted.TLabel",
        ).pack(side="left", padx=(14, 0))

        ttk.Label(
            nav_inner,
            textvariable=self.status_hint_var,
            style="Muted.TLabel",
        ).pack(side="right")

    def _add_legend_chip(self, parent: ttk.Frame, color: str, text: str) -> None:
        wrap = ttk.Frame(parent, style="Toolbar.TFrame")
        wrap.pack(side="left", padx=(0, 8))
        swatch = tk.Canvas(
            wrap,
            width=12,
            height=12,
            bg=PALETTE["card"],
            highlightthickness=0,
        )
        swatch.create_rectangle(1, 1, 11, 11, fill=color, outline="#0F172A", width=1)
        swatch.pack(side="left", padx=(0, 4))
        ttk.Label(wrap, text=text, style="Muted.TLabel").pack(side="left")

    def _create_sidebar_card(
        self, parent: tk.Widget, title: str, row: int, expand: bool = False
    ) -> ttk.Frame:
        outer = tk.Frame(
            parent,
            bg=PALETTE["card"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        pady = (0, 8) if not expand else (0, 0)
        outer.grid(row=row, column=0, sticky="nsew" if expand else "ew", pady=pady)
        inner = ttk.Frame(outer, style="Card.TFrame", padding=(12, 10))
        inner.pack(fill="both", expand=True)
        ttk.Label(inner, text=title, style="SectionTitle.TLabel").pack(
            anchor="w", pady=(0, 4)
        )
        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=(0, 6))
        return inner

    def _add_kv_row(
        self, parent: ttk.Frame, row: int, label: str, var: tk.StringVar
    ) -> None:
        ttk.Label(parent, text=label, style="Muted.TLabel").grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Label(
            parent,
            textvariable=var,
            style="Card.TLabel",
            font=("Segoe UI", 9, "bold"),
            wraplength=220,
        ).grid(row=row, column=1, sticky="w", pady=2)

    def _bind_events(self) -> None:
        self.dataset_combo.bind("<<ComboboxSelected>>", self._on_dataset_selected)
        self.class_combo.bind("<<ComboboxSelected>>", self._on_class_selected)
        self.search_var.trace_add("write", lambda *_: self._refresh_class_list())

        self.search_entry.bind("<Return>", self._on_search_enter)
        self.search_entry.bind("<Escape>", self._on_search_escape)
        self.jump_entry.bind("<Return>", lambda _e: self._on_jump_to_index())

        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.box_tree.bind("<Double-1>", self._on_tree_double_click)

        # Phím tắt điều hướng toàn cục
        self.root.bind_all("<Left>", self._on_key_prev_image)
        self.root.bind_all("<Right>", self._on_key_next_image)
        self.root.bind_all("<a>", self._on_key_prev_image)
        self.root.bind_all("<A>", self._on_key_prev_image)
        self.root.bind_all("<d>", self._on_key_next_image)
        self.root.bind_all("<D>", self._on_key_next_image)
        self.root.bind_all("<Up>", self._on_key_prev_class)
        self.root.bind_all("<Down>", self._on_key_next_class)
        self.root.bind_all("<Control-f>", self._on_shortcut_search)
        self.root.bind_all("<Control-F>", self._on_shortcut_search)

    def _is_text_input_focused(self, event: tk.Event) -> bool:
        widget = event.widget
        if widget is None:
            return False
        return widget.winfo_class() in {"Entry", "TEntry", "Text", "TCombobox"}

    def _on_key_prev_image(self, event: tk.Event) -> None:
        if self._is_text_input_focused(event):
            return
        self._step_image(-1)

    def _on_key_next_image(self, event: tk.Event) -> None:
        if self._is_text_input_focused(event):
            return
        self._step_image(1)

    def _on_key_prev_class(self, event: tk.Event) -> None:
        if self._is_text_input_focused(event):
            return
        self._step_class(-1)

    def _on_key_next_class(self, event: tk.Event) -> None:
        if self._is_text_input_focused(event):
            return
        self._step_class(1)

    def _on_shortcut_search(self, _event: tk.Event) -> str:
        self.search_entry.focus_set()
        self.search_entry.selection_range(0, "end")
        return "break"

    def _on_search_enter(self, _event: tk.Event) -> None:
        if self.filtered_class_ids:
            self.canvas.focus_set()

    def _on_search_escape(self, _event: tk.Event) -> None:
        if self.search_var.get():
            self.search_var.set("")
        self.canvas.focus_set()

    def _clear_search(self) -> None:
        self.search_var.set("")
        self.search_entry.focus_set()

    def _preset_key_for_path(self, target: Path) -> str:
        resolved = target.resolve()
        for key, path in self.dataset_presets.items():
            if path.resolve() == resolved:
                return key
        name = resolved.name or str(resolved)
        self.dataset_presets[name] = resolved
        self.dataset_combo["values"] = list(self.dataset_presets.keys())
        return name

    def _on_dataset_selected(self, _event: tk.Event) -> None:
        key = self.current_dataset_var.get()
        path = self.dataset_presets.get(key)
        if path is not None:
            self.load_dataset(path)
        self.canvas.focus_set()

    def _on_browse_dataset(self) -> None:
        initial = str(self.dataset_index.dataset_dir) if self.dataset_index else "."
        chosen = filedialog.askdirectory(
            parent=self.root,
            title="Chọn thư mục dataset YOLO (chứa images/, labels/, classes.csv)",
            initialdir=initial,
        )
        if not chosen:
            return
        chosen_path = Path(chosen).resolve()
        key = self._preset_key_for_path(chosen_path)
        self.current_dataset_var.set(key)
        self.load_dataset(chosen_path)

    def load_dataset(self, dataset_dir: Path) -> None:
        if not dataset_dir.is_dir():
            messagebox.showwarning(
                "Không tìm thấy thư mục",
                f"Thư mục dataset không tồn tại:\n{dataset_dir}",
                parent=self.root,
            )
            self.dataset_index = DatasetIndex(
                dataset_dir=dataset_dir,
                classes={i: ClassInfo(i, f"Class {i}") for i in range(83)},
                samples_by_split={s: [] for s in SPLITS},
                class_samples={i: {"all": [], "train": [], "val": [], "test": []} for i in range(83)},
                class_box_counts={i: {"all": 0, "train": 0, "val": 0, "test": 0} for i in range(83)},
                total_images_by_split={"all": 0, "train": 0, "val": 0, "test": 0},
            )
        else:
            self.root.config(cursor="watch")
            self.root.update_idletasks()
            try:
                self.dataset_index = load_dataset_index(dataset_dir)
            finally:
                self.root.config(cursor="")

        # Cập nhật nhãn số lượng ảnh cho các split radio buttons
        totals = self.dataset_index.total_images_by_split
        for split_key, rb in self.split_radios.items():
            rb.configure(text=f"{SPLIT_LABELS[split_key]} ({totals.get(split_key, 0)})")

        self._refresh_class_list(preserve_class=True)

    def _on_split_changed(self) -> None:
        self._refresh_class_list(preserve_class=True)
        self.canvas.focus_set()

    def _format_class_option(self, class_id: int) -> str:
        assert self.dataset_index is not None
        info = self.dataset_index.classes[class_id]
        split = self.current_split_var.get()
        img_count = len(self.dataset_index.class_samples[class_id][split])
        return f"{info.id} - {info.name} ({img_count} ảnh)"

    def _refresh_class_list(self, preserve_class: bool = True) -> None:
        if self.dataset_index is None:
            return

        query_raw = self.search_var.get().strip()
        query_norm = strip_accents(query_raw)
        previous_cid = self.current_class_id if preserve_class else None

        matched_ids: List[int] = []
        for cid, info in self.dataset_index.classes.items():
            if not query_norm:
                matched_ids.append(cid)
                continue
            searchable = f"{cid} {info.name} {strip_accents(info.name)} {strip_accents(info.tts_text)}"
            if query_norm in searchable.lower():
                matched_ids.append(cid)

        self.filtered_class_ids = matched_ids
        options = [self._format_class_option(cid) for cid in matched_ids]
        self.class_combo["values"] = options

        if not matched_ids:
            self.current_class_id = None
            self.selected_class_display_var.set("Không tìm thấy lớp phù hợp")
            self._load_current_class_samples()
            return

        if previous_cid in matched_ids:
            target_idx = matched_ids.index(previous_cid)
        else:
            # Ưu tiên lớp đầu tiên có ít nhất 1 ảnh nếu đang tìm kiếm mới
            split = self.current_split_var.get()
            non_empty = next(
                (
                    idx
                    for idx, cid in enumerate(matched_ids)
                    if self.dataset_index.class_samples[cid][split]
                ),
                0,
            )
            target_idx = non_empty

        self.current_class_id = matched_ids[target_idx]
        self.selected_class_display_var.set(options[target_idx])
        self._load_current_class_samples()

    def _on_class_selected(self, _event: tk.Event) -> None:
        idx = self.class_combo.current()
        if 0 <= idx < len(self.filtered_class_ids):
            self.current_class_id = self.filtered_class_ids[idx]
            self._load_current_class_samples()
        self.canvas.focus_set()

    def _step_class(self, delta: int) -> None:
        if not self.filtered_class_ids:
            return
        if self.current_class_id in self.filtered_class_ids:
            idx = self.filtered_class_ids.index(self.current_class_id)
            new_idx = max(0, min(len(self.filtered_class_ids) - 1, idx + delta))
        else:
            new_idx = 0
        if self.filtered_class_ids[new_idx] == self.current_class_id:
            return
        self.current_class_id = self.filtered_class_ids[new_idx]
        self.selected_class_display_var.set(self._format_class_option(self.current_class_id))
        self._load_current_class_samples()

    def _select_class_by_id(self, class_id: int) -> None:
        if self.dataset_index is None or class_id not in self.dataset_index.classes:
            return
        if class_id not in self.filtered_class_ids:
            self.search_var.set("")
        if class_id in self.filtered_class_ids:
            self.current_class_id = class_id
            self.selected_class_display_var.set(self._format_class_option(class_id))
            self._load_current_class_samples()

    def _load_current_class_samples(self) -> None:
        if self.dataset_index is None or self.current_class_id is None:
            self.current_samples = []
            self.current_image_idx = 0
            self._update_class_sidebar()
            self._display_current_image()
            return

        split = self.current_split_var.get()
        self.current_samples = self.dataset_index.class_samples[self.current_class_id][split]
        self.current_image_idx = 0
        self._update_class_sidebar()
        self._display_current_image()

    def _update_class_sidebar(self) -> None:
        if self.dataset_index is None or self.current_class_id is None:
            self.cls_title_var.set("Chưa chọn lớp")
            self.cls_tts_var.set("—")
            self.cls_stats_var.set("Train: 0 | Val: 0 | Test: 0 | Tổng: 0")
            return

        cid = self.current_class_id
        info = self.dataset_index.classes[cid]
        samples = self.dataset_index.class_samples[cid]
        boxes = self.dataset_index.class_box_counts[cid]

        self.cls_title_var.set(f"[{info.id}] {info.name}")
        tts_display = f"TTS: \"{info.tts_text}\"" if info.tts_text else "TTS: (chưa có)"
        self.cls_tts_var.set(tts_display)
        self.cls_stats_var.set(
            f"Ảnh — Train: {len(samples['train'])} | Val: {len(samples['val'])} | "
            f"Test: {len(samples['test'])} | Tổng: {len(samples['all'])} ({boxes['all']} boxes)"
        )

    def _step_image(self, delta: int) -> None:
        total = len(self.current_samples)
        if total == 0:
            return
        new_idx = max(0, min(total - 1, self.current_image_idx + delta))
        if new_idx != self.current_image_idx:
            self.current_image_idx = new_idx
            self._display_current_image()

    def _on_jump_to_index(self) -> None:
        total = len(self.current_samples)
        if total == 0:
            return
        raw = self.jump_index_var.get().strip()
        if not raw:
            return
        try:
            one_based = int(raw)
        except ValueError:
            messagebox.showwarning(
                "Số thứ tự không hợp lệ",
                f"Vui lòng nhập số nguyên từ 1 đến {total}.",
                parent=self.root,
            )
            return
        clamped = max(1, min(total, one_based))
        self.current_image_idx = clamped - 1
        self.jump_index_var.set(str(clamped))
        self._display_current_image()
        self.canvas.focus_set()

    def _display_current_image(self) -> None:
        total = len(self.current_samples)
        self._update_window_title()

        if total == 0:
            self._cached_image_path = None
            self._cached_pil_image = None
            self._image_load_error = None
            self.progress_var.set("Ảnh 0 / 0")
            self.stem_badge_var.set("")
            self.jump_index_var.set("")
            self.prev_img_btn.configure(state="disabled")
            self.next_img_btn.configure(state="disabled")
            self.img_stem_var.set("—")
            self.img_size_var.set("—")
            self.img_split_var.set(SPLIT_LABELS.get(self.current_split_var.get(), "—"))
            self.img_box_count_var.set("0")
            self._clear_box_table()
            self._redraw_canvas()
            return

        sample = self.current_samples[self.current_image_idx]
        self.progress_var.set(f"Ảnh {self.current_image_idx + 1} / {total}")
        self.stem_badge_var.set(f"[{SPLIT_LABELS[sample.split]}] {sample.image_path.name}")
        self.jump_index_var.set(str(self.current_image_idx + 1))

        self.prev_img_btn.configure(state="normal" if self.current_image_idx > 0 else "disabled")
        self.next_img_btn.configure(
            state="normal" if self.current_image_idx < total - 1 else "disabled"
        )

        # Nạp ảnh PIL (cache theo path)
        if self._cached_image_path != sample.image_path:
            self._cached_image_path = sample.image_path
            self._image_load_error = None
            try:
                with Image.open(sample.image_path) as raw_img:
                    transposed = ImageOps.exif_transpose(raw_img)
                    self._cached_pil_image = transposed.convert("RGB")
            except Exception as exc:
                self._cached_pil_image = None
                self._image_load_error = f"Không thể mở ảnh: {sample.image_path.name}\n({exc})"

        if self._cached_pil_image is not None:
            w, h = self._cached_pil_image.size
            self.img_size_var.set(f"{w} × {h} px")
        else:
            self.img_size_var.set("Không đọc được")

        self.img_stem_var.set(f"{sample.stem} ({sample.image_path.suffix.lower()})")
        self.img_split_var.set(SPLIT_LABELS.get(sample.split, sample.split))
        self.img_box_count_var.set(str(len(sample.boxes)))

        self._populate_box_table(sample)
        self._redraw_canvas()

    def _update_window_title(self) -> None:
        if self.dataset_index is None:
            return
        ds_name = self.dataset_index.dataset_dir.name
        split_name = SPLIT_LABELS.get(self.current_split_var.get(), "")
        if self.current_class_id is not None and self.current_class_id in self.dataset_index.classes:
            cls_info = self.dataset_index.classes[self.current_class_id]
            cls_part = f"[{cls_info.id}] {cls_info.name}"
        else:
            cls_part = "Chưa chọn lớp"
        self.root.title(
            f"TSD-Voice-Alert Dataset Viewer — {ds_name} | {split_name} | {cls_part}"
        )

    def _clear_box_table(self) -> None:
        for item in self.box_tree.get_children():
            self.box_tree.delete(item)

    def _populate_box_table(self, sample: ImageSample) -> None:
        self._clear_box_table()
        assert self.dataset_index is not None

        for idx, box in enumerate(sample.boxes, start=1):
            cls_info = self.dataset_index.classes.get(
                box.class_id, ClassInfo(box.class_id, f"Class {box.class_id}")
            )
            coords = f"{box.x_center:.3f}, {box.y_center:.3f}, {box.width:.3f}, {box.height:.3f}"
            tags = ("selected_class",) if box.class_id == self.current_class_id else ()
            self.box_tree.insert(
                "",
                "end",
                iid=str(idx - 1),
                values=(idx, box.class_id, cls_info.name, coords),
                tags=tags,
            )

    def _on_tree_double_click(self, _event: tk.Event) -> None:
        selected = self.box_tree.selection()
        if not selected:
            return
        values = self.box_tree.item(selected[0], "values")
        if len(values) >= 2:
            try:
                cid = int(values[1])
                self._select_class_by_id(cid)
            except ValueError:
                pass

    def _on_canvas_click(self, event: tk.Event) -> None:
        self.canvas.focus_set()
        items = self.canvas.find_overlapping(event.x - 2, event.y - 2, event.x + 2, event.y + 2)
        for item_id in reversed(items):
            for tag in self.canvas.gettags(item_id):
                if tag in self._canvas_box_tag_map:
                    box_idx = self._canvas_box_tag_map[tag]
                    iid = str(box_idx)
                    if self.box_tree.exists(iid):
                        self.box_tree.selection_set(iid)
                        self.box_tree.see(iid)
                    return

    def _on_canvas_configure(self, event: tk.Event) -> None:
        new_size = (event.width, event.height)
        if new_size == self._last_canvas_size or event.width < 10 or event.height < 10:
            return
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(45, self._on_resize_debounced)

    def _on_resize_debounced(self) -> None:
        self._resize_after_id = None
        self._redraw_canvas()

    def _redraw_canvas(self) -> None:
        self.canvas.delete("all")
        self._canvas_box_tag_map.clear()

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return
        self._last_canvas_size = (cw, ch)

        if self.dataset_index is None or not self.dataset_index.dataset_dir.is_dir():
            self._draw_empty_message(
                cw,
                ch,
                "Không tìm thấy thư mục dữ liệu hợp lệ.\n"
                "Hãy dùng nút 'Chọn thư mục…' hoặc tham số --dataset-dir.",
            )
            return

        if not self.current_samples:
            self._draw_empty_message(
                cw,
                ch,
                "Không có ảnh nào cho class này trong tập đã chọn",
            )
            return

        if self._cached_pil_image is None:
            self._draw_empty_message(
                cw,
                ch,
                self._image_load_error or "Không thể tải ảnh.",
            )
            return

        orig_w, orig_h = self._cached_pil_image.size
        if orig_w <= 0 or orig_h <= 0:
            self._draw_empty_message(cw, ch, "Kích thước ảnh không hợp lệ.")
            return

        # Co giãn vừa khung canvas, giữ nguyên aspect ratio
        pad = 16
        avail_w = max(1, cw - pad * 2)
        avail_h = max(1, ch - pad * 2)
        scale = min(avail_w / orig_w, avail_h / orig_h)
        disp_w = max(1, int(round(orig_w * scale)))
        disp_h = max(1, int(round(orig_h * scale)))

        resampling = (
            Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        )
        resized = self._cached_pil_image.resize((disp_w, disp_h), resampling)
        self._tk_photo = ImageTk.PhotoImage(resized)

        offset_x = (cw - disp_w) // 2
        offset_y = (ch - disp_h) // 2

        self.canvas.create_image(offset_x, offset_y, anchor="nw", image=self._tk_photo)

        if not self.show_boxes_var.get():
            return

        sample = self.current_samples[self.current_image_idx]

        # Vẽ các class khác trước, class đang chọn vẽ sau để nổi bật đè lên trên
        ordered_boxes = sorted(
            enumerate(sample.boxes),
            key=lambda pair: 1 if pair[1].class_id == self.current_class_id else 0,
        )

        for box_idx, box in ordered_boxes:
            is_selected = box.class_id == self.current_class_id
            x1 = offset_x + (box.x_center - box.width / 2.0) * disp_w
            y1 = offset_y + (box.y_center - box.height / 2.0) * disp_h
            x2 = offset_x + (box.x_center + box.width / 2.0) * disp_w
            y2 = offset_y + (box.y_center + box.height / 2.0) * disp_h

            # Giữ bbox nằm trong vùng hiển thị hợp lý
            x1_c = max(offset_x, min(offset_x + disp_w, x1))
            y1_c = max(offset_y, min(offset_y + disp_h, y1))
            x2_c = max(offset_x, min(offset_x + disp_w, x2))
            y2_c = max(offset_y, min(offset_y + disp_h, y2))

            border_color = PALETTE["box_selected"] if is_selected else PALETTE["box_other"]
            badge_bg = PALETTE["box_selected_bg"] if is_selected else PALETTE["box_other_bg"]
            line_width = 3 if is_selected else 1.5
            tag_name = f"bbox_{box_idx}"
            self._canvas_box_tag_map[tag_name] = box_idx

            self.canvas.create_rectangle(
                x1_c,
                y1_c,
                x2_c,
                y2_c,
                outline=border_color,
                width=line_width,
                tags=(tag_name,),
            )

            if self.show_labels_var.get():
                cls_info = self.dataset_index.classes.get(
                    box.class_id, ClassInfo(box.class_id, f"Class {box.class_id}")
                )
                label_text = f" {box.class_id} · {truncate_text(cls_info.name, 26)} "
                font_spec = ("Segoe UI", 9, "bold") if is_selected else ("Segoe UI", 8, "bold")

                # Đặt nhãn ở mép trên box; nếu sát mép trên canvas thì đẩy vào phía dưới mép trên
                text_y = y1_c - 4
                anchor = "sw"
                if y1_c < 24:
                    text_y = y1_c + 4
                    anchor = "nw"

                text_x = max(4.0, min(float(cw - 140), x1_c))

                text_id = self.canvas.create_text(
                    text_x,
                    text_y,
                    text=label_text,
                    anchor=anchor,
                    fill=border_color,
                    font=font_spec,
                    tags=(tag_name,),
                )
                tbbox = self.canvas.bbox(text_id)
                if tbbox:
                    bg_id = self.canvas.create_rectangle(
                        tbbox[0] - 2,
                        tbbox[1] - 1,
                        tbbox[2] + 2,
                        tbbox[3] + 1,
                        fill=badge_bg,
                        outline=border_color,
                        width=1,
                        tags=(tag_name,),
                    )
                    self.canvas.tag_lower(bg_id, text_id)

    def _draw_empty_message(self, cw: int, ch: int, message: str) -> None:
        box_w = min(540, max(280, cw - 80))
        box_h = 110
        cx, cy = cw // 2, ch // 2
        self.canvas.create_rectangle(
            cx - box_w // 2,
            cy - box_h // 2,
            cx + box_w // 2,
            cy + box_h // 2,
            fill=PALETTE["canvas_empty_card"],
            outline="#334155",
            width=1.5,
        )
        self.canvas.create_text(
            cx,
            cy,
            text=message,
            fill=PALETTE["canvas_text"],
            font=("Segoe UI", 12, "bold"),
            justify="center",
            width=box_w - 40,
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ứng dụng GUI duyệt tập dữ liệu YOLO biển báo giao thông (0-82)."
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Đường dẫn thư mục dataset (mặc định: ../raw_balanced, fallback ../raw hoặc ./data/raw)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    dataset_dir = resolve_default_dataset_dir(args.dataset_dir)

    root = tk.Tk()
    DatasetViewerApp(root, dataset_dir)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
