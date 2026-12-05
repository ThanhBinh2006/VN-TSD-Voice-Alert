# TSD-Voice-Alert — Nhận diện & Cảnh báo Biển báo Giao thông Việt Nam bằng Giọng nói

[![CI](https://github.com/ThanhBinh2006/VN-TSD-Voice-Alert/actions/workflows/ci.yml/badge.svg)](https://github.com/ThanhBinh2006/VN-TSD-Voice-Alert/actions/workflows/ci.yml)
[![CD](https://github.com/ThanhBinh2006/VN-TSD-Voice-Alert/actions/workflows/cd.yml/badge.svg)](https://github.com/ThanhBinh2006/VN-TSD-Voice-Alert/actions/workflows/cd.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20--%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![YOLO26m](https://img.shields.io/badge/Ultralytics-YOLO26m-00FFFF)](configs/pipelines/yolo.yaml)
[![W&B](https://img.shields.io/badge/Tracking-Weights%20%26%20Biases-FFBE00?logo=weightsandbiases&logoColor=black)](configs/shared.yaml)

Hệ thống mô phỏng hỗ trợ lái xe nâng cao (**ADAS**) cho phép phát hiện **83 lớp biển báo giao thông Việt Nam (0–82)** theo chuẩn QCVN 41:2019/BGTVT từ ảnh và video hành trình, kết hợp **tinh chỉnh ngữ cảnh đồng xuất hiện 83×83** và **cảnh báo bằng giọng nói tiếng Việt** đồng bộ theo vị trí ba vùng (`trái` / `phía trước` / `phải`).

Dự án chuẩn hóa về một mô hình phát hiện đối tượng gọn nhẹ, độ chính xác cao trên bộ dữ liệu **0,00% rò rỉ dữ liệu**:
- **YOLO26m** (One-stage detector, 20,41M tham số / 68,4 GFLOPs sau hợp nhất) — [`ts_alert/pipelines/yolo/`](ts_alert/pipelines/yolo/)

---

## Mục lục
1. [Tính năng chính & Kiến trúc hệ thống](#1-tính-năng-chính--kiến-trúc-hệ-thống)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Dữ liệu & Tiền xử lý](#3-dữ-liệu--tiền-xử-lý)
4. [Cài đặt & Thiết lập môi trường](#4-cài-đặt--thiết-lập-môi-trường)
5. [Hướng dẫn các cách chạy](#5-hướng-dẫn-các-cách-chạy)
6. [Hệ thống cấu hình phân tầng](#6-hệ-thống-cấu-hình-phân-tầng)
7. [Phiên bản công nghệ](#7-phiên-bản-công-nghệ)
8. [Quy trình đánh giá & Kết quả thực nghiệm](#8-quy-trình-đánh-giá--kết-quả-thực-nghiệm)
9. [CI/CD & Triển khai Docker](#9-cicd--triển-khai-docker)
10. [Thành viên, Phân công & Quy trình Git](#10-thành-viên-phân-công--quy-trình-git)
11. [Tài liệu tham khảo](#11-tài-liệu-tham-khảo)

---

## 1. Tính năng chính & Kiến trúc hệ thống

- **Suy luận YOLO26m tích hợp tinh chỉnh ngữ cảnh 83×83**: [`YoloDetector`](ts_alert/pipelines/yolo/infer.py) bảo vệ an toàn đa luồng bằng `RLock`, gắn móc hậu xử lý trước NMS trích xuất **Top-3 lớp ứng viên** (`candidates`) cho [`ContextRefiner`](ts_alert/postprocess/context_refiner.py) (`lambda_context=0.25`, `min_context_conf=0.40`, `damping_beta=5.0`) trên cả ảnh tĩnh, video trực tiếp lẫn xuất tệp ngoại tuyến.
- **Kiến trúc video hai luồng đệm trước 5 giây + nội suy 60 FPS**:
  - **Luồng 1 (`_inference_loop`)**: Giải mã chọn lọc các khung khóa theo `frame_stride` (mặc định `15`, đồng bộ 1 nguồn từ `configs/shared.yaml`) bằng `grab()`/`CAP_PROP_POS_MSEC`, chạy YOLO26m → ContextRefiner → phân vùng vị trí → lưu SQLite → khử lặp (`Deduplicator`) → phát gói JSON `boxes` siêu nhẹ qua SSE. Tự nghỉ chờ khi đệm đủ `5.0s` phía trước và tự nhảy bỏ qua khung khóa khi CPU chậm hơn đồng hồ phát thực tế để video không bao giờ khựng.
  - **Luồng 2 (`_tts_loop`)**: Tổng hợp giọng nói tiếng Việt bất đồng bộ theo **chuỗi dự phòng 3 tầng**: `gTTS` (kèm bộ nhớ đệm nguyên tử SHA-256) → `pyttsx3` ngoại tuyến → `Web Speech API` (`window.speechSynthesis`) trên trình duyệt.
  - **Trình duyệt (`app/static/app.js`)**: Phát nguyên bản thẻ `<video>` HTML5 ở **30/60 FPS** (hỗ trợ HTTP Range) kết hợp lớp `<canvas>` vẽ khung bao mượt ở **60 FPS** bằng **nội suy tuyến tính giữa 2 khung khóa liền kề**, đồng bộ giọng nói (`1.8×`, tự ngắt khi đi qua biển), bảng phụ đề LED và dải đường ba làn.
- **Quy trình đánh giá 6 bước chuẩn hóa**: Suy luận 1 lượt với `raw_conf=0.01`, quét 99 ngưỡng tin cậy tìm đỉnh Macro-F1, tính nhóm COCO (`mAP50-95`, `mAP50`, `mAP75`, `AR100`), ma trận nhầm lẫn xuyên lớp $84 \times 84$, đo FPS/Latency và đồng bộ đầy đủ lên Weights & Biases.
- **Lưu trữ bền vững SQLite**: Quản lý vòng đời phiên, kết quả nhận diện theo khung hình, lịch sử cảnh báo giọng nói và thống kê tổng hợp.

```text
                    ┌── GET /api/jobs/<id>/source (HTTP Range) ──► HTML5 <video> (30/60 FPS)
                    │                                                       │ video.currentTime
Video Upload ──► Flask ──► VideoSessionManager (2 luồng nền, đệm trước 5s) │
                            ├── Luồng 1 (_inference_loop):                  ▼
                            │     grab(frame_stride=15) ─► YOLO26m (Top-3) ─► ContextRefiner (83×83)
                            │     ─► position ─► SQLite ─► Deduplicator ─► SSE `boxes` (JSON)
                            │                                  │                 │
                            └── Luồng 2 (_tts_loop): ◄── tts_queue               ▼
                                  gTTS (cache SHA-256) ─► pyttsx3 ─► Web Speech  Canvas 60 FPS
                                  ─► SQLite ─► SSE `alert` / `tts_idle` ────────► (Nội suy tuyến tính
                                                                                   + Giọng nói + LED)
```

Chi tiết kiến trúc và hợp đồng dữ liệu xem tại [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) và [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md).

---

## 2. Cấu trúc thư mục

```text
TSD-Voice-Alert/
├── .github/workflows/
│   ├── ci.yml                       # CI: validate syntax/config, pytest (188 tests), web smoke
│   └── cd.yml                       # CD: verify gate, build & push Docker GHCR, package release
├── analysis/                        # Khám phá dữ liệu (EDA) & xuất biểu đồ
│   ├── eda.py                       # Router tự nhận diện raw / processed
│   ├── eda_raw.py                   # 8 biểu đồ phân tích tập thô
│   ├── eda_processed.py             # 9 biểu đồ phân tích & kiểm tra rò rỉ tập processed
│   └── helpers/                     # dHash 1024-bit, clustering, leakage, box_metrics, quality
├── app/                             # Ứng dụng Web Flask & REST/SSE API
│   ├── main.py                      # Entrypoint Web (python -m app.main)
│   ├── store_memory.py              # Fallback lưu log trên RAM (--store memory)
│   ├── fake.py                      # Chế độ giả lập demo nhanh (--fake)
│   ├── static/                      # app.js (643 dòng), app.css, fonts offline
│   └── templates/index.html         # Giao diện người dùng tiếng Việt
├── configs/
│   ├── classes.csv                  # 83 lớp biển báo Việt Nam (id, name, tts_text)
│   ├── shared.yaml                  # Cấu hình chung (99 dòng gọn sạch, frame_stride=15)
│   ├── pipelines/yolo.yaml          # Kế thừa shared.yaml; siêu tham số YOLO26m tối ưu
│   └── runtime/
│       ├── local.yaml               # Thiết bị & workers cho máy cá nhân
│       └── kaggle.yaml              # Cấu hình 2× T4 GPU & đường dẫn /kaggle/...
├── docs/                            # Tài liệu kiến trúc, Data Contract & phân tích dữ liệu
├── models/
│   ├── context/                     # Ma trận đồng xuất hiện 83×83 (tracked trực tiếp trong Git)
│   └── yolo/                        # Đặt trọng số YOLO26m đã huấn luyện (best.pt)
├── notebooks/                       # Các notebook EDA, tiền xử lý, huấn luyện Kaggle & demo
├── tests/                           # Bộ kiểm thử tự động (24 tệp, 188 test cases)
├── tools/                           # CLI: preprocess, train, sweep, eval, pipeline, pack, kaggle
├── ts_alert/
│   ├── pipeline.py                  # Luồng xử lý ảnh tĩnh & xuất video trọn tệp ngoại tuyến
│   ├── types.py                     # Kiểu chuẩn Detection, SpeechEvent
│   ├── config/resolve.py            # Gộp cấu hình nhiều tầng
│   ├── data/                        # preprocess_offline (6 bước), preprocess_online (+occlusion)
│   ├── db/                          # SQLite schema & Repository (ResultStore)
│   ├── eval/                        # evaluate_best_model, compute_pr_curve, compute_metrics, FPS
│   ├── pipelines/yolo/              # YoloPipeline, OcclusionDetectionTrainer, YoloDetector
│   ├── postprocess/                 # context_refiner, position, draw_layer, dedup, tts, merge_av
│   ├── runtime/                     # video_session (2 luồng), video_io, run_dir, pack
│   └── utils/                       # io, seed
├── Dockerfile                       # Container chạy cục bộ / triển khai (non-root, CPU-ready)
├── .dockerignore
├── .env.example                     # Mẫu biến môi trường (Kaggle CLI, W&B)
├── CONTRIBUTING.md
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 3. Dữ liệu & Tiền xử lý

- **Nguồn dữ liệu thô**: Khởi tạo từ tập công khai trên Hugging Face ([`star092304/Traffic-sign-detection-VietNam`](https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam)) kết hợp các lớp biển báo bổ sung, chuẩn hóa thành **83 lớp (0–82)** theo QCVN 41:2019/BGTVT trong [`configs/classes.csv`](configs/classes.csv) (10.231 ảnh thô, 19.939 khung bao).
- **Bộ dữ liệu đã tiền xử lý công bố trên Kaggle**: [`zero001206/tsd-voice-alert-preprocessed-data`](https://www.kaggle.com/datasets/zero001206/tsd-voice-alert-preprocessed-data).
- **Tiền xử lý Offline 6 bước** ([`ts_alert/data/preprocess_offline.py`](ts_alert/data/preprocess_offline.py)):
  1. Lọc bỏ khung bao siêu nhỏ `< 8px` trên canvas `640×640` (loại 1.287 khung nhiễu mờ → 0,00% khung siêu nhỏ).
  2. Gom cụm bối cảnh chuỗi video bằng **dHash 1024-bit** (`hash_size=32`, `hamming_threshold=100`, Union–Find).
  3. Phân bổ cụm đa mục tiêu (300 lượt) giữ đủ **83/83 lớp** và cân bằng ảnh tối (`dark_threshold=85.0`) / ảnh mờ (`blur_threshold=10.0`).
  4. Tăng cường có kiểm soát cho lớp thiểu số trong Train (tối đa `10` ảnh/lớp, từ chối mọi ảnh có dHash $\le 100$ bit so với Val/Test → thêm 310 ảnh an toàn).
  5. Chuẩn hóa **letterbox `640×640`** đệm viền đen (`pad_value=0`) bảo toàn tỷ lệ khung hình.
  6. Đối soát dHash hậu chuẩn hóa sau nén JPEG và dồn cụm xuyên tập → đạt **0,00% rò rỉ dữ liệu**.

| Tập dữ liệu (sau tiền xử lý) | Số ảnh | Tỉ lệ ảnh | Số khung bao | Tỉ lệ khung | Độ phủ lớp |
|---|---:|---:|---:|---:|:---:|
| **Train** *(gồm 310 ảnh tăng cường)* | 9.255 | 87,80% | 16.517 | 87,11% | **83 / 83** |
| **Val** | 648 | 6,15% | 1.281 | 6,76% | **83 / 83** |
| **Test** | 638 | 6,05% | 1.164 | 6,14% | **83 / 83** |
| **Tổng cộng** | **10.541** | **100,00%** | **18.962** | **100,00%** | **83 / 83** |

- **Tiền xử lý Online khi huấn luyện** ([`ts_alert/data/preprocess_online.py`](ts_alert/data/preprocess_online.py), mặc định bật trong [`configs/pipelines/yolo.yaml`](configs/pipelines/yolo.yaml)):
  - `mosaic=1.0`, `mixup=0.15`, `scale=0.5`, `translate=0.1`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`.
  - **Tắt lật ngang (`hflip=false`)** để bảo toàn ý nghĩa định hướng trái/phải của biển báo.
  - **Che khuất một phần góc/cạnh có kiểm soát** (`OcclusionDetectionTrainer`, `occlusion_p=0.30`, `occlusion_ratio=0.30`, 3 kiểu vật cản `rect`/`ellipse`/`noise` với 5 màu đường phố thực tế).

---

## 4. Cài đặt & Thiết lập môi trường

### 4.1. Cài đặt trên máy cá nhân (Local)

Yêu cầu **Python 3.10 – 3.13** (khuyên dùng **3.11** hoặc **3.12**).

**Windows (PowerShell):**
```powershell
git clone https://github.com/ThanhBinh2006/VN-TSD-Voice-Alert.git
cd VN-TSD-Voice-Alert
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS (Bash):**
```bash
git clone https://github.com/ThanhBinh2006/VN-TSD-Voice-Alert.git
cd VN-TSD-Voice-Alert
python3.11 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Cài đặt cho môi trường cloud không ghi đè PyTorch sẵn có: `pip install -e ".[detect,tracking]"`

### 4.2. Tạo tệp biến môi trường `.env` (tùy chọn cho W&B / Kaggle CLI)

```bash
cp .env.example .env    # PowerShell: Copy-Item .env.example .env
```

- `WANDB_API_KEY`: API key Weights & Biases (khi `require_wandb: true` hoặc `tools.run_sweep`).
- `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_DATASET`: dùng cho `tools.kaggle_push`.

---

## 5. Hướng dẫn các cách chạy

### 5.1. Chạy Web App (`localhost`)

Đặt trọng số đã huấn luyện vào `models/yolo/best.pt`, sau đó khởi chạy Flask:

```bash
# Chạy chế độ đầy đủ (model thật + SQLite mặc định)
python -m app.main

# Chạy chế độ demo nhanh không cần tệp trọng số thật
python -m app.main --fake

# Tuỳ chỉnh host, port hoặc nơi lưu log (sqlite | memory)
python -m app.main --host 0.0.0.0 --port 5000 --store sqlite
```

Mở trình duyệt tại: `http://127.0.0.1:5000`

<details>
<summary>Các endpoint REST & SSE API trong <code>app/main.py</code></summary>

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/api/health` | Trạng thái server, model, store, `frame_stride` (15), `buffer_ahead_sec` (5.0), cấu hình TTS |
| `POST` | `/api/jobs` | Upload ảnh/video (`form-data`: `file`, `model=yolo`, `frame_stride`, `playback_rate`, `buffer_ahead_sec`) |
| `GET` | `/api/jobs` | Danh sách lịch sử phiên xử lý (`?limit=50&offset=0`) |
| `GET` | `/api/jobs/<id>` | Chi tiết phiên, trạng thái, `% tiến độ`, `infer_fps`, `dropped_frames`, thời gian |
| `GET` | `/api/jobs/<id>/source` | Truyền phát tệp video/ảnh gốc hỗ trợ HTTP Range cho thẻ `<video>` HTML5 |
| `GET` | `/api/jobs/<id>/events` | Luồng SSE đẩy sự kiện `boxes` (tọa độ JSON), `alert`, `tts_idle`, `status`, `done` |
| `POST` | `/api/jobs/<id>/playback` | Đồng bộ vị trí giây, tốc độ phát và thao tác tua từ trình duyệt về máy chủ |
| `POST` | `/api/jobs/<id>/cancel` | Hủy an toàn phiên phân tích video đang chạy |
| `GET` | `/api/jobs/<id>/detections` | Danh sách khung bao + nhãn + vị trí làn lưu trong SQLite |
| `GET` | `/api/jobs/<id>/voice-events` | Danh sách sự kiện cảnh báo giọng nói + URL âm thanh |
| `GET` | `/api/jobs/<id>/voice-events/<eid>/audio` | Nghe/tải tệp âm thanh cảnh báo của từng sự kiện |
| `GET` | `/api/jobs/<id>/result` | Xem/tải kết quả (ảnh đã vẽ khung bao bằng Pillow hoặc nguồn video) |

</details>

---

### 5.2. Chạy xử lý ảnh / video trực tiếp bằng CLI

```bash
# Xử lý trọn tệp ảnh hoặc video (vẽ khung Pillow + ghép âm thanh FFmpeg + lưu SQLite)
python -m tools.run_pipeline --input sample.mp4 --model yolo

# Ghi đè thư mục xuất & ngưỡng tin cậy
python -m tools.run_pipeline --input road.jpg --model yolo --out-dir outputs/demo --set inference.conf_threshold=0.50
```

---

### 5.3. Phân tích dữ liệu (EDA) & Tiền xử lý Offline

```bash
python -m analysis.eda --data-root data/raw
python -m tools.run_preprocess --data-root data/raw
python -m analysis.eda --data-root data/processed
```

---

### 5.4. Huấn luyện, W&B Sweep & Đánh giá

```bash
# Huấn luyện YOLO26m (Ultralytics tự chia đa GPU qua num_gpus, không dùng torchrun)
python -m tools.run_train --pipeline yolo --runtime local --online

# Xem trước cấu hình W&B Bayes Sweep (không cần mạng)
python -m tools.run_sweep --pipeline yolo --dry-run

# Chạy W&B Bayes Sweep (mặc định 5 lượt, Hyperband min_iter=5)
python -m tools.run_sweep --pipeline yolo --runtime local --count 5

# Đánh giá lại checkpoint tốt nhất bằng quy trình 6 bước (Test + Val + PR + CM + FPS)
python -m tools.run_eval --pipeline yolo --runtime local --run-dir outputs/yolo/<run_id>

# Đóng gói toàn bộ sản phẩm của một run thành run.zip
python -m tools.pack_outputs --run-dir outputs/yolo/<run_id>
```

---

### 5.5. Huấn luyện trên Kaggle (2× GPU T4)

```bash
python -m tools.kaggle_push --pipeline yolo --dataset zero001206/tsd-voice-alert-preprocessed-data
python -m tools.kaggle_push --status --pipeline yolo
python -m tools.kaggle_push --pull --pipeline yolo
```

Hoặc chạy trực tiếp [`notebooks/04_train_yolo.ipynb`](notebooks/04_train_yolo.ipynb) / [`notebooks/00_kaggle_train.ipynb`](notebooks/00_kaggle_train.ipynb) trên Kaggle với **Accelerator = GPU T4 ×2** và **Internet = On**.

---

### 5.6. Chạy bộ kiểm thử tự động (`pytest`)

```bash
# Kiểm tra cú pháp frontend & chạy toàn bộ 188 test cases
node --check app/static/app.js
pytest tests/ -q
```

---

## 6. Hệ thống cấu hình phân tầng

[`ts_alert/config/resolve.py`](ts_alert/config/resolve.py) hợp nhất cấu hình theo thứ tự ưu tiên từ thấp đến cao:

```text
1. configs/shared.yaml                    (99 dòng chuẩn sạch — nguồn mặc định duy nhất, frame_stride=15)
2. configs/pipelines/yolo.yaml            (Khai báo `inherits: configs/shared.yaml`, siêu tham số YOLO26m)
3. configs/runtime/<local|kaggle>.yaml    (Thiết bị, num_gpus, workers, đường dẫn Kaggle)
4. File --overrides <path.yaml>           (Do notebook hoặc sweep trial sinh ra)
5. Tham số --set key=value                (Ghi đè nhanh trên CLI)
6. Cờ CLI riêng lẻ                        (--data-root, --online/--no-online, --run-name)
```

Các khóa bất biến (`seed`, `data.*`, `train.batch_size`, `train.epochs`, `train.early_stopping_patience`, `train.amp`, `train.primary_metric`, `eval.*`) được khóa bảo vệ trong `tools/run_sweep.py`.

---

## 7. Phiên bản công nghệ

| Thành phần | Phiên bản (Local) | Ghi chú |
|---|---:|---|
| Python | 3.11 / 3.12 (3.10–3.13) | Khai báo tại [`pyproject.toml`](pyproject.toml) |
| PyTorch / torchvision | 2.9.1 / 0.24.1 | Kaggle dùng bản CUDA cài sẵn |
| Ultralytics | 8.4.175 | Hỗ trợ YOLO26m |
| torchmetrics / pycocotools | 1.9.0 / 2.0.11 | Tính mAP/AR chuẩn COCO |
| OpenCV (headless) | 4.12.0.88 | Giải mã khung hình & xử lý ảnh |
| Pillow / NumPy / pandas / matplotlib | >=10.0 / 2.2.6 / 2.3.3 / 3.10.9 | Vẽ Unicode tiếng Việt & trực quan hóa |
| Flask | 3.1.3 | Web Server, REST & SSE API |
| gTTS / pyttsx3 | 2.5.4 / 2.99 | Tổng hợp giọng nói online / offline |
| imageio-ffmpeg | 0.6.0 | Binary `ffmpeg` ghép audio/video |
| PyYAML / pytest / wandb | 6.0.3 / 9.1.1 / 0.26.1 | Cấu hình, kiểm thử & theo dõi thí nghiệm |

---

## 8. Quy trình đánh giá & Kết quả thực nghiệm

Quy trình đánh giá 6 bước ([`ts_alert/eval/evaluate.py`](ts_alert/eval/evaluate.py)) nạp `best.pt` (chu kỳ 63/73 từ phiên huấn luyện 30/11/2026 trên Kaggle 2× Tesla T4, tìm siêu tham số bằng 5 lượt W&B Bayes Sweep: `AdamW`, `lr=0.00028`, `momentum=0.92532`, `weight_decay=0.00025`, `warmup_epochs=4.56`), suy luận một lượt với `raw_conf=0.01`, quét 99 ngưỡng tìm đỉnh Macro-F1 (`conf*=0.49`, `iou=0.25`; đỉnh Val tại `0.60`), tính COCO mAP/AR, dựng ma trận nhầm lẫn $84 \times 84$ và đo tốc độ:

| Chỉ số đánh giá | Tập Thẩm định (648 ảnh, 1.281 khung) | Tập Kiểm tra (638 ảnh, 1.164 khung) |
| :--- | :---: | :---: |
| **`mAP50-95`** *(chỉ số chính)* | 0,8147 | **0,8209** |
| **`mAP50`** | 0,9619 | **0,9689** |
| **`mAP75`** | 0,9367 | **0,9341** |
| **`AR100`** | 0,8414 | **0,8480** |
| **Macro Precision** *(tại `conf*=0.49`)* | 0,9319 | **0,9687** |
| **Macro Recall** *(tại `conf*=0.49`)* | 0,9366 | **0,9628** |
| **Macro F1-score** *(tại `conf*=0.49`)* | 0,9293 | **0,9597** |
| **PR-AUC** | 0,9258 | **0,9636** |

**Đối chiếu tốc độ suy luận thực đo ($640 \times 640$, batch = 1):**

| Phần cứng & Backend | Độ trễ TB | Tốc độ | Ghi chú triển khai |
| :--- | :---: | :---: | :--- |
| **NVIDIA Tesla T4** (PyTorch CUDA) | 36,00 ms | **27,78 FPS** | Thời gian thực trực tiếp trên GPU |
| **Intel Core i3-1115G4** (PyTorch CPU, `best.pt`) | 415,4 ms | **2,4 FPS** | Được chọn cho Web cục bộ (`frame_stride=15` + đệm 5s + nội suy 60 FPS) |
| **Intel Core i3-1115G4** (OpenVINO FP32) | 1.452,2 ms | 0,7 FPS | Loại bỏ (chậm hơn PyTorch 3,5× trên CPU 2 nhân) |

---

## 9. CI/CD & Triển khai Docker

Dự án tích hợp sẵn hai workflow **GitHub Actions** tự động và ảnh container **Docker**:

### 9.1. Continuous Integration ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))
Tự động chạy trên mọi `push` và `pull_request` vào `main`:
1. **`lint-and-validate`**: Kiểm tra biên dịch AST Python (`compileall`), xác thực cú pháp toàn bộ `configs/**/*.yaml` và đủ 83 lớp `configs/classes.csv`, kiểm tra cú pháp JavaScript (`node --check app/static/app.js`), và chặn commit nhầm `.env` / trọng số nặng.
2. **`test`**: Cài đặt PyTorch CPU wheel nhẹ + `requirements.txt` (có pip cache), chạy toàn bộ **188 bài kiểm thử** (`pytest tests/ -v --junitxml=test-results.xml`) và lưu artifact báo cáo kiểm thử.
3. **`smoke-web`**: Khởi chạy máy chủ Flask ở chế độ `--fake --store sqlite`, kiểm chứng `/` và `/api/health` (`status == "ok"`, `frame_stride == 15`).

### 9.2. Continuous Delivery ([`.github/workflows/cd.yml`](.github/workflows/cd.yml))
Tự động chạy khi merge vào `main`, tạo tag phát hành `v*.*.*` hoặc chạy thủ công (`workflow_dispatch`):
1. **`verify`**: Cổng kiểm chứng chạy lại toàn bộ validate + `pytest` trước khi đóng gói.
2. **`build-and-publish-docker`**: Build ảnh [`Dockerfile`](Dockerfile) với Buildx cache, chạy container smoke test vào `/api/health`, rồi tự động đẩy lên **GitHub Container Registry** (`ghcr.io/<owner>/vn-tsd-voice-alert:latest` và theo tag phiên bản/SHA).
3. **`release-package`**: Build gói Python wheel/sdist (`python -m build`) và tự động tạo GitHub Release kèm tệp phân phối khi gắn tag `v*.*.*`.

### 9.3. Chạy nhanh bằng Docker trên máy cá nhân

```bash
# Build ảnh cục bộ
docker build -t vn-tsd-voice-alert:local .

# Chạy chế độ mô hình thật (gắn trọng số best.pt và thư mục outputs từ máy host)
docker run --rm -p 5000:5000 \
  -v "${PWD}/models/yolo:/app/models/yolo:ro" \
  -v "${PWD}/outputs:/app/outputs" \
  vn-tsd-voice-alert:local

# Hoặc chạy nhanh chế độ mô phỏng (--fake) không cần best.pt
docker run --rm -p 5000:5000 vn-tsd-voice-alert:local \
  python -m app.main --fake --host 0.0.0.0 --port 5000 --store sqlite
```

---

## 10. Thành viên, Phân công & Quy trình Git

| Thành viên | MSSV | Vai trò | Phạm vi phụ trách |
| :--- | :---: | :--- | :--- |
| **Nguyễn Thanh Bình** | 2410355 | Dữ liệu, Tiền xử lý & YOLO26m | `analysis/`, `ts_alert/data/`, `ts_alert/pipelines/yolo/`, `configs/` |
| **Lê Ngô Khôi Nguyên** | 2412338 | Nghiên cứu mô hình & Đánh giá | `ts_alert/eval/`, phân tích PR/CM, `context_refiner.py` |
| **Phạm Minh Đức** | 2410827 | Máy chủ Flask & Giao diện Web | `app/`, `ts_alert/runtime/video_session.py`, `video_io.py` |
| **Trần Xuân Nghi** | 2312253 | Hậu xử lý hình ảnh & Giọng nói | `ts_alert/postprocess/` (position, draw_layer, dedup, tts, merge_av) |
| **Phạm Phùng Đăng Khoa** | 2433156 | Cơ sở dữ liệu, Tài liệu & Tích hợp | `ts_alert/db/`, `docs/`, kiểm thử tích hợp & báo cáo |

Quy ước làm việc chi tiết xem tại [`CONTRIBUTING.md`](CONTRIBUTING.md):
```bash
git checkout main && git pull origin main
git checkout -b feat/<ten-tinh-nang>
node --check app/static/app.js && pytest tests/ -q
git commit -m "feat: mo ta ngan gon thay doi"
git push -u origin feat/<ten-tinh-nang>
```

> **Lưu ý bảo mật**: Không commit `.env`, `models/yolo/*.pt`, `data/`, `outputs/` hay `*.db`. Toàn bộ API key (`WANDB_API_KEY`, `KAGGLE_KEY`) quản lý qua `.env` cục bộ hoặc GitHub/Kaggle Secrets.

---

## 11. Tài liệu tham khảo

1. Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016.
2. Ultralytics YOLO Documentation: https://docs.ultralytics.com
3. QCVN 41:2019/BGTVT — Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ.
4. Bộ dữ liệu gốc biển báo giao thông Việt Nam (Hugging Face): https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam
5. Bộ dữ liệu 83 lớp đã tiền xử lý của dự án (Kaggle): https://www.kaggle.com/datasets/zero001206/tsd-voice-alert-preprocessed-data
