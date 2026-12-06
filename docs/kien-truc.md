# Kiến trúc hệ thống

## Sơ đồ

```
Trình duyệt (React + TypeScript + MUI + Recharts)
      │  REST /api/*            WebSocket /ws/jobs/{id}, /ws/system
      ▼
┌──────────────────────────── Backend API (FastAPI) ───────────────────────────┐
│ api/        datasets · models · training · experiments · evaluation · system │
│ services/   Dataset Manager · Job Manager (launcher) · System Monitor        │
│ models/     ORM (SQLAlchemy)          schemas/  kiểm tra đầu vào (Pydantic)  │
└──────┬──────────────────────┬───────────────────────────┬────────────────────┘
       │ SQL                  │ gửi job                   │ đọc file
       ▼                      ▼                           ▼
 PostgreSQL / SQLite    Redis + Celery worker      storage/  (file)
                        hoặc luồng nền cục bộ        datasets/  runs/  registry/
                              │                      artifacts/ logs/
                              ▼
                 tiến trình con cho mỗi job:  python -m workers.run_job <loại> <id>
                              │  gọi qua Python API
                              ▼
                 ┌──────── training_engine (PyTorch) ────────┐
                 │ trainers · models (registry/plugin)       │
                 │ datasets · losses · optimizers · metrics  │
                 │ callbacks · inference · exporters · stats │
                 └───────────────────────────────────────────┘
                              │ callback
                              ▼
                 events.jsonl · TensorBoard · MLflow · cập nhật DB
```

## Thành phần và trách nhiệm

| # | Thành phần | Vị trí | Trách nhiệm |
|---|---|---|---|
| 1 | Frontend | `frontend/` | Giao diện; chỉ nói chuyện với backend qua REST và WebSocket |
| 2 | Backend API | `backend/app/api`, `main.py` | Kiểm tra đầu vào, đọc/ghi DB, gửi job. Không bao giờ tự huấn luyện |
| 3 | Training Job Manager | `backend/app/services/launcher.py`, `workers/` | Hàng đợi, khởi chạy, giám sát tiến trình job, dừng / chạy tiếp |
| 4 | Training Engine | `training_engine/` | Vòng lặp huấn luyện, checkpoint, độ đo. Không phụ thuộc backend |
| 5 | Dataset Manager | `backend/app/services/datasets.py`, `dataset_scan.py` | Nhận dataset, nhận dạng định dạng, kiểm tra, thống kê, chia phiên bản, ảnh xem trước |
| 6 | Model Registry | `backend/app/api/models.py`, bảng `model_registry` | Mô hình đã huấn luyện theo tên + phiên bản + stage |
| 7 | Experiment Tracking | `training_engine/callbacks/tracking.py`, bảng `experiments`, `training_jobs` | Lịch sử từng epoch trong DB; MLflow; TensorBoard |
| 8 | Evaluation Engine | `training_engine/inference.py`, `metrics/` | Báo cáo trên một tập; suy luận một ảnh |
| 9 | Export Engine | `training_engine/exporters/` | `.pth`, TorchScript, ONNX + kiểm tra + metadata |
| 10 | Storage Layer | `storage/` + `core/config.py` | File lớn nằm trên đĩa; DB chỉ lưu đường dẫn |

## Giao diện giữa các module

**Backend → Job Manager**: `launcher.submit(kind, id)` với `kind ∈ {train, evaluate, export}`
và `id` là khóa của `TrainingJob` / `EvaluationResult` / `ModelArtifact`. Hai cách thực thi
thay thế được cho nhau, chọn bằng `JOB_LAUNCHER`:

- `celery` – gửi task `workers.run` vào Redis; Celery worker nhận.
- `local` – một luồng nền trong API server, mỗi lúc một job. Không cần Redis.

Cả hai đều gọi `workers.supervisor.run_supervised`, hàm này chạy job trong **tiến trình
con** rồi chờ. Lý do: lỗi hết bộ nhớ GPU hay segfault không kéo sập worker, VRAM luôn được
trả lại, và job chết mà không kịp báo vẫn được đánh dấu `failed`.

**Worker → Engine**: API Python

```python
from training_engine import TrainConfig, create_trainer
trainer = create_trainer(config, manifest_path, output_dir,
                         callbacks=[...], should_stop=callable, metadata={...})
trainer.resume_checkpoint(trainer.last_path)   # tùy chọn
summary = trainer.fit()
report = trainer.evaluate()
```

Engine nhận ba thứ: `TrainConfig` (Pydantic), **manifest** của một phiên bản dataset, và
thư mục đầu ra. Nó báo tiến độ qua `Callback` (`on_train_start`, `on_batch_end`,
`on_epoch_end`, `on_log`, `on_train_end`) và không biết ai đang nghe. Worker gắn các
callback: ghi `events.jsonl`, cập nhật DB, TensorBoard, MLflow.

Engine chạy độc lập bằng dòng lệnh:

```bash
python -m training_engine.cli train --config cfg.json --manifest v1.json --out runs/x
python -m training_engine.cli evaluate --checkpoint runs/x/best.pth --manifest v1.json
python -m training_engine.cli export --checkpoint runs/x/best.pth --out exports --format onnx
```

**Dataset Manager → Engine**: file manifest JSON

```json
{"root": "/đường/dẫn/dataset", "task": "classification", "format": "class_dirs",
 "classes": ["cat", "dog"],
 "splits": {"train": [["cat/001.jpg", 0], ...], "val": [...], "test": [...]},
 "meta": {"dataset_id": "...", "version": 1, "seed": 42, ...}}
```

**Worker → Frontend (thời gian thực)**: worker ghi nối vào
`storage/runs/<job>/events.jsonl`; endpoint WebSocket đọc tiếp file này và đẩy cho trình
duyệt. Mỗi lần kết nối, log được phát lại từ đầu nên tải lại trang không mất gì. Redis vì
thế chỉ làm broker cho Celery, không nằm trên đường truyền sự kiện.

**Dừng job**: API tạo file `STOP` trong thư mục job; trainer kiểm tra cờ này mỗi batch.

## Trainer

```python
class BaseTrainer:
    def setup(self, config): ...            # dataset, model, loss, optimizer, scheduler, AMP
    def train_epoch(self, epoch): ...
    def validate(self, epoch): ...
    def save_checkpoint(self, path): ...
    def resume_checkpoint(self, path): ...
    def evaluate(self, split=None): ...
    def fit(self): ...                      # vòng lặp epoch, chọn best, early stopping
```

`ClassificationTrainer` là trainer duy nhất hiện có. `DetectionTrainer` và
`SegmentationTrainer` chưa được viết; task chỉ xuất hiện trong `supported_tasks()` khi
trainer của nó tồn tại, nên API từ chối cấu hình detection / segmentation thay vì nhận rồi
không làm gì.

Checkpoint chứa: trọng số, optimizer, scheduler, GradScaler, epoch, lịch sử, giá trị tốt
nhất, cấu hình đầy đủ, metadata mô hình. Ghi qua file tạm rồi đổi tên nên không bao giờ có
checkpoint ghi dở.

## Thêm kiến trúc mới (plugin)

```python
# my_models/extra.py
from training_engine import ModelSpec, register_model

register_model(ModelSpec(
    name="my_net", task="classification", display_name="My Net", family="Custom",
    description="…", builder=lambda num_classes, pretrained: MyNet(num_classes),
    head_prefixes=("classifier",),          # phần vẫn huấn luyện khi freeze backbone
    default_image_size=128, min_image_size=32,
))
```

Đặt `CNN_PLATFORM_PLUGINS=my_models.extra` (module phải import được trên máy chủ và
worker). Kiến trúc xuất hiện trong Model Zoo sau khi khởi động lại; không phải sửa engine.
Chỉ người vận hành máy chủ cài được plugin; không có đường nào để tải mã Python lên qua web.

Bộ xuất cũng là registry (`register_exporter`); TensorRT về sau có thể đăng ký một bộ xuất
nhận file ONNX làm đầu vào.

## Cơ sở dữ liệu

Khóa chính đều là UUID. Bảng được tạo bằng `create_all` khi khởi động.

```
datasets ─1:n─ dataset_versions ─1:n─ experiments ─1:1─ training_jobs ─1:n─ evaluation_results
                                        │  │                    │
              model_architectures ─1:n──┘  └─n:1─ training_configurations
                                                                │
                                              model_registry ─n:1┘
                                                    └─1:n─ model_artifacts
```

| Bảng | Nội dung chính |
|---|---|
| `datasets` | tên, định dạng, task, đường dẫn gốc, trạng thái, thống kê, kết quả kiểm tra |
| `dataset_versions` | số phiên bản, cấu hình chia, số ảnh mỗi tập, đường dẫn manifest |
| `model_architectures` | bản sao của registry kiến trúc trong engine (đồng bộ khi khởi động) |
| `training_configurations` | toàn bộ `TrainConfig` dạng JSON |
| `experiments` | tên, kiến trúc, phiên bản dataset, cấu hình, MLflow run, môi trường, độ đo tốt nhất |
| `training_jobs` | trạng thái, epoch hiện tại, lịch sử từng epoch, lỗi, thư mục đầu ra, thời gian |
| `evaluation_results` | checkpoint, tập, trạng thái, báo cáo độ đo |
| `model_registry` | tên, phiên bản, stage, job nguồn, đường dẫn checkpoint, metadata |
| `model_artifacts` | định dạng, tùy chọn, đường dẫn, dung lượng, metadata, kết quả kiểm tra |

## Bố cục lưu trữ

```
storage/
├── platform.db, mlflow.db          chỉ khi chạy bằng SQLite
├── datasets/<dataset-id>/          raw/ (bản giải nén ZIP), index.json, versions/vN.json
├── imports/                        thư mục import mặc định
├── runs/<job-id>/                  config.json, last.pth, best.pth, events.jsonl, tensorboard/
├── registry/<model-id>/model.pth   bản sao checkpoint của mô hình đã đăng ký
├── artifacts/<model-id>/<artifact-id>/   file xuất + .metadata.json
├── logs/                           đầu ra của từng tiến trình job
└── cache/                          trọng số pretrained, dataset mẫu
```

## Bảo mật

- Đầu vào API được Pydantic kiểm tra (từ chối trường lạ).
- ZIP: chặn đường dẫn tuyệt đối, `..`, symlink; chỉ giải nén ảnh và file chú thích; giới
  hạn dung lượng tính trong lúc ghi, không tin kích thước khai báo.
- Import cục bộ chỉ trong `IMPORT_ROOTS`; ảnh xem trước và file tải về được kiểm tra nằm
  trong thư mục cho phép.
- Checkpoint được nạp với `weights_only=True`.
- **Không có đăng nhập / phân quyền.** Mặc định chỉ nghe trên `127.0.0.1`.

## Gán nhãn tự động và kiểm tra nhãn

### Provider (`ai_providers/`)

Mỗi họ model là một lớp con của `BaseDetectionProvider`:

```python
class BaseDetectionProvider:
    info: ProviderInfo                 # key, tên, giấy phép, nguồn trọng số, checkpoint, lớp, thư viện cần có
    def load_model(self, checkpoint, device="auto", weights_dir=None): ...
    def unload_model(self): ...
    def predict(self, images, conf=0.25, iou=0.5, prompts=None) -> list[list[Detection]]: ...
    def get_supported_classes(self) -> list[str]: ...     # rỗng với model từ vựng mở
    def get_model_info(self) -> dict: ...
    def get_runtime_info(self) -> dict: ...
```

`Detection(label, score, box)` với `box = (x1, y1, x2, y2)` chuẩn hoá 0–1. Phần còn lại của
hệ thống chỉ biết giao diện này; không có mã riêng cho từng model trong backend hay
worker. Provider thiếu thư viện tự báo `available = False` kèm lý do.

Thêm một họ model: viết lớp con, gọi `register_provider(Lớp)`, rồi đặt tên module vào biến
môi trường `CNN_PLATFORM_PROVIDER_PLUGINS` (cách nhau dấu phẩy). API và worker cùng nạp
module đó. `tests/fake_provider.py` là một ví dụ đầy đủ dài 50 dòng.

### Luồng xử lý

```
POST /api/labeling/projects/{id}/autolabel
   └─ tạo AutoLabelJob (queued) → launcher → tiến trình `python -m workers.run_job autolabel <id>`
        ├─ provider.load_model()
        ├─ từng batch: predict → apply_detections() → commit → ghi done.txt (để Resume)
        └─ refresh_project(): tính lại cờ và điểm ưu tiên
```

Suy luận không bao giờ chạy trong tiến trình API. Launcher `local` chạy một job mỗi lúc,
nên gán nhãn, huấn luyện và đánh giá không tranh VRAM.

### Quy tắc gộp (`services/labeling.py: apply_detections`)

- Khung mới trùng một khung còn hiệu lực cùng lớp (IoU ≥ `merge_iou`, mặc định 0.6): ghi
  tên model vào `agreed_by` của khung cũ, không thêm khung.
- Khung mới trùng một khung `REJECTED` cùng lớp: bỏ qua.
- Còn lại: thêm với `source = model`, `status = AUTO_GENERATED`.

### Bảng dữ liệu

| Bảng | Nội dung |
|---|---|
| `label_projects` | Dataset nguồn, danh sách lớp (chỉ thêm), ngưỡng |
| `label_images` | Ảnh của dự án: trạng thái, cờ, điểm ưu tiên, các model đã chạy |
| `annotations` | Khung chuẩn hoá, lớp, nguồn (`imported` / `model` / `human`), model và phiên bản, điểm tin cậy, trạng thái, `agreed_by` |
| `annotation_audit` | Nhật ký chỉ thêm: hành động, trước, sau, người thực hiện, thời điểm |
| `autolabel_jobs` | Tham số, tiến độ, ảnh lỗi, tốc độ |
| `label_exports` | Mỗi lần xuất: số thứ tự, đường dẫn, tuỳ chọn, số lượng, dataset được đăng ký |
| `learning_progress` | Tiến độ Learning Lab theo bài |

Nhãn gốc của dataset không bị sửa: dự án giữ bản sao trong database và mỗi lần xuất ghi ra
một thư mục mới `storage/label_exports/<dự án>/vN`.

### Chống ghi đè

`GET /api/labeling/images/{id}` trả về `revision` (dấu vân tay của trạng thái nhãn).
Trình sửa gửi lại giá trị này khi lưu; nếu trạng thái đã đổi, API trả 409 và không lưu.

## Detection

`training_engine/trainers/detection.py` bọc Ultralytics sau cùng giao diện `BaseTrainer`
với phân loại: callback mỗi epoch, dừng qua `should_stop`, chạy tiếp từ `last.pt`.
Checkpoint là `best.pt` / `last.pt` của Ultralytics cộng một file `.pth` mô tả (lịch sử,
cấu hình, metadata) để phần còn lại của nền tảng đọc như với phân loại. Dataset được mô tả
cho Ultralytics bằng `data/{train,val,test}.txt` sinh từ manifest của phiên bản dataset,
nên việc chia tập do nền tảng quyết định. Trọng số tải về nằm ở `storage/weights/`.

## Model Debugger và Learning Lab

`training_engine/debugger.py` (không phụ thuộc backend): `layer_table`, `activations`,
`explain` (Grad-CAM, Grad-CAM++, saliency), `gradient_report`, `diagnose`. API
`/api/debug/*` nạp model trên CPU và giữ tối đa 3 model trong bộ nhớ đệm. `diagnose` là
tập quy tắc trên lịch sử huấn luyện; mỗi kết quả mang `evidence` (số liệu) và một câu
nhắc rằng đó không phải nguyên nhân đã xác lập.

Thí nghiệm của Learning Lab chạy trong trình duyệt (`frontend/src/components/lab.tsx`),
trừ Overfitting Playground gọi `POST /api/learn/overfit` để huấn luyện thật một CNN nhỏ
trên bộ chữ số 8×8 của scikit-learn (mỗi lúc một lượt).
