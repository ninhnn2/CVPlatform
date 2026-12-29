# Tài liệu API

Tài liệu tương tác (Swagger) do FastAPI sinh: `http://localhost:8000/docs`; lược đồ
OpenAPI: `/openapi.json`. Mọi ID là UUID. Lỗi trả về `{"detail": "..."}`; cấu hình huấn
luyện sai trả về 422 với `{"detail": {"message": "...", "errors": ["..."]}}`.

## Dataset

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| POST | `/api/datasets/upload` | multipart: `file` (ZIP), `name`, `description`. Trả về ngay, xử lý nền |
| POST | `/api/datasets/import` | `{name, path, description}` – thư mục trên máy chủ, trong `IMPORT_ROOTS` |
| GET | `/api/datasets/import-roots` | Các thư mục được phép import |
| GET | `/api/datasets` | Danh sách |
| GET | `/api/datasets/{dataset_id}` | Chi tiết: lớp, thống kê, kiểm tra, phiên bản |
| DELETE | `/api/datasets/{dataset_id}` | 409 nếu đang được thí nghiệm dùng |
| POST | `/api/datasets/{dataset_id}/versions` | `{train, val, test, seed, use_predefined, drop_duplicates, notes}` |
| GET | `/api/datasets/{dataset_id}/images` | Lọc `version_id`, `split`, `class_index`, `only=corrupt\|duplicate`; phân trang `offset`, `limit` |
| GET | `/api/datasets/{dataset_id}/image` | `path`, `size`, `boxes` → JPEG thu nhỏ |

## Mô hình

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/api/models` | Kiến trúc trong Model Zoo (`?task=`) và các task huấn luyện được |
| GET | `/api/models/{model_id}` | Một kiến trúc (theo UUID hoặc tên, ví dụ `resnet18`) |
| GET | `/api/models/{model_id}/stats` | `num_classes`, `image_size`, `freeze_backbone` → tham số, FLOPs, bảng lớp |
| POST | `/api/models/register` | `{job_id, name, description, checkpoint: best\|last}` → mô hình đã đăng ký |
| GET | `/api/registry` | Mô hình đã đăng ký + các định dạng xuất |
| GET | `/api/registry/{model_id}` | Chi tiết + artifact |
| PATCH | `/api/registry/{model_id}` | `{stage: none\|staging\|production\|archived}` |
| DELETE | `/api/registry/{model_id}` | Xóa mô hình và artifact |
| POST | `/api/models/{model_id}/export` | `{format, batch_size, image_size, image_height, dynamic_batch, opset, input_name, output_name, validate_output}`, với `format: "rknn"` thêm `{target_platform, quantize, calibration_images}` → 202, chạy nền |
| GET | `/api/models/{model_id}/artifacts` | Artifact của mô hình đã đăng ký |
| GET | `/api/artifacts/{artifact_id}` | Trạng thái, metadata, kết quả kiểm tra |
| GET | `/api/artifacts/{artifact_id}/download` | Tải file; `?metadata=true` tải file metadata |

## Huấn luyện

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| POST | `/api/training/validate` | Kiểm tra cấu hình, không tạo job → `{valid, errors}` |
| POST | `/api/training/start` | `{dataset_version_id, description, config}` → job `queued` |
| GET | `/api/training/jobs` | Danh sách (`?status=running,queued`) |
| GET | `/api/training/jobs/{job_id}` | Chi tiết: lịch sử, cấu hình, môi trường |
| GET | `/api/training/jobs/{job_id}/events` | Sự kiện từ `offset` byte (thay cho WebSocket) |
| POST | `/api/training/jobs/{job_id}/stop` | Dừng job đang chạy / hủy job đang chờ |
| POST | `/api/training/jobs/{job_id}/resume` | Chạy tiếp job `stopped` hoặc `failed` |
| DELETE | `/api/training/jobs/{job_id}` | Xóa thí nghiệm và file của nó |

`config` (giá trị mặc định trong ngoặc):

```json
{
  "experiment_name": "resnet18 baseline",
  "task": "classification",
  "model": {"architecture": "resnet18", "pretrained": false, "freeze_backbone": false},
  "data": {"image_size": 224, "normalize": true,
           "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
           "augment": {"horizontal_flip": true, "rotation_deg": 0, "random_crop": false, "color_jitter": 0}},
  "optimizer": {"name": "adamw", "lr": 0.001, "weight_decay": 0.0001, "momentum": 0.9},
  "scheduler": {"name": "cosine", "step_size": 10, "gamma": 0.1, "milestones": [], "patience": 3, "max_lr": null},
  "loss": {"name": "cross_entropy", "label_smoothing": 0, "focal_gamma": 2},
  "epochs": 10, "batch_size": 32, "num_workers": 4, "device": "auto", "seed": 42,
  "amp": "off", "grad_accum_steps": 1, "early_stopping_patience": 0,
  "checkpoint_every": 0, "monitor": "val_accuracy"
}
```

`optimizer.name`: `sgd | adam | adamw | rmsprop`. `scheduler.name`:
`none | step | multistep | cosine | plateau | onecycle`. `loss.name`:
`cross_entropy | bce_with_logits | focal`. `amp`: `off | fp16 | bf16`. `device`:
`auto | cpu | cuda`. `monitor`: `val_accuracy | val_f1 | val_loss`.

## Thí nghiệm

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/api/experiments` | Danh sách |
| GET | `/api/experiments/{experiment_id}` | Chi tiết |
| GET | `/api/experiments/compare?ids=a,b,…` | 2–8 thí nghiệm: lịch sử, cấu hình phẳng, các khóa khác nhau |

## Đánh giá

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| POST | `/api/evaluation/run` | `{job_id, split: train\|val\|test, checkpoint: best\|last}` → 202, chạy nền |
| GET | `/api/evaluation?job_id=` | Danh sách (tóm tắt) |
| GET | `/api/evaluation/{evaluation_id}` | Báo cáo đầy đủ: độ đo, từng lớp, ma trận nhầm lẫn, ROC, PR |
| POST | `/api/evaluation/predict` | multipart: `file` (ảnh), `job_id` hoặc `model_id`, `top_k` |

## Hệ thống

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/api/system/gpu` | GPU: tên, % tải, bộ nhớ, nhiệt độ |
| GET | `/api/system/resources` | CPU, RAM, ổ đĩa, GPU |
| GET | `/api/system/storage` | Dung lượng từng vùng lưu trữ |
| GET | `/api/system/health` | Database, Redis, worker, GPU, MLflow |
| GET | `/api/system/info` | Phiên bản, cấu hình, khả năng |
| GET | `/api/system/summary` | Số liệu cho Dashboard |

## WebSocket

`/ws/jobs/{job_id}` – gửi `{"events": [...]}`; phát lại từ đầu khi kết nối rồi theo dõi
tiếp. Loại sự kiện:

| `type` | Trường |
|---|---|
| `status` | `status`, `error` |
| `start` | `resumed`, `start_epoch`, `epochs`, `environment` |
| `log` | `level` (`info\|warning\|error`), `message` |
| `progress` | `epoch`, `epochs`, `step`, `steps`, `loss`, `lr` (tối đa 2 lần/giây) |
| `epoch` | `epoch`, `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`, `val_precision`, `val_recall`, `val_f1`, `lr`, `epoch_time_s`, `gpu_mem_mb`, `is_best` |
| `end` | `status`, `epochs_run`, `best_epoch`, `best_value`, `duration_s` |

`/ws/system` – mỗi 2 giây một bản như `/api/system/resources`.

## Ví dụ bằng curl

```bash
API=http://localhost:8000
curl -s -X POST $API/api/datasets/import -H 'content-type: application/json' \
  -d '{"name":"cifar10-mini","path":"/đường/dẫn/storage/imports/cifar10-mini"}'
VERSION=$(curl -s $API/api/datasets | jq -r '.[0].id' | xargs -I{} curl -s $API/api/datasets/{} | jq -r '.versions[-1].id')
JOB=$(curl -s -X POST $API/api/training/start -H 'content-type: application/json' -d "{
  \"dataset_version_id\": \"$VERSION\",
  \"config\": {\"experiment_name\": \"api run\", \"model\": {\"architecture\": \"resnet18\", \"pretrained\": true},
              \"data\": {\"image_size\": 96}, \"epochs\": 5, \"batch_size\": 64, \"amp\": \"fp16\"}}" | jq -r .id)
curl -s $API/api/training/jobs/$JOB | jq '{status, current_epoch, best_metrics}'
```

`scripts/demo_run.py` làm trọn quy trình này bằng Python thuần.

## Gán nhãn (`/api/labeling`)

| Phương thức và đường dẫn | Việc |
|---|---|
| `GET /providers` | Các họ model, checkpoint, lớp, giấy phép, có dùng được không |
| `GET /projects` · `POST /projects` | Danh sách · tạo `{name, dataset_id, classes[], import_existing}` |
| `GET /projects/{id}` · `PATCH` · `DELETE` | Chi tiết kèm thống kê, cờ, model · thêm lớp, đổi ngưỡng · xoá |
| `GET /projects/{id}/images` | Hàng đợi; lọc `status`, `flag`, `class_index`, `model`, `has_boxes`; `sort`, `limit`, `offset` |
| `GET /images/{id}` | Khung, cờ, lịch sử, `revision` |
| `GET /images/{id}/file` · `/thumb` | Ảnh gốc · ảnh thu nhỏ có vẽ khung |
| `PUT /images/{id}/annotations` | Lưu trạng thái của trình sửa `{annotations[], image_status?, revision?}`; 409 nếu `revision` cũ |
| `POST /projects/{id}/review` | Duyệt / loại / đặt lại nhiều ảnh `{image_ids[], action}` |
| `POST /projects/{id}/annotations/bulk` | Duyệt / loại khung model theo bộ lọc `{action, model?, class_index?, min_confidence?, max_confidence?}` |
| `GET /projects/{id}/audit` | Nhật ký thay đổi |
| `POST /projects/{id}/autolabel` | Xếp hàng một lượt chạy model (202) |
| `GET /projects/{id}/jobs` · `GET /jobs/{id}` | Tiến độ |
| `POST /jobs/{id}/stop` · `/resume` | Dừng · chạy tiếp |
| `GET /projects/{id}/compare` | So sánh các model đã chạy |
| `POST /projects/{id}/export` | Xuất YOLO `{train, val, test, seed, include_unreviewed, name?}` |
| `GET /projects/{id}/exports` · `GET /exports/{id}/download` | Các lần xuất · tải ZIP |

Thân của `POST /autolabel`:

```json
{"provider": "yolo26", "checkpoint": "yolo26n.pt",
 "classes": [{"source": "person", "target": "person"}, {"source": "truck", "target": "vehicle"}],
 "conf": 0.25, "iou": 0.5, "batch_size": 8, "device": "auto", "scope": "unreviewed", "limit": null}
```

Với model từ vựng mở, `source` là câu mô tả. Với provider `trained`, `checkpoint` là id
của job huấn luyện.

## Detection trong cấu hình huấn luyện

`task: "detection"` cần `monitor` là `val_map50_95` hoặc `val_map50`, `data.image_size` là
bội số của 32, kiến trúc thuộc `yolo26n|s|m`, `yolo11n|s|m`, `yolov8n|s|m`, `rtdetr_l`, và dataset định
dạng YOLO. Lịch sử mỗi epoch có `train_loss` và `val_loss` (tổng), các thành phần
`train_box_loss`, `train_cls_loss`, …, `val_box_loss`, … (tên theo Ultralytics, khác nhau
giữa các họ model), `val_map50`, `val_map50_95`, `val_precision`, `val_recall`, `val_f1`. `POST /api/evaluation/predict` nhận thêm
trường `conf` và trả về danh sách khung.

## Debugger (`/api/debug`)

`source` là `job:<id>` (job phân loại có checkpoint) hoặc `zoo:<kiến trúc>` (ImageNet).

| Phương thức và đường dẫn | Việc |
|---|---|
| `GET /sources` | Các model mở được |
| `GET /layers?source=` | Bảng lớp, tổng tham số, MACs, bộ nhớ |
| `GET /samples?source=&split=&limit=&class_index=` | Ảnh từ dataset của job |
| `POST /activations` (form: `source`, `layer`, `file` hoặc `dataset_path`, `max_channels`, `order`) | Feature map và thống kê |
| `POST /explain` (form: `source`, `method` = `gradcam` / `gradcam++` / `saliency`, `layer?`, `target?`, ảnh) | Bản đồ nhiệt và dự đoán |
| `POST /gradients` `{source, split, batch_size, seed}` | Gradient từng lớp trên một batch thật |
| `GET /diagnostics/{job_id}` | Chẩn đoán đường cong huấn luyện |

## Learning Lab (`/api/learn`)

| Phương thức và đường dẫn | Việc |
|---|---|
| `POST /overfit` `{train_size, width, depth, epochs, lr, weight_decay, dropout, label_noise, seed}` | Huấn luyện thật, trả đường train / val |
| `GET /progress` · `PUT /progress/{topic}` · `DELETE /progress` | Tiến độ học |
