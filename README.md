# CNN Training Platform

Nền tảng thị giác máy tính qua giao diện web: quản lý dataset, **gán nhãn tự động bằng
model detection và duyệt lại nhãn**, cấu hình và chạy huấn luyện trên GPU, theo dõi trực
tiếp, so sánh thí nghiệm, đánh giá, xuất mô hình (`.pth`, TorchScript, ONNX, RKNN cho NPU Rockchip), cùng **công
cụ debug mô hình** và **phòng học CNN** cho kỹ sư.

Bản hiện tại huấn luyện **phân loại ảnh** (11 kiến trúc: LeNet, Custom CNN, AlexNet, VGG16,
ResNet18/34/50, MobileNetV2, MobileNetV3-Small/Large, EfficientNet-B0) và **object
detection** (YOLO26, YOLO11, YOLOv8 n/s/m, RT-DETR-L qua Ultralytics). Segmentation, TensorRT
và một số phần khác chưa có — xem [giới hạn và lộ trình](docs/gioi-han-va-lo-trinh.md).

## Chạy nhanh

```bash
make install      # môi trường Python 3.12 + Node 22 trong ./.venv, build giao diện
make run          # http://localhost:8000   (hoặc `make start` / `make stop` để chạy nền)
```

hoặc cả stack PostgreSQL + Redis + Celery + MLflow:

```bash
docker compose up -d --build     # http://localhost:8080, MLflow: http://localhost:5000
```

Thử ngay với dữ liệu mẫu:

```bash
make demo-data    # CIFAR-10 rút gọn → storage/imports/cifar10-mini
```

rồi trong giao diện: **Datasets → Import local directory**, **New Experiment → Start training**.

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Hướng dẫn sử dụng](docs/huong-dan-su-dung.md) | Từng trang giao diện, quy trình huấn luyện, dùng mô hình đã xuất, xử lý sự cố |
| [Gán nhãn, detection, Debugger, Learning Lab](docs/gan-nhan-va-debug.md) | Gán nhãn tự động, duyệt nhãn, xuất YOLO, huấn luyện detection, debug mô hình, học CNN, tải dataset Roboflow, giấy phép model |
| [Cài đặt và triển khai](docs/cai-dat.md) | Chạy trực tiếp, Docker Compose, biến cấu hình, sao lưu |
| [Kiến trúc](docs/kien-truc.md) | Thành phần, giao diện giữa các module, cơ sở dữ liệu, plugin |
| [API](docs/api.md) | REST, WebSocket, lược đồ cấu hình huấn luyện |
| [Báo cáo kiểm thử](docs/bao-cao-test.md) | Những gì đã được chạy thử và kết quả |
| [Giới hạn và lộ trình](docs/gioi-han-va-lo-trinh.md) | Phần chưa làm, giới hạn đã biết, bước tiếp theo |
| [Giải pháp detection](docs/giai-phap-detection.md) | Lỗi in bao bì, nón bảo hộ, lửa khói, dùng điện thoại: cách làm và dataset đã tải |
| [Mô hình an toàn công trường](docs/mo-hinh-an-toan-cong-truong.md) | Một detector 6 lớp (người, lửa, khói, điện thoại, có / không nón): gán nhãn chéo, kết quả, cách dùng |
| [Chuẩn dataset detection](docs/chuan-dataset-detection.md) | Cấu trúc thư mục và quy định nhãn để import rồi huấn luyện; script kiểm tra và tự sửa |
| [Phân tích để chạy thật](docs/phan-tich-production-an-toan.md) | Lỗi của mô hình an toàn công trường theo ngưỡng, kích thước vật, loại lỗi; danh sách việc còn thiếu |
| [Nghiên cứu calib camera và khoảng cách](docs/nghien-cuu-calib-khoang-cach.md) | Cách tính khoảng cách tới người và vật từ một camera cố định, sai số dự kiến, đề xuất cho nền tảng |
| [Chạy trên Rockchip](docs/trien-khai-rockchip.md) | Huấn luyện YOLOv8n và xuất `.rknn` cho RV1106/RK35xx: chuẩn bị, tham số, giải mã, giới hạn của trình mô phỏng |
| [Chạy trên Jetson](docs/trien-khai-jetson.md) | Mô hình an toàn công trường bằng TensorRT trên Jetson Orin Nano: cách chạy, đối chiếu kết quả, tốc độ |

## Tính năng

- **Dataset**: tải ZIP hoặc import thư mục; nhận dạng thư mục theo lớp, ImageFolder, COCO
  JSON, YOLO; phát hiện ảnh hỏng và ảnh trùng; thống kê; phiên bản với chia
  train/val/test phân tầng theo seed; trình duyệt ảnh. Dữ liệu gốc không bao giờ bị sửa.
- **Auto Labeling**: sinh khung bằng YOLO26, YOLO11, YOLOv8, RT-DETR, Faster R-CNN, Grounding DINO,
  OWL-ViT / OWLv2 (mô tả bằng chữ) hoặc model tự huấn luyện; provider dạng plugin; chạy
  nền, dừng và chạy tiếp; nhiều model trên một dự án với ghi nhận đồng thuận; khung người
  đã xem không bao giờ bị model ghi đè.
- **Annotation QA**: trình sửa khung (vẽ, dời, đổi cỡ, đổi lớp, phóng to, hoàn tác, phím
  tắt); trạng thái `AUTO_GENERATED` / `HUMAN_REVIEWED` / `APPROVED` / `REJECTED`; gợi ý ảnh
  nên xem trước; duyệt hàng loạt theo điểm tin cậy; nhật ký thay đổi; chống ghi đè khi hai
  nơi cùng sửa; xuất YOLO theo phiên bản.
- **Model Zoo**: kiến trúc đăng ký dạng plugin; trọng số pretrained; đóng băng backbone;
  số tham số, FLOPs, bảng lớp.
- **Huấn luyện**: SGD / Adam / AdamW / RMSprop; StepLR / MultiStepLR / Cosine /
  ReduceLROnPlateau / OneCycle; CrossEntropy / BCEWithLogits / Focal; mixed precision
  FP16 / BF16; cộng dồn gradient; early stopping; checkpoint, chọn mô hình tốt nhất;
  dừng và chạy tiếp; cấu hình được kiểm tra trước khi chạy.
- **Theo dõi**: job chạy nền trong tiến trình riêng; đồ thị loss / accuracy / LR /
  precision-recall và log trực tiếp qua WebSocket; GPU, CPU, RAM; MLflow và TensorBoard.
- **Thí nghiệm**: lịch sử, so sánh đồ thị và khác biệt cấu hình; lưu đầy đủ cấu hình,
  seed, phiên bản dataset, môi trường.
- **Đánh giá**: accuracy, precision, recall, F1, ma trận nhầm lẫn, ROC, PR; với detection:
  mAP50, mAP50-95, AP từng lớp, đường PR; suy luận thử trên ảnh tải lên.
- **Model Debugger** (phân loại): bảng lớp với tham số / MACs / bộ nhớ, feature map,
  Grad-CAM / Grad-CAM++ / saliency, gradient từng lớp trên batch thật, chẩn đoán đường
  cong huấn luyện (quy tắc kinh nghiệm, có nêu số liệu).
- **CNN Learning Lab**: 20 bài tiếng Việt, 14 thí nghiệm tương tác (tích chập, pooling,
  backprop, optimizer, overfitting huấn luyện thật, IoU, lượng tử hoá…), câu hỏi, tiến độ.
- **Registry và xuất**: mô hình theo phiên bản và stage; xuất `.pth`, TorchScript, ONNX, RKNN
  (opset, batch động, tên đầu vào/ra) kèm metadata; kiểm tra bằng ONNX Runtime.

## Cấu trúc

```
CVPlatform/
├── training_engine/     Engine PyTorch dùng lại được (không phụ thuộc backend)
│   ├── trainers/  models/  datasets/  losses/  optimizers/  metrics/
│   ├── callbacks/  exporters/  rockchip/  inference.py  stats.py  registry.py  config.py  cli.py
├── ai_providers/        Provider model gán nhãn (YOLO, RT-DETR, Faster R-CNN, Grounding DINO, OWL)
├── backend/app/         FastAPI: api/  services/  models/  schemas/  database/  core/
├── workers/             Tiến trình job, giám sát, Celery
├── frontend/            React + TypeScript + Vite + MUI + Recharts
├── tests/               Unit, integration, end-to-end (pytest)
├── scripts/             Dữ liệu mẫu, tải dataset (Roboflow, detection), bật/tắt server, kiểm thử giao diện
├── docker/Dockerfile    docker-compose.yml
├── docs/
└── storage/             Dataset, checkpoint, artifact, log (không đưa vào git)
```

## Kiểm thử

```bash
make test                                              # 107 test
.venv/bin/python scripts/ui_flow.py --dataset cifar10-mini   # kiểm thử giao diện (cần Playwright)
```

Chi tiết trong [báo cáo kiểm thử](docs/bao-cao-test.md).
