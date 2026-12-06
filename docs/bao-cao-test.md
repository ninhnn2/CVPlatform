# Báo cáo kiểm thử

Ngày chạy: 2026-12-05. Máy: Ubuntu (kernel 6.8), 32 luồng CPU, 31 GB RAM, NVIDIA GeForce
RTX 2060 6 GB (driver 595), Python 3.12.16, PyTorch 2.14.1+cu130, torchvision 0.29.1,
ONNX Runtime 1.32.0, MLflow 3.18.0.

## Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Test tự động (`make test`) | **107 / 107 đạt**, 192 giây (đợt hai, 2026-12-06; 80 test của đợt đầu vẫn đạt) |
| Gán nhãn tự động → duyệt → xuất → huấn luyện detection, trên giao diện | Đạt (mục 7) |
| Huấn luyện thật trên GPU qua API (chạy trực tiếp) | Đạt |
| Kiểm thử giao diện bằng trình duyệt (Chromium headless) | Đạt, không lỗi console |
| Docker Compose (PostgreSQL + Redis + Celery + MLflow + GPU) | Đạt |

## 1. Test tự động

```bash
make test        # 107 passed in 192.34s
```

Test dùng thư mục lưu trữ tạm, SQLite và launcher `local` – cùng đường mã với bản triển
khai, chỉ thay PostgreSQL / Redis / Celery. Dữ liệu là ảnh tổng hợp 3 lớp (hình tròn, hình
vuông, sọc) sinh trong `tests/synth.py`. Job huấn luyện trong test là job thật chạy nền.

### Unit – `tests/test_engine.py` (53 test)

| Nội dung | Kiểm tra gì |
|---|---|
| Nạp dataset | Manifest, số mẫu mỗi tập, kích thước và kiểu tensor |
| Tiền xử lý | Resize; chuẩn hóa cho đúng giá trị tính tay |
| Augmentation | Tập train thay đổi ngẫu nhiên, tập đánh giá xác định |
| Khởi tạo mô hình (11 kiến trúc) | Forward ra đúng số lớp; freeze chỉ để lại phần đầu |
| Thống kê mô hình | ResNet18 = 11 181 642 tham số; FLOPs > 0; số tham số khi freeze |
| Loss | CrossEntropy khớp PyTorch; Focal với gamma 0 bằng CE; BCE khớp one-hot |
| Optimizer × scheduler (24 tổ hợp) | Trọng số giảm; learning rate thay đổi đúng hướng |
| Độ đo | Ma trận nhầm lẫn, accuracy, precision, recall, F1 khớp giá trị tính tay |
| Kiểm tra cấu hình | Từ chối milestone sai, lr âm, trường lạ, task chưa hỗ trợ |
| Huấn luyện | Loss giảm, vượt xa mức ngẫu nhiên; dataset gốc không đổi một byte |
| Checkpoint | Dừng → nạp lại: trọng số và lịch sử y hệt; chạy tiếp ra đủ epoch |
| Early stopping | Dừng trước số epoch tối đa khi không cải thiện |
| Best checkpoint | Đúng epoch có val accuracy cao nhất; có metadata |
| Đánh giá | Ma trận nhầm lẫn cộng đúng số mẫu; có đường PR |
| Xuất `.pth`, TorchScript, ONNX | Kiểm tra đạt; file metadata đủ trường |
| ONNX Runtime | Tên đầu vào, batch động, metadata nhúng; dự đoán trùng PyTorch |
| GPU | Huấn luyện CUDA + FP16 với GradScaler |
| Plugin | Module trong `CNN_PLATFORM_PLUGINS` thêm kiến trúc huấn luyện được |

### Dataset – `tests/test_datasets.py` (10 test)

| Nội dung | Kiểm tra gì |
|---|---|
| Thư mục theo lớp | Phát hiện đúng ảnh hỏng và ảnh trùng |
| Chia tập | Phân tầng, không giao nhau, tái lập theo seed, từ chối tỉ lệ sai |
| ImageFolder | Nhận và dùng cách chia sẵn |
| COCO, YOLO | Lớp, số khung, ảnh không có khung, tập suy ra từ tên |
| Cấu trúc lạ | Bị từ chối với thông báo rõ |
| Upload ZIP qua API | Xử lý nền, thống kê, loại ảnh hỏng, bỏ file `.py`, tạo phiên bản, lọc ảnh, ảnh thu nhỏ, chặn `../`, xóa |
| ZIP không an toàn | Zip-slip và file không phải ZIP bị từ chối |
| Import cục bộ | Ngoài `IMPORT_ROOTS` bị từ chối; xóa bản ghi không đụng thư mục gốc |
| Dataset không hợp lệ | Trạng thái `invalid` kèm lý do |

### Integration và end-to-end – `tests/test_workflow.py` (17 test)

| Nội dung | Kiểm tra gì |
|---|---|
| Hệ thống | Health, tài nguyên, GPU, thông tin |
| Model Zoo | Đủ kiến trúc; thống kê; lỗi 422 / 404 |
| Kiểm tra cấu hình trước khi chạy | 7 loại cấu hình sai bị từ chối, không tạo job |
| Job chạy nền | Trả về `queued` ngay; lịch sử, độ đo, checkpoint, TensorBoard |
| WebSocket | Sự kiện epoch / progress / log / status; khớp API polling |
| MLflow | Tham số, tag, độ đo từng epoch đúng với lịch sử trong DB |
| Đánh giá | Tự đánh giá tập test khi xong; best checkpoint tái tạo đúng val accuracy |
| Suy luận ảnh tải lên | Top-k, tổng xác suất bằng 1; ảnh hỏng → 422 |
| **End-to-end** | Upload → cấu hình → huấn luyện → theo dõi → đánh giá → đăng ký → xuất ONNX → suy luận ONNX Runtime chỉ từ metadata, trùng kết quả API |
| Dừng và chạy tiếp | Dừng giữa chừng, Resume nối tiếp đúng lịch sử, xóa |
| Hàng đợi | Job thứ hai chờ; hủy được khi đang chờ |
| Job lỗi | Dữ liệu biến mất → `failed` kèm thông báo, có trong log và Dashboard |
| Worker chết | Kill tiến trình → job thành `failed`, không kẹt ở `running` |
| So sánh thí nghiệm | Khóa cấu hình khác nhau, lịch sử |
| Dashboard | Số liệu tổng hợp |
| Ràng buộc xóa | Dataset đang dùng không xóa được |
| GPU qua nền tảng | ResNet18, CUDA + FP16, có số liệu bộ nhớ GPU |

## 2. Huấn luyện thật trên GPU

Dataset: CIFAR-10 rút gọn, 600 ảnh mỗi lớp (4200 train / 1200 val / 600 test), tạo bằng
`make demo-data`. Chạy bằng `scripts/demo_run.py` qua API.

| Thí nghiệm | Cấu hình | Val accuracy tốt nhất | Thời gian |
|---|---|---|---|
| ResNet18 pretrained | 96 px, 8 epoch, AdamW, OneCycle, FP16, batch 64 | 86.6% | 32 s |
| Custom CNN từ đầu | 32 px, 12 epoch, SGD, Cosine, FP16, batch 64 | 67.7% | 17 s |

ResNet18 trên tập test (600 ảnh, chưa dùng khi huấn luyện): accuracy 85.5%, F1 85.4%,
ROC AUC 0.988. Xuất ONNX 44.7 MB; ONNX Runtime so với PyTorch lệch tối đa 1.1e-6, top-1
trùng, với batch 1 và 3.

Các con số này chỉ cho thấy đường ống chạy đúng trên một dataset nhỏ; chúng không phải
benchmark.

## 3. Giao diện

`scripts/screenshots.py` mở 13 trang bằng Chromium headless: không có lỗi console hay
request thất bại. `scripts/ui_flow.py` thao tác như người dùng: gửi form trống (báo lỗi) →
nhập cấu hình sai (báo lỗi của máy chủ) → Validate hợp lệ → Start training → thấy dòng log
epoch xuất hiện trực tiếp → hoàn thành → Register model → Export ONNX → thấy kết quả kiểm
tra "passed". Đạt trên cả bản chạy trực tiếp và bản Docker.

Chưa kiểm thử: bố cục trên màn hình hẹp (điện thoại), trình duyệt khác Chromium, giao
diện sáng.

## 4. Docker Compose

`docker compose up -d --build`: image 10.7 GB; 5 dịch vụ khởi động; `/api/system/health`
báo database `postgresql+psycopg`, Redis, 1 Celery worker, GPU RTX 2060, MLflow đều ổn.
Chạy lại quy trình ở mục 2 qua cổng 8080: hai job hoàn thành trên `cuda` trong container
(ResNet18 85.3% val, 86.2% test), ONNX kiểm tra đạt, MLflow server ghi nhận cả hai run với
trạng thái FINISHED.

## 5. Lỗi tìm thấy khi chạy thử và đã sửa

- Các handler ghi dữ liệu trả lời trước khi commit; một request tiếp theo đến ngay (đăng
  ký mô hình rồi xuất liền) nhận 404. Đã sửa: commit trước khi trả lời.
- Nhãn trục x đè lên chú giải đồ thị; bảng artifact tràn khung. Đã sửa.

## 6. Chưa được kiểm thử

- Segmentation, TensorRT: chưa có mã nên không có gì để kiểm thử.
- `scripts/fetch_roboflow.py`: chỉ kiểm tra được đến bước xác thực (API trả 401 với khoá
  được cung cấp); bước tải và giải nén chưa chạy với máy chủ thật.
- Docker image sau khi thêm `ai_providers` và Ultralytics: chưa build lại.
- Gán nhãn trên bộ ảnh lớn (hàng chục nghìn ảnh); RT-DETR-X, YOLO bản `l` / `x`,
  Grounding DINO Base (chỉ chạy bản nhỏ nhất của mỗi họ).
- Huấn luyện detection dài (chỉ chạy 3–4 epoch để kiểm tra đường ống, không để đạt độ
  chính xác).
- Dataset lớn (trăm nghìn ảnh), nhiều người dùng cùng lúc, huấn luyện kéo dài nhiều giờ.
- Huấn luyện bằng trọng số pretrained của từng kiến trúc ngoài ResNet18 (các kiến trúc
  khác chỉ được kiểm tra khởi tạo, forward và freeze, không tải trọng số).
- Chạy tiếp sau khi máy chủ khởi động lại với Celery; khôi phục khi PostgreSQL hoặc Redis
  ngắt giữa chừng.
- Máy chỉ có CPU chạy Docker; phiên bản CUDA khác 13.0.

## 7. Đợt hai: gán nhãn, detection, Debugger, Learning Lab (2026-12-06)

### Test tự động thêm

`tests/test_labeling.py` (14 test). Model là `tests/fake_provider.py`, nạp qua đúng cơ chế
plugin và chạy trong đúng tiến trình worker như model thật, nên kết quả là xác định:

- Thư mục chỉ có ảnh được nhận là `images` / `unlabeled`, và không huấn luyện được.
- Job gán nhãn trả lời ngay ở trạng thái `queued`; 12 ảnh → 12 khung `AUTO_GENERATED`
  đúng toạ độ đến 1e-6, đúng model và điểm tin cậy.
- Model thứ hai (khung lệch 2%) không tạo khung trùng mà ghi vào `agreed_by`.
- Khung điểm thấp bị gắn cờ và đứng đầu hàng đợi; lớp mới được thêm vào cuối.
- Lớp không có trong model: job `failed` kèm tên lớp.
- Loại hàng loạt theo điểm tin cậy; khung đã bị người loại không được đề xuất lại.
- Sửa, vẽ, xoá, duyệt: trạng thái, nguồn gốc khung và nhật ký đúng; lưu không thay đổi thì
  không ghi nhật ký; khung sai bị từ chối và không đổi gì.
- Lưu với `revision` cũ nhận 409 và không ghi đè.
- Ảnh đã duyệt không bị chạy lại ở chế độ mặc định.
- Xuất: chỉ ảnh đã duyệt, nhãn YOLO hợp lệ, `data.yaml`, dataset mới ở trạng thái
  `ready`; lần xuất thứ hai là `v2` và `v1` không đổi một byte thời gian sửa; ZIP đủ file.
- Dataset đang được dự án dùng không xoá được.
- **Huấn luyện YOLO26n thật 3 epoch** trên dataset vừa xuất: hoàn thành, đúng 3 bản ghi
  epoch, và model xuất hiện làm provider `trained`. (Bỏ qua nếu chưa có `yolo26n.pt`.)

`tests/test_debugger.py` (13 test): từng quy tắc chẩn đoán với lịch sử tổng hợp (và không
báo động với lịch sử lành mạnh); bảng lớp đếm đúng tham số và MACs của một conv 3×3;
Grad-CAM / Grad-CAM++ / saliency trả ảnh đúng kích thước; `gradient_report` khớp autograd
đến 1e-3 và báo khi phần đầu mạng không nhận gradient; các endpoint trên một job thật (kể
cả chặn đường dẫn `../`); mạng pretrained giữ nguyên đầu ra ImageNet; Overfitting
Playground: 30 ảnh thuộc lòng (>95% train) và tổng quát hoá kém hơn 800 ảnh; tiến độ học.

### Model thật trên ảnh thật

Sáu họ model đã chạy trên 24 ảnh công trường (`storage/imports/site-images`): YOLO11n,
YOLO26n, RT-DETR-L, Faster R-CNN, Grounding DINO Tiny, OWLv2 / OWL-ViT; khung được kiểm
tra bằng mắt trên ảnh vẽ chồng. Qua API: YOLO11n sinh 90 khung, YOLO26n thêm 16 khung mới
và xác nhận 75 khung cũ.

Huấn luyện detection: YOLO26n trên Construction-PPE (1 000 ảnh, 12 lớp), 4 epoch ở 640 px
trên RTX 2060: mAP50 0.617, mAP50-95 0.413; dừng giữa chừng rồi chạy tiếp; đánh giá tự
động; đăng ký; xuất ONNX (kiểm tra ONNX Runtime đạt) và `.pt`; suy luận trên ảnh tải lên.
Con số này chỉ để xác nhận đường ống, không phải kết quả huấn luyện đầy đủ.

### Giao diện (Chromium headless, Playwright)

Chạy trên server thật ở `127.0.0.1:8000`, theo đúng tiêu chí nghiệm thu đầu tiên:

1. Datasets → Import local directory: 24 ảnh.
2. Auto Labeling → New label project (`person, car`) → YOLO26n → Start auto-labeling:
   82 khung.
3. Annotation QA: vẽ khung bằng chuột, đổi lớp bằng phím số, dời khung, kéo ô đổi cỡ,
   phóng to, hoàn tác, lưu, duyệt bằng `Enter`, loại bằng `X`. Mỗi thao tác được đối chiếu
   với dữ liệu đọc lại từ API.
4. Export: 9 ảnh, 37 khung (7 train / 2 val), dataset mới hiện ở trang Datasets.
5. Mọi trang trong thanh bên, 20 bài Learning Lab, 5 tab của Model Debugger (kể cả
   Grad-CAM trên ảnh của dataset, gradient trên batch thật, đổi sang ResNet18 ImageNet):
   **không có lỗi console và không có phản hồi HTTP ≥ 400**.
6. Lưu trên dữ liệu cũ: hiện thông báo và nút Reload image, không ghi đè.

Ảnh chụp màn hình trong `storage/screens/`.

### Lỗi tìm thấy trong đợt này và đã sửa

- **Trang dự án gán nhãn trắng trang**: thứ tự trường của `ProviderInfo` lệch nên danh
  sách lớp của model được gửi đi dưới dạng chuỗi. Chỉ lộ ra khi chạy giao diện thật.
- **Job GPU FP16 làm hỏng JSON**: chuẩn gradient là `inf` ở những bước GradScaler bỏ qua.
  Nay các bước đó được đếm riêng.
- **Debugger với mạng pretrained dự đoán vô nghĩa**: hàm dựng model thay đầu ra bằng lớp
  mới ngay cả khi cần đủ 1000 lớp ImageNet.
- **Chẩn đoán huấn luyện lỗi 500** với job chỉ có 2 epoch; **Grad-CAM lỗi 500** khi chỉ số
  lớp ngoài phạm vi (nay trả 422).
- **Lưu nhãn ghi đè âm thầm** khi hai trình duyệt cùng sửa một ảnh (phát hiện khi script
  kiểm thử và một người dùng thao tác cùng lúc): thêm `revision` và mã 409.
- **Xoá khung của model rồi chạy lại model thì khung quay lại**: nay khung bị xoá được giữ
  ở trạng thái `REJECTED`.
- Detection ghi thừa một bản ghi epoch sau lượt đánh giá cuối của Ultralytics; YOLO26 trả
  loss dạng từ điển làm job lỗi; khung OWL-ViT lệch do kích thước ảnh không vuông.
- Debugger gửi ảnh của model cũ cho model mới ngay sau khi đổi model (một phản hồi 422).
