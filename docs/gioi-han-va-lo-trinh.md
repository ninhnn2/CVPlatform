# Giới hạn hiện tại và lộ trình

## Đã làm so với đề xuất

| Giai đoạn trong đề xuất | Trạng thái |
|---|---|
| 1. Nền móng (cấu trúc, Docker Compose, FastAPI, React, PostgreSQL, Redis, MLflow, giám sát, GPU) | Xong |
| 2. Quản lý dataset | Xong (4 định dạng; xem giới hạn về Mosaic bên dưới) |
| 3. Training engine – phân loại | Xong, 11 kiến trúc |
| 4. Bảng theo dõi huấn luyện | Xong |
| 5. Đánh giá và xuất | Xong (`.pth`, TorchScript, ONNX + kiểm tra ONNX Runtime, RKNN) |
| 6. Nâng cao | Một phần: so sánh thí nghiệm, model registry, **detection (YOLO, RT-DETR)** xong; segmentation, TensorRT **chưa làm** |

Đợt hai, theo bản mô tả "AI Computer Vision Training & Engineering Platform":

| Module | Trạng thái |
|---|---|
| Dataset Studio | Có từ trước; thêm định dạng "thư mục ảnh chưa có nhãn" |
| AI Auto Labeling Studio | Xong cho **detection**: 6 họ model + model tự huấn luyện, provider dạng plugin. Segmentation (SAM 2, MobileSAM, Mask R-CNN) **chưa làm** |
| Label QA / Annotation Studio | Xong cho **khung chữ nhật**: trình sửa, trạng thái, nhật ký, gợi ý, active learning mức đơn giản, xuất YOLO. Polygon / mask **chưa làm** |
| Training Studio | Phân loại + detection. Segmentation **chưa làm** |
| Evaluation | Phân loại + detection (mAP, PR, ma trận nhầm lẫn). Trình duyệt ví dụ FP / FN của detection **chưa làm** |
| Model Debugger | Xong cho **phân loại**. Detection **chưa làm** |
| CNN Learning Lab | 20 bài, 14 thí nghiệm, câu hỏi, tiến độ |
| Embedded AI (TensorRT, INT8, benchmark trên Jetson) | **Chưa làm**; có bài lý thuyết và xuất ONNX |

## Chưa làm

- **Segmentation trong gán nhãn**: không có SAM 2, MobileSAM, Mask R-CNN; trình sửa chỉ có
  khung chữ nhật, không có polygon, mask, keypoint.
- **Xuất nhãn COCO JSON và Pascal VOC**: chỉ xuất YOLO.
- **Huấn luyện detection từ dataset COCO trực tiếp**: phải đi qua dự án gán nhãn rồi xuất
  YOLO.
- **Debugger cho detection**; **trình duyệt ví dụ FP / FN** của detection.
- **Tạm dừng (pause)** job: chỉ có dừng và chạy tiếp từ checkpoint / từ ảnh chưa xử lý.
- **Giao diện Tailwind / shadcn / Plotly / D3** như bản mô tả gợi ý: giữ MUI + Recharts
  của bản đầu để không viết lại giao diện đã chạy; đồ thị và trình sửa khung viết bằng
  Recharts và SVG.
- **Semantic segmentation (FCN, U-Net, DeepLabV3)**: chưa có trainer, mô hình, Dice loss,
  IoU / Dice; chưa có định dạng dataset có mask.
- **RKNN (Rockchip)**: có cho YOLOv8/YOLO11; phép kiểm tra chạy trên trình mô phỏng, chưa tự đo trên board. Xem [trien-khai-rockchip.md](trien-khai-rockchip.md).
- **TensorRT**: chưa có. Kiến trúc bộ xuất đã để chỗ (đăng ký thêm bộ xuất nhận ONNX).
- **Mosaic augmentation**: detection dùng mosaic mặc định của Ultralytics; không có ô
  điều chỉnh trong giao diện.
- **Đăng nhập / phân quyền**: không có. Mặc định chỉ nghe trên localhost.
- **Migration database (Alembic)**: bảng tạo bằng `create_all`; đổi lược đồ ở bản sau cần
  tự viết migration.
- **Nhiều GPU / huấn luyện phân tán**: một job dùng một GPU; job chạy lần lượt.

## Giới hạn của phần đã làm

- **Giấy phép**: YOLOv8, YOLO11, YOLO26, RT-DETR và mã huấn luyện detection là Ultralytics,
  AGPL-3.0. Dùng trong sản phẩm đóng mã cần giấy phép thương mại của Ultralytics. Xem
  [bảng giấy phép](gan-nhan-va-debug.md#9-giấy-phép-của-các-model).
- **Gán nhãn một người dùng**: không có đăng nhập nên nhật ký ghi `local-user`. Hai tab
  cùng sửa một ảnh thì lần lưu sau bị từ chối (không gộp tự động).
- **Gợi ý kiểm tra nhãn** là quy tắc trên điểm tin cậy và độ trùng khung; chưa dùng
  embedding hay ước lượng nhãn nhiễu.
- **Model từ vựng mở** chạy mỗi prompt một lượt (Grounding DINO), nên chậm khi nhiều lớp.
- **Faster R-CNN** chỉ nhận 80 lớp COCO thông dụng.
- **Debugger** chạy trên CPU; mạng lớn (VGG16) mất vài giây mỗi thao tác.
- **Chẩn đoán huấn luyện** là quy tắc kinh nghiệm trên đường cong, không phải kết luận về
  nguyên nhân.
- **`scripts/fetch_roboflow.py`** chưa được chạy trọn một lượt tải: khoá được cung cấp là
  Publishable Key (`rf_…`) và bị API từ chối; phần tải và giải nén chưa được kiểm chứng
  với máy chủ thật.
- **Docker image** đã được sửa để cài Ultralytics / Transformers nhưng **chưa build lại**
  sau thay đổi này.

- **Resume** dùng lại đúng cấu hình cũ, không đổi được số epoch hay siêu tham số. Dừng
  giữa epoch thì chạy lại epoch đó từ đầu (checkpoint lưu cuối mỗi epoch).
- **Tái lập**: seed, cấu hình, phiên bản dataset và môi trường đều được lưu, và thứ tự dữ
  liệu là xác định; nhưng chưa bật chế độ deterministic của cuDNN, nên hai lần chạy trên
  GPU có thể lệch nhau ở các chữ số cuối.
- **BCEWithLogitsLoss** dùng mục tiêu one-hot cho bài toán một nhãn; chưa hỗ trợ dataset
  đa nhãn.
- **Kiểm tra trùng ảnh** theo nội dung file (MD5): ảnh giống nhau nhưng nén lại hoặc đổi
  kích thước không bị phát hiện.
- **FLOPs** lấy từ bộ đếm của PyTorch (`FlopCounterMode`), tính phép nhân-cộng của conv và
  linear; các phép khác có thể không được đếm.
- **Suy luận thử một ảnh** chạy trên CPU trong tiến trình API (không tranh VRAM với job
  đang huấn luyện); không dùng để đo tốc độ.
- **Chạy trực tiếp (launcher `local`)**: tắt API server sẽ dừng job đang chạy; khi khởi
  động lại job được đánh dấu `failed` và có thể Resume. Với Celery, job trong hàng đợi vẫn
  còn trong Redis.
- **MLflow** chỉ nhận tham số, độ đo và tag; checkpoint không được tải lên MLflow (chúng
  nằm trong `storage/runs`).
- **ROC / PR** vẽ tối đa 20 lớp; AUC và AP trung bình vẫn tính trên mọi lớp.
- **Xuất ONNX** dùng bộ xuất TorchScript của PyTorch (`dynamo=False`), PyTorch đã đánh dấu
  là cũ; đã kiểm tra với opset 17 trên PyTorch 2.14.
- Bundle giao diện là một file khoảng 1.1 MB (330 KB sau gzip), chưa tách nhỏ.

## Lộ trình đề nghị

1. **Segmentation** trước (gần với phân loại nhất): định dạng ảnh + mask,
   `SegmentationTrainer`, FCN / DeepLabV3 từ torchvision, U-Net, Dice và Dice + CE,
   mIoU / Dice / pixel accuracy, hiển thị mask chồng ảnh.
2. **Gán nhãn segmentation**: provider SAM 2 / MobileSAM (khung → mask), trình sửa
   polygon, xuất COCO JSON; debugger và trình duyệt FP / FN cho detection.
3. **TensorRT**: bộ xuất nhận ONNX, build engine FP16, kiểm tra so với ONNX Runtime; chạy
   được cả trên Jetson.
4. **Vận hành**: Alembic, đăng nhập, lưu trữ S3 / MinIO, chọn GPU cho từng job, nhiều
   worker.
5. **Tiện ích**: tìm siêu tham số (sweep), sao chép cấu hình từ thí nghiệm cũ, Grad-CAM,
   đánh giá trên dataset khác, lượng tử hóa INT8.
