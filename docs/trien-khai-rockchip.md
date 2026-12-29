# Huấn luyện và triển khai trên NPU Rockchip

Từ dataset tới tệp `.rknn` chạy trên RV1103/RV1106, RK3562/3566/3568/3588 (và RK3576 với
rknn-toolkit2 bản 2.x). Ví dụ xuyên suốt là camera RV1106 đếm người và chụp khuôn mặt.

## 1. Chuẩn bị một lần: rknn-toolkit2

Bộ chuyển đổi của Rockchip chỉ có bản cho Python cũ, nên nó nằm trong môi trường riêng, nền
tảng gọi sang đó:

```sh
conda create -n rknn python=3.8 -y
conda run -n rknn pip install rknn_toolkit2-1.6.0+81f21f4d-cp38-cp38-linux_x86_64.whl
```

Tệp `.whl` lấy từ `airockchip/rknn-toolkit2`. **Bản toolkit phải khớp bản runtime trên board**
(`strings librknnmrt.so | grep version`). Nền tảng tự tìm trong các môi trường conda; đặt ở chỗ
khác thì ghi `CNN_PLATFORM_RKNN_PYTHON=/đường/dẫn/python` vào `.env`.

## 2. Huấn luyện

**Training** → Task = Object detection → Architecture = **YOLOv8-n**. Các mục khác như mọi model
detection.

| Kiến trúc | Xuất RKNN | Ghi chú |
|---|---|---|
| YOLOv8 n/s/m | Được | Nên dùng. Toàn phép chập, NPU đời thấp chạy hết |
| YOLO11 n/s/m | Được, nhưng xem mục 5 | Khối attention chậm trên RV1106 và đã hỏng khi lượng tử hoá bằng toolkit 1.6.0 |
| YOLO26, RT-DETR | Không | Đầu ra khác, chưa hỗ trợ |

Dataset người + khuôn mặt: `scripts/build_person_face_dataset.py --fetch`, rồi import thư mục
`person-face` ở trang Datasets. WIDER FACE và trọng số SCRFD dùng để gán nhãn chéo chỉ cho phép
**nghiên cứu, phi thương mại**; làm sản phẩm bán ra thì phải thay bằng dữ liệu có quyền.

## 3. Xuất

**Model Registry** → model → **Export** → Format = **RKNN (Rockchip NPU)**:

| Ô | Nên đặt |
|---|---|
| Input width × height | Theo tỉ lệ hình camera: 640 × 384 cho 16:9. Bội số của 32 |
| Rockchip SoC | Đúng chip trên board |
| Calibration images | 100 là đủ; lấy đều từ tập train của chính model |
| INT8 | Bắt buộc với RV1103/RV1106 |

Hoặc qua API: `POST /api/models/{id}/export` với `{"format": "rknn", "image_size": 640,
"image_height": 384, "target_platform": "rv1106"}`.

Tệp ra kèm `.metadata.json` (thứ tự đầu ra, stride, tên lớp) và `.log` của toolkit.

## 4. Chạy trên board

Model dừng trước bước giải mã khung: gộp toạ độ (0–640) và điểm (0–1) vào chung một thang INT8 thì
điểm mất hết. CPU của board làm phần còn lại:

1. Thu ảnh vào 640 × 384 giữ tỉ lệ, phần thừa tô xám 114, RGB uint8 NHWC. Không chia 255.
2. Đọc sáu đầu ra `box0 cls0 box1 cls1 box2 cls2` (stride 8, 16, 32).
   Trên RV1106 nên lấy dạng `RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR`: dữ liệu nằm liền nhau
   (`cao × rộng × kênh`), dù `size_with_stride` lớn hơn. Số đó chỉ là kích thước vùng đệm phải cấp
   phát; dùng nó để tính bước nhảy thì model hai lớp đọc ra toàn khung sai.
3. Với mỗi ô: bỏ qua nếu điểm lớp thấp hơn ngưỡng (so ngay trên số INT8 cho nhanh); còn lại lấy
   softmax trên 16 mức của mỗi cạnh, nhân stride, rồi NMS.

Bản tham chiếu bằng Python: `decode()` trong `training_engine/rockchip/__init__.py`. Bản C chạy thật trên
RV1106 (RGA thu ảnh, giải mã, NMS, bám theo vật): thư mục `driver/detect/` của repo MCCam.

## 5. Kiểm tra: trình mô phỏng không phải là board

Khi xuất, nền tảng chạy model đã lượng tử hoá trong trình mô phỏng trên 16 ảnh val và so khung với
model gốc; dưới 70 % là báo lỗi. Phép thử này bắt được lỗi calib và lỗi cắt đồ thị, **không** bắt
được lỗi của chính NPU. Ví dụ đo thật: YOLO11n (COCO, INT8, toolkit 1.6.0) đạt 97 % trong trình mô
phỏng, nhưng trên RV1106 chỉ tìm được 20–30 % số người mà bản gốc tìm được.

Vì vậy trước khi huấn luyện dài: huấn luyện vài epoch, xuất, đo **trên board** tốc độ và độ chính
xác, ổn rồi mới chạy đủ. Số đo trên RV1106G, đầu vào 640 × 384, INT8:

| Model | Thời gian NPU | Người tìm được (ảnh công trường / COCO) |
|---|---|---|
| YOLOv8n COCO | 37–41 ms | 82 % / 64 % |
| YOLO11n COCO | 83 ms | 20–30 % |
| YOLOv8n người + khuôn mặt | 37 ms | 84 % / 66 % |

Hai model COCO đo ở ngưỡng 30, model người + khuôn mặt ở ngưỡng 35. Model này huấn luyện 50 epoch trên
24 565 ảnh (2 giờ 20 phút), mAP50 trên tập val là 0,896. Ở ngưỡng 45 dùng trên camera: người đúng
93–95 % và tìm được 66–78 %, khuôn mặt đúng 97–98 % và tìm được 85 % (320 ảnh val, đo trên board).
