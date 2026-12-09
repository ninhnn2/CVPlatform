# Chạy mô hình an toàn công trường trên Jetson Orin Nano

Ngày 2026-12-10. Mô hình `safety-6cls-yolo26s` (xem
[mo-hinh-an-toan-cong-truong.md](mo-hinh-an-toan-cong-truong.md)) chạy bằng TensorRT trên
board, **không cần PyTorch hay Ultralytics**. Đã đối chiếu kết quả với máy phát triển và đã
chạy thử video và camera gắn trên board. Chưa thử với camera công trường.

## Kết quả

| | |
|---|---|
| Tốc độ, engine FP16, 640 px | **10.4 ms** mỗi khung trên GPU (trtexec); cả đường ống với camera CSI 1080p: **27 khung/giây** |
| Khớp với máy phát triển | Engine FP32: đúng số khung và đúng cảnh báo ở 800 / 800 ảnh. FP16: đúng cảnh báo ở 800 / 800 ảnh, đúng số khung ở 797 / 800 |
| Video thử | Cả 4 cảnh bật đúng cảnh báo (lửa, khói, không nón, dùng điện thoại) |
| Camera trên board | Đường ống chạy được 300 khung liên tục. Phòng tối, không có gì để phát hiện, không có cảnh báo nhầm |

## Board

| | |
|---|---|
| Thiết bị | Jetson Orin Nano Developer Kit (Super), 6 nhân, 7.6 GB RAM |
| Hệ thống | L4T R36.4.7 (JetPack 6.2), Ubuntu 22.04 |
| Có sẵn, đủ dùng | TensorRT 10.3 (`trtexec` và gói Python), CUDA 12.6, Python 3.10, numpy 1.21, OpenCV 4.8 có GStreamer |
| Không có | PyTorch, Ultralytics, ONNX Runtime, pycuda, cuda-python. **Không cài thêm gì** |
| Chế độ nguồn | 15 W (không đổi). Board còn chế độ cao hơn; mọi con số ở đây đo ở 15 W |
| Camera | IMX219 qua CSI (`/dev/video0`), đọc bằng `nvarguscamerasrc` |
| Ổ đĩa | Còn 17 GB trống; thư mục triển khai chiếm 277 MB |

Board dùng chung với nhiều dự án khác. Mọi thứ nằm gọn trong `~/safety-detector`.

## Thư mục trên board

```
~/safety-detector/
  safety_trt.py                      chạy mô hình + quy tắc cảnh báo (một file, chỉ cần numpy, OpenCV, TensorRT)
  build_engine.sh                    build engine từ ONNX bằng trtexec
  safety-6cls-yolo26s-v1.onnx        mô hình xuất từ nền tảng (38 MB) + file metadata
  safety-640-fp16.engine             engine nên dùng (23 MB)
  safety-640-fp32.engine             engine đối chiếu (40 MB)
  check/images/                      800 ảnh kiểm tra (200 ảnh mỗi nguồn dữ liệu, 177 MB)
  check/ref-onnx-pc.json             kết quả chuẩn tính trên máy phát triển
  check/board-fp32.json, board-fp16.json
  safety-demo-video.mp4, out-video/  video thử và kết quả có vẽ khung
```

Mã nguồn hai file đầu nằm ở [`scripts/jetson/`](../scripts/jetson/).

## Cách chạy

```bash
cd ~/safety-detector
# camera CSI gắn trên board; bỏ --frames để chạy tới khi bấm Ctrl+C
python3 safety_trt.py --model safety-640-fp16.engine --source csi --frames 300
# file video, ghi video có vẽ khung và danh sách cảnh báo
python3 safety_trt.py --model safety-640-fp16.engine --source clip.mp4 --out out --report out/report.json
# thư mục ảnh
python3 safety_trt.py --model safety-640-fp16.engine --source anh/ --out out
```

`--source` cũng nhận số thứ tự camera USB (`0`, `1`). Camera IP (RTSP) chưa thử.

Ngưỡng mặc định là ngưỡng riêng từng lớp, lấy từ
[phan-tich-production-an-toan.md](phan-tich-production-an-toan.md): lửa 0.2, khói 0.25, không
nón 0.3, còn lại 0.35. `--conf 0.35` đặt một ngưỡng chung. Với video và camera, cảnh báo chỉ
bật khi điều kiện giữ liên tục `--min-frames` khung (mặc định 15).

Engine gắn với đúng GPU và đúng phiên bản TensorRT đã build nó. Đổi board hoặc nâng JetPack
thì build lại (5 phút cho FP32, 11 phút cho FP16):

```bash
./build_engine.sh safety-6cls-yolo26s-v1.onnx 640 fp16
```

## Kiểm chứng

Cùng 800 ảnh, cùng mã tiền xử lý và hậu xử lý; chỉ khác phần chạy mạng.

| Chạy bằng | Số khung | Tổng điểm tin cậy | person / fire / smoke / phone / hardhat / no_hardhat | Cảnh báo: khói / lửa / không nón / điện thoại |
|---|---|---|---|---|
| Máy phát triển, ONNX Runtime FP32 | 2 902 | 2 176.721 | 1383 / 141 / 98 / 84 / 704 / 492 | 90 / 53 / 324 / 84 |
| Board, TensorRT FP32 | 2 902 | 2 176.659 | 1383 / 141 / 98 / 84 / 704 / 492 | 90 / 53 / 324 / 84 |
| Board, TensorRT FP16 | 2 901 | 2 176.306 | 1382 / 141 / 98 / 84 / 703 / 493 | 90 / 53 / 324 / 84 |

So từng ảnh, FP32 trên board cho đúng số khung mỗi lớp ở 800 / 800 ảnh, điểm tin cậy lệch
nhiều nhất 0.008. FP16 khác ở 3 ảnh (một khung nằm sát ngưỡng), cảnh báo vẫn giống hệt.

Mã chạy độc lập này cũng đã được so với Ultralytics trên máy phát triển ở ngưỡng chung 0.35:
cảnh báo giống nhau ở 800 / 800 ảnh, số khung mỗi lớp giống nhau ở 784 / 800 ảnh (2 827 khung
so với 2 810). Chênh lệch đến từ cách đệm ảnh: Ultralytics đệm vừa đủ theo tỉ lệ ảnh, còn mã
này luôn đệm thành hình vuông 640 × 640, là kích thước engine nhận.

## Tốc độ

Chế độ 15 W, engine FP16, 640 px:

| Phép đo | Kết quả |
|---|---|
| `trtexec`, chỉ GPU, chạy liên tục | 10.4 ms (96 khung/giây); FP32: 20.5 ms |
| Trong `safety_trt.py`, chạy liên tục một ảnh | 11.9 ms |
| Trong đường ống thật | khoảng 21.7 ms chạy mạng + 7–10 ms tiền xử lý + 1–2 ms hậu xử lý |
| Camera CSI 1080p, không ghi video | **27 khung/giây** |
| File video, có ghi video kết quả | 23 khung/giây |

Chạy mạng trong đường ống thật chậm gấp đôi lúc chạy liên tục vì GPU của board tự hạ xung nhịp
mỗi khi rảnh giữa hai khung hình (bộ điều tốc `nvhost_podgov`). Khoá xung nhịp bằng
`sudo jetson_clocks` sẽ lấy lại phần này; chưa làm vì đó là thay đổi cấu hình hệ thống của
board.

Ghi video 1080p bằng OpenCV trên board rất chậm (7 khung/giây) vì nén bằng CPU. Khi cần ghi
video ở độ phân giải cao, dùng bộ nén phần cứng của Jetson qua GStreamer; chưa làm.

## Giới hạn

- **Chưa có theo vết, chưa có vùng quan tâm**: mỗi khung hình được xét riêng, chỉ có quy tắc
  15 khung liên tiếp. Xem danh sách việc trong
  [phan-tich-production-an-toan.md](phan-tich-production-an-toan.md).
- **Chưa chạy lâu**: lần dài nhất là 300 khung. Chưa đo nhiệt độ, rò bộ nhớ, hay hành vi khi
  camera mất tín hiệu.
- **Chỉ có engine 640 px.** ONNX cho phép kích thước khác; engine 1280 px chưa build, chưa đo.
- **Một camera, một tiến trình.** Chưa thử nhiều camera cùng lúc.
- Quy tắc cảnh báo trong `safety_trt.py` là bản chép tay của `scripts/safety_demo.py`; sửa một
  bên phải sửa bên kia.

## Thay đổi đã làm trên board

- Tạo `~/safety-detector` (277 MB). Gỡ: `rm -rf ~/safety-detector`.
- Không cài gói nào, không đổi chế độ nguồn, không đụng tới thư mục hay container khác.
- Đăng nhập bằng khoá SSH đã có sẵn từ trước; không thêm khoá mới.
