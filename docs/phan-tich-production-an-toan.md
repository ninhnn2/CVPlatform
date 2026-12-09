# Mô hình an toàn công trường: còn thiếu gì để chạy thật

Phân tích đầu ra của `safety-6cls-yolo26s` (xem
[mo-hinh-an-toan-cong-truong.md](mo-hinh-an-toan-cong-truong.md)) ngày 2026-12-09, trên ảnh
không dùng để huấn luyện và chỉ so với nhãn người vẽ. Script:
[`scripts/analyse_safety_errors.py`](../scripts/analyse_safety_errors.py); kết quả và ảnh lỗi ở
`storage/artifacts/safety-analysis/`.

## Kết luận

Mô hình đủ tốt để **chạy thử có người giám sát**, chưa đủ để tự động báo động. Sáu việc cần
làm, xếp theo mức ảnh hưởng:

| # | Việc | Vì sao (đo được) |
|---|---|---|
| 1 | Đặt **ngưỡng riêng từng lớp** thay cho 0.35 chung | Ngưỡng lửa 0.2 bắt 95 % ảnh có lửa, so với 85 % ở 0.35; báo nhầm tăng từ 0.5 % lên 1.2 % |
| 2 | **Đo trên video camera thật**, theo sự kiện | Chưa có số nào từ camera công trường. Mọi con số ở đây là trên ảnh dataset công khai |
| 3 | Xử lý **vật nhỏ**: cắt vùng người rồi mới xét nón, hoặc chia ô ảnh | Đầu dưới 16 px: bắt được 0–18 % (ảnh gần). Từ 32 px trở lên: 88–96 % |
| 4 | **Theo vết + vùng quan tâm + chống báo lặp** | Mô hình báo "không nón" cho mọi đầu trần, kể cả người đi đường; mỗi khung hình là một cảnh báo |
| 5 | Bổ sung **ảnh âm khó** và sửa nhãn thiếu | Điện thoại bị nhầm với ly nước, ví, giấy cầm tay; đầu hói, tóc bạc bị gọi là có nón |
| 6 | Hoàn thiện **đường xuất mô hình** | File ONNX trả đầu ra thô, bên dùng phải tự chạy NMS; chưa có TensorRT |

## 1. Điểm tin cậy thấp hơn thực tế, nên ngưỡng 0.35 là quá cao cho lửa

Trong các khung mô hình chấm điểm 0.3–0.4, có 55–62 % là đúng; ở 0.6–0.7 là 88–95 %. Tức
điểm số **khiêm tốn hơn** tỉ lệ đúng thật, ở mọi lớp. Hệ quả: phần lớn vật bị "bỏ sót" thật ra
mô hình có thấy, chỉ là điểm dưới ngưỡng. Với lửa: 889 khung thấy nhưng dưới ngưỡng, 442 khung
không thấy.

Theo từng ảnh (bắt được / báo nhầm), ảnh vào 640 px:

| Cảnh báo | Ngưỡng 0.2 | 0.25 | 0.3 | 0.35 (đang dùng) | 0.5 |
|---|---|---|---|---|---|
| Lửa (D-Fire test) | **95 % / 1.2 %** | 92 % / 0.9 % | 90 % / 0.7 % | 85 % / 0.5 % | 66 % / 0.1 % |
| Khói (D-Fire test) | 93 % / 4.8 % | **91 % / 4.0 %** | 88 % / 3.3 % | 84 % / 2.7 % | 69 % / 1.5 % |
| Không nón, ảnh gần (Hard Hat Workers) | 98 % / 1.0 % | 97 % / 0.9 % | **96 % / 0.9 %** | 95 % / 0.8 % | 91 % / 0.6 % |
| Không nón, chụp rộng (Construction-PPE) | 92 % / 4.6 % | **88 % / 2.8 %** | 88 % / 2.8 % | 86 % / 2.8 % | 77 % / 0.9 % |
| Điện thoại (FPI-Det) | 88 % / 11.8 % | 86 % / 9.6 % | 84 % / 8.0 % | **82 % / 6.3 %** | 72 % / 3.8 % |

Ngưỡng in đậm là đề xuất khởi đầu: lửa 0.2, khói 0.25, không nón 0.25–0.3, điện thoại 0.35.
Bỏ sót lửa đắt hơn báo nhầm, nên lửa lấy ngưỡng thấp. Ngưỡng cuối cùng phải chọn lại trên
video của chính camera sẽ dùng. `scripts/safety_demo.py` hiện chỉ nhận một ngưỡng chung.

## 2. Vật nhỏ là nguồn bỏ sót lớn nhất

Tỉ lệ bắt được theo kích thước vật trong ảnh đưa vào mạng (640 px, ngưỡng 0.35):

| Lớp | dưới 16 px | 16–32 px | 32–64 px | trên 64 px |
|---|---|---|---|---|
| Có nón (Hard Hat Workers) | 18 % | 74 % | 94 % | 96 % |
| Không nón (Hard Hat Workers) | 0 % | 67 % | 88 % | 93–96 % |
| Không nón (Construction-PPE) | 16–52 % | 48 % | 78 % | 97 % |
| Người (Construction-PPE) | 14–41 % | 77 % | 89 % | 100 % |
| Lửa (D-Fire) | 6–27 % | 47 % | 62 % | 69–75 % |
| Điện thoại (FPI-Det) | — | 61 % | 81 % | 86–88 % |

Quy tắc rút ra: muốn biết có nón hay không một cách tin được, **đầu phải rộng từ 32 px trong
ảnh đưa vào mạng**. Đầu người rộng khoảng 0.25 m, nên với camera 1920 px góc ngang 90° thu
về 640 px, 32 px tương ứng người đứng cách camera chỉ khoảng 2.5 m; chạy ở 1280 px là khoảng
5 m. (Tính bằng công thức ở [nghien-cuu-calib-khoang-cach.md](nghien-cuu-calib-khoang-cach.md),
chưa đo trên camera thật.) Camera bao quát cả công trường vì vậy không đủ điểm ảnh cho bài
toán nón nếu đưa cả khung hình vào mạng một lần.

Ba hướng xử lý, có thể kết hợp:

- **Hai bước**: tìm người trên cả khung hình (người cao 1.7 m nên còn 64 px ở khoảng 8 m với
  cấu hình trên), rồi cắt vùng người ở độ phân giải gốc và xét nón, điện thoại trên vùng cắt.
  Cần thêm một lần chạy mạng cho mỗi người hoặc mỗi nhóm người.
- **Chia ô ảnh** (tiling, kiểu SAHI): chạy mạng trên các ô chồng mép. Thời gian tăng theo số ô.
- **Chọn camera theo bài toán**: ống kính hẹp hơn hoặc độ phân giải cao hơn cho vùng bắt buộc
  đội nón.

Chạy thẳng cả khung hình ở 1280 px **không phải** giải pháp chung. Nó giúp ảnh chụp rộng (không
nón ở Construction-PPE: bắt được 55 % → 67 % số khung) nhưng làm xấu ảnh gần: khói từ 73 % xuống
57 %, báo nhầm điện thoại theo ảnh từ 6.3 % lên 10.1 %, và khung người lớn bị cắt cụt (mép dưới
lệch trung bình 6.7 % chiều cao, so với 0.2 % ở 640 px). Mô hình được huấn luyện ở 640 px.

## 3. Báo nhầm là gì, bỏ sót là gì

Xem 48 ca điểm cao nhất của mỗi loại (ảnh ở `storage/artifacts/safety-analysis/false-*.jpg`
và `missed-*.jpg`). Đánh giá bằng mắt, không phải đếm chính xác:

| Lớp | Báo nhầm thực chất là | Việc cần làm |
|---|---|---|
| Điện thoại | Khoảng một phần ba là **điện thoại thật mà dataset không gán nhãn**. Còn lại chủ yếu là vật cầm tay: ly nước, chai, ví, sách, giấy, đồ ăn | Gán bổ sung nhãn thiếu; thêm ảnh âm "cầm vật khác" |
| Không nón (Hard Hat Workers) | Gần như toàn bộ là **đầu trần thật** (người đeo khẩu trang, đám đông) mà dataset không gán nhãn | Gán bổ sung. Độ chính xác thật cao hơn con số 0.91 đo được. Cũng cho thấy mô hình báo mọi đầu trần, kể cả ngoài công trường → cần vùng quan tâm |
| Lửa | Hầu hết là **lửa thật**, chỉ khác cách chia khung (một đám cháy vẽ một khung hay nhiều khung) | Không cần sửa mô hình. Đánh giá lửa theo ảnh hoặc theo sự kiện, đừng theo khung |
| Không nón (Construction-PPE), bỏ sót | Đầu rất nhỏ (3–10 px), đầu nhìn từ sau lưng; **đầu hói và tóc bạc bị gọi là có nón** | Vật nhỏ: mục 2. Thêm ảnh đầu hói, tóc bạc, nhìn từ sau |

Số liệu theo khung ở ngưỡng 0.35, để biết quy mô:

| Lớp | Đúng | Không có gì ở đó | Khung lệch | Sai lớp | Bỏ sót: thấy nhưng điểm thấp / không thấy |
|---|---|---|---|---|---|
| Lửa | 1 534 | 89 | 248 | 3 | 889 / 442 |
| Khói | 1 679 | 71 | 152 | 16 | 325 / 300 |
| Có nón (HHW) | 4 002 | 175 | 111 | 5 | 265 / 207 |
| Không nón (HHW) | 922 | 54 | 38 | 1 | 56 / 57 |
| Điện thoại | 840 | 86 | 11 | 0 | 110 / 92 |
| Không nón (PPE) | 99 | 0 | 8 | 4 | 24 / 45 (và 9 bị gọi là có nón) |

Nhầm giữa hai lớp nón rất hiếm ở ảnh gần (1 + 3 ca trên 5 517 đầu), nhiều hơn ở ảnh chụp rộng
(9 trên 179 đầu không nón bị gọi là có nón).

## 4. Tốc độ và file xuất

Đo trên RTX 2060 (máy phát triển), 200 ảnh, từng ảnh một, tính cả tiền và hậu xử lý:

| Chạy bằng | 640 px | 1280 px |
|---|---|---|
| PyTorch, GPU, FP32 | 14.6 ms (69 khung/giây) | 40.5 ms (25 khung/giây) |
| PyTorch, GPU, FP16 | 15.9 ms (63 khung/giây) | 21.9 ms (46 khung/giây) |
| ONNX Runtime, CPU | 56 ms (18 khung/giây), chưa tính NMS | chưa đo |

Một GPU cỡ này đủ cho vài camera ở 640 px nếu mỗi camera chỉ cần 5–10 khung/giây. Chưa đo
trên Jetson hay TensorRT (nền tảng chưa có đường xuất TensorRT).

**File ONNX cần NMS ở bên dùng.** Đầu ra `[1, 10, 8400]` là thô: 4 số khung (tâm x, tâm y,
rộng, cao, theo pixel của ảnh 640) và 6 điểm lớp cho từng trong 8 400 vị trí. Một ảnh có 4 vật
cho ra 41 vị trí trên ngưỡng 0.35. Thêm NMS theo lớp (IoU 0.7) thì khớp số khung với PyTorch
ở 95 / 100 ảnh thử, điểm số lệch tối đa 0.03; 5 ảnh còn lại chưa truy nguyên nhân (nhiều khả
năng do cách đệm ảnh khác nhau). Metadata đi kèm file ONNX hiện chỉ ghi "xem tài liệu
Ultralytics" cho phần giải mã: cần ghi rõ định dạng này, hoặc xuất kèm NMS.

## 5. Những gì chưa đo, và vì sao quan trọng

- **Video thật.** Cảnh báo dùng quy tắc 15 khung liên tiếp, mới thử trên video ghép từ ảnh
  tĩnh. Con số người vận hành cần là số cảnh báo nhầm mỗi giờ và tỉ lệ sự kiện bị sót, trên
  vài giờ video của chính công trường.
- **Đêm, hồng ngoại, mưa, ngược sáng, bụi.** Không có trong tập đánh giá.
- **Quy tắc "đang dùng điện thoại".** Mới đo việc tìm ra cái điện thoại. Chưa có dữ liệu gán
  nhãn hành vi để đo quy tắc ghép điện thoại với người.
- **Người** chỉ có 481 khung người vẽ để chấm (Construction-PPE). Đủ để thấy mô hình ổn, chưa
  đủ để tin con số đến hàng phần trăm.
- **Mũ, nón ở Việt Nam** (nón lá, mũ vải, mũ bảo hiểm xe máy, khăn trùm): chưa có ảnh nào.

## 6. Danh sách việc cho bản chạy thật

Thứ tự đề xuất. Mục nào cũng **chưa làm**, trừ khi ghi khác.

1. **Thu 2–4 giờ video từ camera thật**, gồm cả đêm nếu có ca đêm. Gán nhãn sự kiện (không
   cần gán từng khung). Đây là thước đo cho mọi việc bên dưới.
2. **Ngưỡng riêng từng lớp** trong `safety_demo.py` và trong cấu hình triển khai.
3. **Theo vết** (ByteTrack có sẵn trong Ultralytics): một người một cảnh báo, kèm thời gian
   chờ trước khi báo lại.
4. **Vùng quan tâm theo camera**: nơi bắt buộc đội nón, nơi cấm dùng điện thoại, vùng bỏ qua
   (đường ngoài hàng rào). Khi có calib camera, vùng có thể vẽ theo mét trên mặt bằng thay vì
   theo pixel.
5. **Hai bước cho nón và điện thoại** (mục 2), sau khi đo trên video thật thấy cần.
6. **Vòng dữ liệu**: người vận hành đánh dấu cảnh báo sai → ảnh vào hàng chờ gán nhãn của nền
   tảng (Annotation QA đã có) → huấn luyện lại định kỳ. Gán bổ sung nhãn thiếu ở Hard Hat
   Workers và FPI-Det cũng đi qua đường này.
7. **Ảnh âm khó**: vật cầm tay, đầu hói, tóc bạc, nón tối màu, mũ lưỡi trai; với lửa và khói:
   đèn, hoàng hôn, tia hàn, sương, bụi, hơi nước.
8. **Xuất mô hình**: ONNX kèm NMS hoặc tài liệu giải mã; TensorRT FP16 và đo trên thiết bị
   đích.
9. **Vận hành**: lưu ảnh bằng chứng của mỗi cảnh báo; theo dõi số cảnh báo mỗi camera mỗi ngày
   để phát hiện camera bị che, lệch, mờ; ghi phiên bản mô hình và ngưỡng vào từng cảnh báo.
10. **Pháp lý**: Ultralytics là AGPL-3.0 (dùng thương mại kín cần mua giấy phép hoặc đổi kiến
    trúc); giấy phép Hard Hat Workers chưa rõ; camera quay người lao động cần thông báo và quy
    định lưu trữ theo luật bảo vệ dữ liệu cá nhân.

## Chạy lại phân tích

```bash
.venv/bin/python scripts/analyse_safety_errors.py \
  --weights storage/models/safety-6cls-yolo26s/best.pt --imgsz 640 --sheets
```

Cần dataset ở `storage/imports/detection/safety-unified`
([chuan-dataset-detection.md](chuan-dataset-detection.md)). Mất khoảng 3 phút trên RTX 2060.
