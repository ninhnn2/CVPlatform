# Mô hình an toàn công trường (một mô hình, 6 lớp)

Một detector cho cả ba bài toán: **người**, **lửa / khói**, **điện thoại**, **có / không đội
nón bảo hộ**. Huấn luyện ngày 2026-12-06 trên một laptop RTX 4060 8 GB, qua chính
nền tảng (experiment `safety-6cls-yolo26s`).

| Lớp | Ý nghĩa |
|---|---|
| `person` | cả người |
| `fire` | ngọn lửa |
| `smoke` | khói (thêm vì dataset lửa có sẵn nhãn khói; khói thường xuất hiện trước lửa) |
| `phone` | điện thoại |
| `hardhat` | đầu **có** nón bảo hộ |
| `no_hardhat` | đầu **không** nón bảo hộ (gồm cả mũ lưỡi trai, mũ len) |

"Đang xem / dùng điện thoại" không phải một lớp mà là **quy tắc** chạy sau detector (mục
"Dùng mô hình").

## Kết quả

Huấn luyện xong 50/50 epoch trong 8 giờ 14 phút. mAP50-95 trên val tăng đến tận epoch cuối
nên bản tốt nhất là **epoch 50** (`storage/runs/82c1b333-cf44-4145-ae6c-2a7b992db6f5/best.pt`,
trong Model Registry là `safety-6cls-yolo26s` v1).

| Epoch | 1 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| mAP50 val | 0.695 | 0.798 | 0.821 | 0.829 | 0.839 | **0.845** |
| mAP50-95 val | 0.424 | 0.516 | 0.547 | 0.558 | 0.569 | **0.577** |

### Cảnh báo có bật đúng không (mức ảnh)

Đây là con số sát với cách dùng nhất: ảnh **có** sự việc thì có cảnh báo không (bắt được), ảnh
**không có** thì có cảnh báo nhầm không. Chỉ tính trên ảnh không dùng để huấn luyện, so với nhãn
người vẽ, ngưỡng 0.35, ảnh vào 640 px.

| Cảnh báo | Bộ ảnh | Bắt được | Báo nhầm |
|---|---|---|---|
| lửa **hoặc** khói | D-Fire test (4 306 ảnh) | **89 %** (2 047 / 2 301) | **1.0 %** (20 / 2 005) |
| lửa | D-Fire test | 85 % (946 / 1 115) | 0.5 % (16 / 3 191) |
| khói | D-Fire test | 84 % (1 755 / 2 081) | 2.7 % (60 / 2 225) |
| không nón, ảnh gần | Hard Hat Workers test (2 001) | **95 %** (392 / 413) | 0.8 % (13 / 1 588) |
| không nón, công trường chụp rộng | Construction-PPE val (200) | 86 % (78 / 91) | 2.8 % (3 / 109) |
| điện thoại | FPI-Det test (2 225) | 82 % (856 / 1 042) | 6.3 % (74 / 1 183) |

Với video, cảnh báo cần điều kiện giữ liên tục 15 khung hình, nên một khung bị sót không làm
mất cảnh báo, và một khung báo nhầm lẻ loi không bật cảnh báo. Các tỉ lệ trên là **theo từng
ảnh**, chưa đo trên video thật.

FPI-Det test ở đây là 2 225 ảnh thay vì 2 349: 5.8 % ảnh FPI-Det đã bị bỏ khi gộp (đầu có
nón hay không còn mơ hồ, xem bên dưới). Các ca báo nhầm điện thoại chưa được xem từng ảnh. Một
phần có thể là điện thoại có thật mà dataset không gán nhãn.

### Theo từng khung (chỉ so với khung người vẽ)

[`scripts/eval_safety_by_source.py`](../scripts/eval_safety_by_source.py): mỗi nguồn chỉ chấm
những lớp mà nguồn đó gán tay.

| Nguồn | Lớp | Số khung | Precision | Recall | AP50 | AP50-95 |
|---|---|---|---|---|---|---|
| D-Fire test | fire | 2 875 | 0.713 | 0.644 | 0.722 | 0.387 |
| D-Fire test | smoke | 2 311 | 0.805 | 0.778 | 0.828 | 0.521 |
| Hard Hat Workers test | hardhat | 4 479 | 0.918 | 0.918 | 0.944 | 0.550 |
| Hard Hat Workers test | no_hardhat | 1 038 | 0.898 | 0.901 | 0.934 | 0.638 |
| FPI-Det test | phone | 1 102 | 0.888 | 0.824 | 0.879 | 0.602 |
| Construction-PPE val | person | 481 | 0.950 | 0.906 | 0.955 | 0.823 |
| Construction-PPE val | hardhat | 294 | 0.897 | 0.840 | 0.874 | 0.686 |
| Construction-PPE val | no_hardhat | 179 | 0.835 | **0.592** | 0.667 | 0.419 |

- **Lửa** có AP theo khung thấp nhất (0.72). D-Fire có nhiều đám cháy nhỏ và xa, và cùng một
  đám cháy có ảnh vẽ một khung, có ảnh vẽ nhiều khung. Ở mức ảnh, 85 % ảnh có lửa vẫn được báo.
- **Người** chỉ có nhãn người vẽ trong Construction-PPE (200 ảnh). AP50 0.955 ở đây là con số
  đáng tin cho lớp này.
- **Không nón ở công trường chụp rộng** yếu nhất (recall theo khung 0.59). Ảnh Construction-PPE
  rộng 2048 px nên đầu người chỉ khoảng 20 px; thu về 640 px thì đầu còn chừng 6 px. Xem mục
  "Cỡ ảnh vào".
- Construction-PPE không có tập test riêng. Val của nó nằm trong tập val dùng để chọn epoch,
  nhưng epoch được chọn là epoch cuối nên việc chọn không ảnh hưởng.

Tập test gộp (8 532 ảnh) do nền tảng tự đánh giá cho mAP50 **0.880**, mAP50-95 **0.587**.
Riêng lớp người đạt AP50 0.959 trên tập này, nhưng phần lớn nhãn người ở đó do teacher vẽ, nên
con số này lạc quan.

### Cỡ ảnh vào: 640 hay 1280

Cùng mô hình (huấn luyện ở 640 px), chỉ đổi cỡ ảnh lúc chạy:

| Nguồn | Lớp | AP50 ở 640 | AP50 ở 1280 |
|---|---|---|---|
| Construction-PPE (ảnh 2048 px, chụp rộng) | hardhat | 0.874 | **0.921** |
| Construction-PPE | no_hardhat | 0.667 | **0.760** |
| D-Fire (ảnh nhỏ) | smoke | **0.828** | 0.675 |
| FPI-Det (ảnh cắt từng người) | phone | **0.879** | 0.836 |
| Hard Hat Workers (ảnh 640 px) | no_hardhat | **0.934** | 0.900 |

Chọn theo camera:

- **640** khi người chiếm phần lớn khung hình: camera gần, ảnh đã cắt quanh người.
- **1280** khi camera bao quát cả công trường, đầu người chỉ còn vài chục pixel.

Ở 1280 trên ảnh nhỏ, mô hình bắt đầu báo nhầm: trong demo, cái bay trát tường bị nhận là điện
thoại. Cách triệt để hơn là tinh chỉnh mô hình ở 960–1280 px bằng ảnh camera công trường thật.

### Demo đầu-cuối

[`scripts/safety_demo.py`](../scripts/safety_demo.py) chạy trên 14 ảnh chưa dùng để huấn
luyện, và trên một video ghép từ 4 trong số đó (mỗi cảnh 3 giây, 10 khung/giây). Kết quả nằm ở
`storage/artifacts/safety-demo*/`.

| Ảnh | Kết quả |
|---|---|
| 4 ảnh lửa / khói (D-Fire) | cả 4 đều có cảnh báo; 1 ảnh có cả lửa lẫn khói chỉ báo lửa |
| 2 ảnh không cháy (D-Fire) | không báo, đúng |
| 3 ảnh người dùng điện thoại (FPI-Det) | báo 2/3; sót 1 điện thoại nhỏ cầm ngang ngực |
| Công trường 8 người, 1 không nón (Hard Hat Workers) | đúng: 7 nón, 1 không nón |
| Công trường 12 người, 2 không nón ở mép ảnh (Hard Hat Workers) | ở 640 **sót** cả 2 (bị cắt ở mép); ở 1280 bắt được cả 2 |
| Thợ đội mũ lưỡi trai, ảnh cận | **sót** ở 640 (không thấy đầu); ở 1280 bắt được, nhưng thêm báo nhầm điện thoại (cái bay) |
| Kho hàng, người mặc áo phản quang không nón (Construction-PPE) | báo không nón, đúng |
| Công trường trên cao, chụp rộng (Construction-PPE) | ở 640 không thấy 3 nón; ở 1280 thấy đủ 3. Cả hai cỡ đều gọi một **nón màu tối** là "không nón" (báo nhầm) |

Video: mỗi cảnh báo bật đúng sau 15 khung như thiết kế. Cảnh khói mỏng trên đồi **không** bật
cảnh báo: trong ảnh gốc mô hình thấy khói với độ tin cậy 0.59, nhưng khi ảnh bị thu nhỏ vào
khung video 960×540 thì độ tin cậy tụt xuống dưới 0.35. Khói mỏng nhạy với cỡ ảnh.

### Xuất mô hình

Đã đăng ký trong **Model Registry** (`safety-6cls-yolo26s` v1) và xuất ONNX qua nền tảng
(`safety-6cls-yolo26s-v1.onnx`, 38 MB, opset 17, đầu ra `[1, 10, 8400]`). So với PyTorch, sai
lệch lớn nhất là 7×10⁻⁴ (tương đối 1×10⁻⁶, đo bằng onnxruntime trên CPU).

## Dữ liệu: vì sao phải gán nhãn chéo

Không có dataset công khai nào gán nhãn đủ 6 lớp. Bốn bộ đã có, mỗi bộ chỉ gán lớp của mình:

| Nguồn | Gán tay | Thiếu |
|---|---|---|
| D-Fire (21 527 ảnh) | fire, smoke | người, điện thoại, nón |
| Hard Hat Workers (19 745) | hardhat, no-hardhat | người, điện thoại |
| FPI-Det (22 879, ảnh cắt từng người từ camera giám sát) | phone, head | người; head chưa biết có nón hay không |
| Construction-PPE (1 000) | Person, helmet, no_helmet | điện thoại |

Gộp thẳng thì mô hình sẽ học rằng người trong ảnh cháy là "nền", điện thoại trong ảnh công
trường là "nền", và tệ nhất là học sai lớp nón trên 29 000 cái đầu của FPI-Det. Vì vậy lớp
thiếu được điền bởi **mô hình thầy** (teacher), chỉ giữ khung đủ chắc:

- **Người, điện thoại**: YOLO26-x huấn luyện sẵn trên COCO, ngưỡng 0.5.
- **Nón**: một YOLO26-s huấn luyện trên Hard Hat Workers ngay trên nền tảng (experiment
  `hardhat-teacher-yolo26s`, 25 epoch). Trên tập test: mAP50 0.947, precision 0.92, recall
  0.91.
- **Lửa, khói**: không điền ở đâu. Ảnh công trường, đường phố, văn phòng gần như không có
  lửa; và dạy "tia hàn không phải lửa" lại là điều mong muốn.

Script: [`scripts/build_safety_dataset.py`](../scripts/build_safety_dataset.py). Kết quả nằm ở
`storage/imports/detection/safety-unified/` (ảnh là hard-link, không tốn thêm dung lượng),
kèm `README.md` và `stats.json` đếm từng khung là người gán hay teacher gán.

### Lỗi của teacher đã gặp, và cách xử lý

Kiểm tra bằng mắt **trước khi** huấn luyện, và lần đầu đã sai:

1. **Mũ lưỡi trai bị gọi là nón bảo hộ.** Lần gộp đầu, teacher nón đổi 712 đầu trong FPI-Det
   thành `hardhat`. Xem 32 mẫu: chỉ ~10 là nón thật, còn lại là mũ lưỡi trai, mũ nồi, mũ len,
   cả đầu trần. Đây là đúng loại lỗi nguy hiểm nhất: mô hình sẽ học "đội mũ lưỡi trai là an
   toàn". Xếp theo độ tin cậy của teacher (10 mẫu mỗi dải):

   | Độ tin cậy | Nón thật |
   |---|---|
   | 0.50–0.70 | ~1/10 |
   | 0.70–0.85 | ~6/10 |
   | 0.85–0.90 | 10/10 |

   Quy tắc đang dùng: ≥ 0.85 → `hardhat`; 0.25–0.85 → **bỏ cả ảnh** (không đoán); thấp
   hơn → `no_hardhat`. Bỏ 1 331 ảnh FPI-Det (5.8 %), còn 38 đầu là `hardhat` (xem lại 16
   mẫu: 15 đúng, 1 mũ lưỡi trai trắng).
2. **Cột khói bị gọi là nón** trong ảnh D-Fire. Quy tắc: khung đầu do teacher vẽ chỉ được giữ
   khi tâm nằm ở nửa trên một khung người; `hardhat` cần ≥ 0.85. Đầu không đạt thì để
   **không gán nhãn**, không gán sang lớp khác.
3. **FPI-Det có cả ảnh công trường** (công nhân đội nón dùng điện thoại), nên không thể coi mọi
   đầu trong FPI-Det là `no_hardhat`.

Ngưỡng nào cũng có thể đổi bằng tham số; kết quả teacher được lưu ở
`storage/cache/safety-teachers/` nên gộp lại chỉ mất vài phút.

### Dataset sau khi gộp

63 820 ảnh, 0 ảnh hỏng, 59 ảnh trùng (bỏ khi tạo version). Chia theo split gốc của từng nguồn:
train 47 673, val 7 556, test 8 532.

| Nguồn | Lớp | Người gán | Teacher gán |
|---|---|---|---|
| D-Fire | fire / smoke | 14 692 / 11 865 | — |
| D-Fire | person / phone | — | 4 625 / 14 |
| D-Fire | hardhat / no_hardhat | — | 1 / 425 |
| Hard Hat Workers | hardhat / no_hardhat | 42 427 / 12 965 | — |
| Hard Hat Workers | person / phone | — | 56 959 / 268 |
| FPI-Det | phone | 9 711 | — |
| FPI-Det | hardhat / no_hardhat (khung người gán, lớp do teacher) | 38 / 27 435 | — |
| FPI-Det | person | — | 34 692 |
| Construction-PPE | person / hardhat / no_hardhat | 2 443 / 1 576 / 813 | — |
| Construction-PPE | phone | — | 5 |

## Huấn luyện

| | |
|---|---|
| Kiến trúc | YOLO26-s, khởi tạo từ COCO (10 triệu tham số) |
| Ảnh vào | 640 px |
| Batch / workers | 16 / 4 |
| Tối ưu | SGD lr 0.01, momentum 0.937, weight decay 0.0005, cosine, FP16 |
| Epoch | tối đa 50, dừng sớm nếu mAP50-95 val không tăng sau 12 epoch |
| Máy | RTX 4060 Laptop 8 GB; 9.9 phút mỗi epoch, tổng 8 giờ 14 phút |

Workers = 4 chứ không phải 8: với 8 worker, RAM của job lên ~10 GB và đẩy ứng dụng khác của
máy ra swap; 4 worker cho cùng tốc độ (5.4 bước/s, GPU 97 %). Ultralytics nhân đôi số worker
khi validate và mỗi worker giữ một bản sao danh sách nhãn, nên RAM tăng theo số worker.

## Dùng mô hình

Trong nền tảng: **Model Registry** → `safety-6cls-yolo26s` → xuất ONNX (đã thử, xem mục "Xuất
mô hình"). Kết quả đánh giá trên tập test nằm ở **Model Evaluation**.

Demo cảnh báo trên ảnh hoặc video ([`scripts/safety_demo.py`](../scripts/safety_demo.py)).
Ảnh hoặc video phải nằm trong `storage/` để container đọc được:

```bash
docker compose run --rm --no-deps -v ./scripts:/app/scripts:ro worker \
  python scripts/safety_demo.py \
  --weights storage/runs/82c1b333-cf44-4145-ae6c-2a7b992db6f5/best.pt \
  --source storage/<thư-mục-ảnh-hoặc-video> --out storage/artifacts/safety-demo \
  --imgsz 640     # 1280 cho camera bao quát cả công trường (mục "Cỡ ảnh vào")
```

Quy tắc cảnh báo:

| Cảnh báo | Điều kiện |
|---|---|
| `fire`, `smoke` | có khung lửa / khói |
| `no_hardhat` | có đầu không nón |
| `using_phone` | khung điện thoại nằm **trong một khung người**, hoặc cách tâm một cái đầu dưới 1.5 lần chiều cao đầu (đang nghe, đang nhìn) |

Với video, cảnh báo chỉ bật khi điều kiện giữ liên tục `--min-frames` khung (mặc định 15) để
một khung hình sai không gây báo động.

## Giới hạn

- **Người** và **điện thoại ngoài FPI-Det** phần lớn do teacher gán. Mô hình khó vượt teacher
  ở hai lớp này; mAP trên tập val gộp phần nào đo độ khớp với teacher. Con số trung thực là bảng
  đánh giá theo nguồn ở trên (chỉ so với khung người vẽ).
- Ảnh huấn luyện chủ yếu là công trường nước ngoài, ảnh web và camera Trung Quốc. **Nón lá,
  mũ vải, khăn trùm** ở công trường Việt Nam chưa có trong dữ liệu; cần ảnh tại chỗ.
- **Chưa thử trên camera công trường thật hay video thật.** Mọi con số ở trên đo trên ảnh của
  4 dataset công khai. Trước khi dùng, cần chạy thử vài giờ video của chính công trường đó và
  đếm báo nhầm / bỏ sót.
- **Camera bao quát** (đầu người dưới khoảng 30 px): ở 640 px bỏ sót nhiều đầu không nón
  (recall theo khung 0.59). Chạy ở 1280 px giúp được một phần (mục "Cỡ ảnh vào"); tốt hơn nữa
  là tinh chỉnh bằng ảnh camera thật ở cỡ đó.
- **Nón màu tối** (đen, xanh đậm) nhìn xa dễ bị gọi là "không nón". Gặp trong demo, chưa đo
  tần suất.
- Lửa: báo nhầm với hoàng hôn, đèn, phản chiếu, tia hàn vẫn có thể xảy ra (trên D-Fire test:
  0.5 % ảnh không cháy bị báo lửa). Đây là cảnh báo sớm bổ sung, **không thay đầu báo cháy**
  theo quy chuẩn.
- **Khói mỏng** nhạy với cỡ ảnh: cùng một cảnh, độ tin cậy 0.59 ở ảnh gốc nhưng dưới 0.35 khi
  thu nhỏ.
- Điện thoại rất nhỏ trong khung hình camera xa: ở 640 px dễ bỏ sót (trên FPI-Det sót 18 % ảnh
  có điện thoại). Có thể cắt vùng quanh từng người rồi mới tìm điện thoại.
- mAP val vẫn tăng nhẹ ở epoch 50 (+0.0005 mỗi epoch). Huấn luyện lâu hơn có thể còn tăng thêm
  một chút, nhưng chưa thử.
- Quy tắc "đang dùng điện thoại" chưa theo vết người; triển khai thật cần ByteTrack hoặc tương
  đương để mỗi người chỉ sinh một cảnh báo.
- Giấy phép: Ultralytics là AGPL-3.0. Hard Hat Workers không ghi giấy phép rõ (xem trang
  Roboflow trước khi dùng thương mại).

## Làm lại từ đầu

```bash
# 1. teacher nón: import storage/imports/detection/hardhat-yolo, version theo split có sẵn,
#    train YOLO26-s 25 epoch (giao diện hoặc API /api/training/start)
# 2. gộp và gán nhãn chéo (~28 phút lần đầu, vài phút khi đã có cache)
docker compose run --rm --no-deps -v ./scripts:/app/scripts:ro worker \
  python scripts/build_safety_dataset.py --hardhat-teacher storage/runs/<job-teacher>/best.pt
# 3. import storage/imports/detection/safety-unified, version theo split có sẵn, train YOLO26-s
# 4. đánh giá theo nguồn, chỉ so với khung người vẽ
docker compose run --rm --no-deps -v ./scripts:/app/scripts:ro worker \
  python scripts/eval_safety_by_source.py --weights storage/runs/<job>/best.pt
```
