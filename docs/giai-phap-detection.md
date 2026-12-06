# Giải pháp cho 4 bài toán detection và dataset đã tải

Ngày khảo sát: 2026-12-05. Bốn bài toán:

1. Phát hiện chữ in và lỗi in trên bao bì
2. Phát hiện người không đội nón bảo hộ trong công trình
3. Phát hiện lửa, khói
4. Phát hiện người đang dùng điện thoại

Ba bài toán sau là object detection thuần và đã có dataset công khai đủ lớn để huấn luyện
ngay. Bài toán lỗi in thì khác: không có dataset công khai nào về lỗi in, và detection
một mình không giải được; cần một chuỗi nhiều bước (mục 1).

## Dataset đã tải về

Tất cả nằm trong `storage/imports/detection/` (7.9 GB), đã ở định dạng YOLO
(`images/`, `labels/`, `data.yaml`) và đã được kiểm tra bằng cách vẽ khung lên ảnh mẫu
(`storage/screens/detection-samples.jpg`).

| Bài toán | Thư mục | Ảnh | Lớp (số khung) | Nguồn | Giấy phép |
|---|---|---|---|---|---|
| Lửa, khói | `dfire_yolo` | 21 527 (15 499 / 1 722 / 4 306), trong đó 9 838 ảnh không có lửa khói | smoke (11 865), fire (14 692) | D-Fire, bản sao trên Hugging Face `Stevebirth/fire-ulm-dfire` | CC0 theo nguồn gốc; quyền của từng ảnh bên thứ ba không được bảo đảm |
| Nón bảo hộ | `hardhat-yolo` | 19 745 (13 782 / 3 962 / 2 001) | hardhat (42 427), no-hardhat (12 965) | Hard Hat Workers của Roboflow Universe, qua `keremberke/hard-hat-detection` | Thẻ dataset không ghi; cần xem trang Roboflow trước khi dùng thương mại |
| Nón bảo hộ (bổ sung) | `construction-ppe` | 1 000 (800 / 200) | 12 lớp: helmet, no_helmet, vest, no_vest, Person, gloves, boots, goggles, forklift, … | Ultralytics Construction-PPE | CC BY 4.0 |
| Dùng điện thoại | `fpi-det` | 22 879 (18 800 / 1 730 / 2 349) | phone (10 255), head (29 279) | FPI-Det, github.com/KvCgRv/FPI-Det | MIT |
| Chữ in trên bao bì | `expdate-yolo` | 13 625 (train 12 960 = 1 102 ảnh thật + 11 858 ảnh tổng hợp; val 665 ảnh thật) | date (18 651), due (6 751), code (6 288), prod (2 322) | ExpirationDate (Seker & Ahn 2022), `dimun/ExpirationDate` | AFL-3.0 |

Ghi chú:

- `expdate-yolo/transcriptions.jsonl` có 18 651 dòng nội dung chữ của các khung ngày,
  dùng để huấn luyện hoặc đánh giá OCR.
- `fpi-det` có 62 ảnh trùng nội dung (bộ quét của nền tảng phát hiện).
- `hardhat-workers` (COCO gốc), `Products-Real`, `Products-Synth` là bản giải nén gốc;
  các thư mục `-yolo` hard-link tới ảnh của chúng nên không tốn thêm dung lượng.
- `cellphone-mini` chỉ có 58 ảnh, không đáng dùng.
- File nén gốc ở `storage/downloads/` (7.6 GB); xoá được khi không cần tải lại.

Tải và chuẩn bị lại từ đầu:

```bash
scripts/fetch_detection_datasets.sh                       # tải và giải nén vào storage/imports/detection
.venv/bin/python scripts/prepare_detection_datasets.py    # chuyển về YOLO + data.yaml
```

Nền tảng nhận cả 5 bộ khi import (**Datasets → Import local directory**, đường dẫn
`…/storage/imports/detection/<tên>`): xem ảnh kèm khung, thống kê, kiểm tra hỏng và trùng.
Nền tảng **chưa huấn luyện được detection** (xem mục "Huấn luyện").

## 1. Chữ in và lỗi in trên bao bì

### Vì sao không chỉ là detection

"Lỗi in" gồm nhiều loại: thiếu hẳn dòng in, thiếu ký tự, mờ, nhoè, lệch vị trí, in sai nội
dung (sai ngày, sai lô). Một detector chỉ trả lời "có vùng chữ ở đâu"; nó không biết chữ
đúng hay sai, và không có dataset công khai nào gán nhãn lỗi in để dạy nó. Vì vậy nên làm
theo chuỗi 4 bước:

| Bước | Việc | Công cụ đề nghị | Dữ liệu |
|---|---|---|---|
| 1. Định vị | Tìm vùng in (ngày, hạn dùng, mã lô) | Detector nhỏ (YOLO n/s) | `expdate-yolo` để khởi động, rồi tinh chỉnh bằng ảnh dây chuyền thật |
| 2. Có in hay không | Không tìm thấy vùng in ở vị trí quy định → lỗi "thiếu in" | Luật trên kết quả bước 1 | Không cần thêm |
| 3. Đọc và đối chiếu | OCR vùng in, so với chuỗi mong đợi của lô đang chạy (ngày, mã lô từ hệ thống sản xuất) | PaddleOCR hoặc mô hình nhận dạng tinh chỉnh cho font in phun chấm | `transcriptions.jsonl` + ảnh thật |
| 4. Chất lượng nét in | Nhoè, mờ, đứt nét, lệch | So với mẫu chuẩn sau khi căn chỉnh, hoặc anomaly detection chỉ học từ ảnh tốt (PatchCore, EfficientAD trong thư viện anomalib) | Vài trăm ảnh **tốt** từ dây chuyền |

Bước 3 bắt được in sai nội dung và thiếu ký tự; bước 4 bắt được lỗi mà OCR vẫn đọc ra
đúng nhưng mắt người thấy xấu. Hai bước bổ sung cho nhau.

### Điều cần biết

- **Dataset đã tải chỉ phục vụ bước 1 và 3.** Ảnh là sản phẩm chụp tay ở cửa hàng, không
  phải ảnh camera dây chuyền. Mô hình huấn luyện trên đó cần tinh chỉnh bằng ảnh thật.
- **Dữ liệu lỗi phải tự tạo.** Hai cách: thu ảnh sản phẩm bị loại trên dây chuyền; và sinh
  lỗi nhân tạo trên ảnh tốt (xoá ký tự, làm mờ, bôi nhoè, dịch vị trí). Cách sau cho nhãn
  chính xác và số lượng tuỳ ý, nhưng chỉ dùng để huấn luyện và thử ban đầu; đánh giá cuối
  phải bằng lỗi thật.
- **Phần cứng quyết định phần lớn kết quả**: camera cố định, đèn ổn định (bề mặt bóng gây
  loá), cảm biến kích chụp theo sản phẩm. Khi vị trí in cố định thì bước 1 có thể thay bằng
  một vùng cắt cố định.
- Cần chốt trước với bên vận hành: lỗi nào phải loại, tỉ lệ loại nhầm chấp nhận được,
  tốc độ dây chuyền (quyết định thời gian xử lý mỗi ảnh).

## 2. Không đội nón bảo hộ trong công trình

- **Cách làm**: detector hai lớp trên vùng đầu: `hardhat` (đầu có nón) và `no-hardhat`
  (đầu trần). Cảnh báo khi một `no-hardhat` tồn tại liên tục vài giây trong vùng quy định,
  không cảnh báo theo từng khung hình.
- **Dữ liệu**: `hardhat-yolo` (19 745 ảnh) là chính. `construction-ppe` thêm lớp `Person`,
  `vest`, `no_vest` nếu sau này cần kiểm cả áo phản quang.
- **Mô hình**: YOLO cỡ s ở 640 px là điểm khởi đầu hợp lý. Camera công trường thường ở xa,
  đầu người chỉ vài chục pixel: khi đó tăng độ phân giải vào (960–1280) hoặc cắt ảnh thành
  ô, vì đây là yếu tố ảnh hưởng nhiều hơn việc chọn kiến trúc.
- **Rủi ro**:
  - Dataset phần lớn là ảnh công trường nước ngoài và ảnh web. Nón lá, mũ vải, mũ lưỡi
    trai, khăn trùm ở công trường Việt Nam rất có thể bị nhầm; cần thêm ảnh tại chỗ.
  - Người ở khu vực không bắt buộc đội nón (văn phòng, cổng) → dùng vùng quan tâm.
  - Cần theo vết (ByteTrack hoặc tương đương) để một người chỉ sinh một cảnh báo.

## 3. Lửa, khói

- **Cách làm**: detector hai lớp `smoke`, `fire` trên D-Fire. Gần một nửa bộ dữ liệu là
  ảnh âm (không có lửa khói), có ích cho việc giảm báo nhầm.
- **Rủi ro chính là báo nhầm**, không phải bỏ sót: đèn, hoàng hôn, đèn xe, phản chiếu,
  sương, hơi nước, bụi, và ở công trình là tia lửa hàn cắt. Cách giảm:
  - Xác nhận theo thời gian: chỉ báo khi phát hiện ổn định trong N khung và vùng có xu
    hướng lớn dần.
  - Thêm ảnh âm lấy từ chính camera sẽ lắp (cả ngày lẫn đêm) vào tập huấn luyện.
  - Ngưỡng riêng cho từng lớp: khói khó hơn lửa và thường xuất hiện trước.
- Đây là hệ cảnh báo sớm bổ sung, **không thay được đầu báo khói, báo cháy** theo quy
  chuẩn phòng cháy.

## 4. Đang dùng điện thoại

- **Cách làm**: detector hai lớp `phone`, `head` trên FPI-Det (góc nhìn camera giám sát,
  đúng với nhu cầu). Quy tắc "đang dùng": có khung `phone` gắn với một người, ví dụ nằm
  gần hoặc chồng lên khung `head` (đang nghe) hoặc ở tầm tay trước ngực (đang bấm), và kéo
  dài vài giây. FPI-Det còn kèm nhãn phân loại "dùng / không dùng" để đánh giá quy tắc này.
- **Rủi ro**:
  - Điện thoại rất nhỏ trong khung hình và hay bị tay che → cần độ phân giải vào cao, hoặc
    phát hiện người trước rồi cắt vùng người để tìm điện thoại.
  - Cầm điện thoại nhưng không dùng, hoặc cầm vật giống điện thoại (bộ đàm, máy đo) → cần
    điều kiện thời gian và ảnh âm tại chỗ.
  - Phương án bổ sung khi không thấy rõ điện thoại: ước lượng tư thế (cổ tay sát tai, cúi
    nhìn tay). Chưa có dữ liệu cho hướng này trong bộ đã tải.

## Chọn mô hình và triển khai

- **Một mô hình hay nhiều mô hình?** Mỗi dataset chỉ gán nhãn lớp của riêng nó (ảnh trong
  D-Fire không gán nhãn nón, ảnh nón không gán nhãn lửa). Gộp thẳng lại để huấn luyện một
  mô hình sẽ dạy nó rằng "ảnh công trường không có lửa" kể cả khi có. Vì vậy đề nghị
  **mỗi bài toán một mô hình nhỏ**. Nếu sau này cần một mô hình duy nhất, dùng từng mô
  hình gán nhãn chéo cho dataset của bài toán khác rồi mới gộp.
- **Kiến trúc**: họ YOLO của Ultralytics (YOLO11 / YOLO26, cỡ n hoặc s) là lựa chọn thực
  dụng nhất: huấn luyện nhanh, xuất ONNX / TensorRT sẵn. Theo số liệu Ultralytics công bố
  cho Jetson Orin Nano Super với TensorRT FP16 ở 640 px: YOLO26n 4.6 ms, YOLO26s 7.2 ms
  mỗi ảnh (chỉ tính suy luận; cần đo lại trên đường ống thật). Với RTX 2060 6 GB, cỡ n và
  s huấn luyện được ở 640 px.
- **Giấy phép**: Ultralytics YOLO theo AGPL-3.0; sản phẩm thương mại đóng mã cần mua giấy
  phép doanh nghiệp. Lựa chọn giấy phép thoáng hơn để cân nhắc: RT-DETR, D-FINE, YOLOX
  (Apache-2.0 theo kho mã gốc của chúng — cần kiểm tra lại trước khi quyết định).
- **Dữ liệu tại chỗ là bắt buộc** cho cả bốn bài toán. Dataset công khai cho một mô hình
  khởi đầu; chất lượng khi chạy thật phụ thuộc vào vài trăm đến vài nghìn ảnh từ chính
  camera sẽ dùng, gồm cả ảnh âm.
- **Đánh giá**: ngoài mAP, đo theo sự kiện trên video thật: số cảnh báo nhầm mỗi giờ và tỉ
  lệ bỏ sót sự kiện. Đó là con số người vận hành quan tâm.

## Huấn luyện

Nền tảng này chưa có `DetectionTrainer`. Hai cách đi tiếp:

1. **Thêm huấn luyện detection vào nền tảng** (mục 2 trong lộ trình): `DetectionTrainer`
   bọc Ultralytics, mAP50 / mAP50-95, hiển thị khung dự đoán, xuất ONNX. Sau đó cả bốn bộ
   dữ liệu huấn luyện và theo dõi được qua giao diện như phân loại.
2. **Huấn luyện ngay bằng dòng lệnh** (cần `pip install ultralytics`):
   ```bash
   yolo detect train data=storage/imports/detection/dfire_yolo/data.yaml model=yolo11s.pt imgsz=640 epochs=50 batch=16
   yolo detect train data=storage/imports/detection/hardhat-yolo/data.yaml model=yolo11s.pt imgsz=640 epochs=50 batch=16
   yolo detect train data=storage/imports/detection/fpi-det/data.yaml model=yolo11s.pt imgsz=960 epochs=50 batch=8
   yolo detect train data=storage/imports/detection/expdate-yolo/data.yaml model=yolo11s.pt imgsz=960 epochs=50 batch=8
   ```
   Các lệnh này chưa được chạy thử trong phiên làm việc này.

## Nguồn

- D-Fire: https://github.com/gaiasd/DFireDataset · bản đã tải: https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire
- Hard Hat Workers: https://huggingface.co/datasets/keremberke/hard-hat-detection · https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5
- Construction-PPE: https://docs.ultralytics.com/datasets/detect/construction-ppe
- FPI-Det: https://github.com/KvCgRv/FPI-Det · https://arxiv.org/abs/2509.09111
- ExpirationDate: https://huggingface.co/datasets/dimun/ExpirationDate
- Food Packaging OCR Dataset (chưa tải): https://data.mendeley.com/datasets/3cpx2fmn3r
- Kiểm tra in trên chai thuỷ tinh bằng ảnh mẫu và căn chỉnh: https://arxiv.org/html/2409.20132v1
- Phát hiện lỗi trên nhãn khắc laser (detection + OCR + anomaly): https://arxiv.org/html/2503.03395v1
- OCR mã lô và hạn dùng: https://blog.roboflow.com/ocr-lot-code-and-expiry-date-verification/
- Ultralytics trên Jetson: https://docs.ultralytics.com/guides/nvidia-jetson
