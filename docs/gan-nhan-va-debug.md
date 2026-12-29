# Gán nhãn tự động, kiểm tra nhãn, huấn luyện detection, Model Debugger và Learning Lab

Tài liệu này hướng dẫn các phần được thêm sau bản phân loại ảnh ban đầu. Phần dataset,
huấn luyện phân loại, đánh giá và xuất mô hình vẫn nằm trong
[hướng dẫn sử dụng](huong-dan-su-dung.md).

## Mục lục

1. [Quy trình từ ảnh thô đến mô hình detection](#1-quy-trình-từ-ảnh-thô-đến-mô-hình-detection)
2. [Auto Labeling: chạy model để sinh nhãn](#2-auto-labeling-chạy-model-để-sinh-nhãn)
3. [Annotation QA: duyệt và sửa nhãn](#3-annotation-qa-duyệt-và-sửa-nhãn)
4. [Xuất dataset YOLO](#4-xuất-dataset-yolo)
5. [Huấn luyện detection](#5-huấn-luyện-detection)
6. [Model Debugger](#6-model-debugger)
7. [CNN Learning Lab](#7-cnn-learning-lab)
8. [Tải dataset từ Roboflow](#8-tải-dataset-từ-roboflow)
9. [Giấy phép của các model](#9-giấy-phép-của-các-model)
10. [Xử lý sự cố](#10-xử-lý-sự-cố)

---

## 1. Quy trình từ ảnh thô đến mô hình detection

```
Datasets            Auto Labeling          Annotation QA         Auto Labeling        Training
import thư mục  →   tạo dự án, chọn    →   xem từng ảnh,     →   Export as YOLO   →   Task = Object
ảnh (không cần      model, Start           sửa khung, Approve    dataset              detection
nhãn)               auto-labeling
```

Các bước cụ thể:

1. **Datasets → Import local directory**: trỏ tới thư mục ảnh nằm trong `storage/imports/`.
   Thư mục chỉ có ảnh được nhận là định dạng `images`, loại `unlabeled`.
2. **Auto Labeling → New label project**: đặt tên, chọn dataset, nhập các lớp (ví dụ
   `person, car`; có thể thêm sau).
3. Trong dự án, ở khung **Run a model**: chọn model, ánh xạ lớp của model sang lớp của dự
   án, bấm **Start auto-labeling**. Job chạy nền; bảng **Model runs** hiện tiến độ.
4. **Open review queue**: duyệt từng ảnh, sửa khung sai, bấm **Approve (Enter)**.
5. Quay lại dự án, khung **Export as YOLO dataset**: bấm **Export N images**. Một dataset
   mới xuất hiện ở trang Datasets, sẵn sàng để huấn luyện.
6. **Training**: chọn Task = **Object detection**, chọn dataset vừa xuất, bấm
   **Start training**.
7. Sau khi huấn luyện xong, model của bạn xuất hiện trong danh sách model của Auto Labeling
   (mục **Trained on this platform**) để gán nhãn thêm ảnh mới. Lặp lại vòng này để tăng
   dần chất lượng.

Dataset đã có nhãn (YOLO hoặc COCO) cũng tạo dự án được: nhãn cũ được nhập với trạng thái
`IMPORTED`, và chạy model lên đó là cách kiểm tra nhãn cũ (xem mục 3.5).

---

## 2. Auto Labeling: chạy model để sinh nhãn

### 2.1 Các model có sẵn

| Model | Loại | Dùng khi nào | Ghi chú |
|---|---|---|---|
| YOLO26 (n/s/m/l/x) | Lớp cố định (80 lớp COCO) | Lựa chọn đầu tiên cho người, xe, vật thông dụng | Nhanh; bản `n` chạy tốt trên GPU 6 GB |
| YOLO11 (n/s/m/l/x) | Lớp cố định (COCO) | Ý kiến thứ hai bên cạnh YOLO26 | |
| YOLOv8 (n/s/m/l/x) | Lớp cố định (COCO) | So với model đang chạy trên thiết bị nhúng | |
| RT-DETR (L/X) | Lớp cố định (COCO) | Cần độ chính xác cao hơn, chấp nhận chậm hơn | Kiến trúc transformer |
| Faster R-CNN | Lớp cố định (COCO) | Ý kiến thứ hai từ một họ model khác hẳn | Chậm hơn YOLO |
| Grounding DINO | Từ vựng mở | Lớp không có trong COCO: mô tả bằng chữ, ví dụ `hard hat` | Khoảng 1 giây mỗi ảnh |
| OWL-ViT / OWLv2 | Từ vựng mở | Như trên | Điểm tin cậy thấp theo thiết kế: đặt ngưỡng 0.1–0.2 |
| Trained on this platform | Lớp của bạn | Sau khi đã huấn luyện một model detection ở đây | Chỉ hiện khi đã có model |

Trọng số được tải về `storage/weights/` ở lần dùng đầu tiên (cần Internet lần đó). Model
nào thiếu thư viện Python sẽ hiện dòng "not available" kèm lý do, các model khác vẫn dùng
được.

### 2.2 Ánh xạ lớp

- **Model lớp cố định**: mỗi dòng là "lớp của model → lớp của dự án". Nhiều lớp của model
  có thể đổ về một lớp của dự án (ví dụ `car`, `truck`, `bus` → `vehicle`). Lớp của model
  không có dòng nào thì bị bỏ qua.
- **Model từ vựng mở**: cột trái là câu mô tả bằng tiếng Anh (prompt), cột phải là lớp của
  dự án. Prompt ngắn và cụ thể cho kết quả tốt hơn (`yellow hard hat` thay vì `safety`).
- Lớp dự án chưa có sẽ được tạo. Danh sách lớp chỉ được **thêm vào cuối**, không xoá và
  không đổi thứ tự, để chỉ số lớp không đổi nghĩa giữa các lần xuất.

### 2.3 Tham số

| Tham số | Ý nghĩa | Gợi ý |
|---|---|---|
| Confidence ≥ | Bỏ khung có điểm thấp hơn ngưỡng | 0.25 cho YOLO; thấp hơn nếu thà thừa còn hơn sót |
| NMS IoU | Gộp các khung chồng nhau của cùng một lớp | 0.5 |
| Batch size | Số ảnh mỗi lượt | 8 cho YOLO, 2 cho model từ vựng mở trên GPU 6 GB |
| Device | `auto` dùng GPU nếu có | |
| Images | `not yet reviewed`: bỏ qua ảnh đã duyệt; `all`; `without boxes` | Mặc định an toàn |
| Limit | Chỉ chạy N ảnh đầu | Thử trên 20–50 ảnh trước khi chạy cả bộ |

### 2.4 Chạy nhiều model trên cùng dự án

Chạy model thứ hai **không tạo khung trùng**. Khung của model mới trùng với khung đã có
(cùng lớp, IoU ≥ 0.6) được ghi nhận là "đồng thuận" trên khung cũ; chỉ khung mới thật sự
mới được thêm. Bảng **Model comparison** cho biết mỗi model đề xuất bao nhiêu khung, bao
nhiêu khung được model khác xác nhận, bao nhiêu đã được người duyệt chấp nhận hay loại.

Đồng thuận giữa các model là bằng chứng, không phải chứng minh: các model có thể sai giống
nhau. Dùng nó để quyết định xem ảnh nào trước.

### 2.5 Những điều hệ thống bảo đảm

- Khung mà người đã sửa, duyệt hoặc loại **không bao giờ bị model thay đổi**.
- Khung đã bị người loại (Reject hoặc Delete trên khung của model) **không được đề xuất
  lại** ở lần chạy sau.
- Ảnh đã Approve không bị chạy lại ở chế độ mặc định.
- Job có nút **Stop**; job dừng hoặc lỗi có nút **Resume**, tiếp tục từ ảnh chưa xử lý.
- Ảnh hỏng không làm dừng job: chúng được đếm ở cột failed, rê chuột để xem tên file.
- Một lúc chỉ một job dùng GPU (huấn luyện, đánh giá, gán nhãn xếp chung một hàng đợi).

### 2.6 Quyết định hàng loạt

Khung **Decide many boxes at once** duyệt hoặc loại nhiều khung của model theo bộ lọc:
model, lớp, khoảng điểm tin cậy. Ví dụ thường dùng: Reject mọi khung dưới 0.3 trước khi
duyệt tay; Approve mọi khung trên 0.9 của một lớp dễ. Thao tác chỉ đụng tới khung còn ở
trạng thái `AUTO_GENERATED` trên ảnh chưa duyệt, và mỗi khung đều được ghi vào lịch sử.
Duyệt một khung không có nghĩa là duyệt cả ảnh (ảnh có thể còn thiếu khung).

---

## 3. Annotation QA: duyệt và sửa nhãn

### 3.1 Màn hình

- **Trái**: hàng đợi ảnh với bộ lọc (trạng thái, gợi ý, lớp) và thứ tự. Thứ tự mặc định
  là "đáng xem nhất trước".
- **Giữa**: ảnh và các khung. Khung nét đứt là đề xuất của model chưa được quyết định;
  nét liền là đã có người xem.
- **Phải**: danh sách khung của ảnh (lớp, nguồn, model, điểm tin cậy), các gợi ý, và lịch
  sử thay đổi của ảnh.

### 3.2 Thao tác

| Việc | Cách làm |
|---|---|
| Vẽ khung mới | `N` rồi kéo chuột; chọn lớp trước bằng ô lớp hoặc phím `1`–`9` |
| Chọn, di chuyển khung | `V` rồi bấm vào khung, kéo để dời |
| Đổi kích thước | Kéo các ô vuông ở góc và cạnh của khung đang chọn |
| Đổi lớp | Chọn khung rồi bấm `1`–`9`, hoặc đổi ở danh sách bên phải |
| Xoá khung | `Delete` |
| Loại khung (giữ trong lịch sử) | `R` |
| Duyệt riêng một khung | `T` |
| Hoàn tác / làm lại | `Ctrl+Z` / `Ctrl+Shift+Z` |
| Phóng to, thu nhỏ | Lăn chuột; `F` để vừa khung nhìn |
| Kéo ảnh | Kéo nền, hoặc `Shift` + kéo |
| Ẩn / hiện khung | `H` |
| Lưu | `Ctrl+S` (tự lưu khi chuyển ảnh) |
| Ảnh trước / sau | `A` / `D` |
| **Duyệt ảnh và sang ảnh kế** | `Enter` |
| **Loại ảnh khỏi bộ dữ liệu** | `X` |

### 3.3 Trạng thái

Mỗi khung có một trạng thái:

| Trạng thái | Ý nghĩa |
|---|---|
| `IMPORTED` | Nhãn có sẵn trong dataset gốc, chưa ai kiểm tra |
| `AUTO_GENERATED` | Model đề xuất, chưa ai quyết định |
| `HUMAN_REVIEWED` | Người vẽ hoặc đã sửa |
| `APPROVED` | Người đã chấp nhận |
| `REJECTED` | Người đã loại; không được xuất, không được model đề xuất lại |

Mỗi ảnh có trạng thái riêng: `unreviewed`, `approved`, `rejected`.

**Approve một ảnh nghĩa là: các khung còn lại trên ảnh đúng và đủ.** Mọi khung chưa bị
loại chuyển thành `APPROVED`. Ảnh được duyệt mà không có khung nào là ảnh nền (không có
đối tượng) và vẫn được xuất, điều này có ích cho việc giảm báo động giả.

Xoá khung do người vẽ thì khung mất hẳn; xoá khung do model đề xuất thì khung chuyển thành
`REJECTED` để model không đề xuất lại.

### 3.4 Gợi ý nên xem ảnh nào trước

Sau khi model chạy, mỗi ảnh được gắn các cờ và một điểm ưu tiên:

| Cờ | Khi nào |
|---|---|
| `low confidence` | Có khung của model dưới ngưỡng tin cậy thấp (mặc định 0.5) |
| `model disagreement` | Các model đã chạy trên ảnh không tìm ra cùng các khung |
| `label not confirmed` | Nhãn có sẵn không được model tìm thấy (nhãn sai, hoặc model sót) |
| `possible missing label` | Model tìm thấy đối tượng mà nhãn có sẵn không có |
| `duplicate boxes` | Hai khung cùng lớp gần như trùng nhau |
| `class conflict` | Hai khung khác lớp phủ cùng một đối tượng |
| `invalid box` | Khung rỗng, quá nhỏ hoặc ngoài ảnh |
| `no boxes` | Model đã chạy và không tìm thấy gì |
| `rare class` | Ảnh chứa lớp có ít mẫu trong dự án |

Đây là **gợi ý chỗ nên nhìn, không phải kết luận nhãn sai**. Bấm vào tên cờ ở trang dự án
để mở hàng đợi chỉ gồm các ảnh có cờ đó. Duyệt theo thứ tự ưu tiên là cách dùng công sức
hiệu quả nhất khi không đủ thời gian xem hết (active learning ở mức đơn giản).

### 3.5 Kiểm tra một bộ nhãn có sẵn

1. Tạo dự án từ dataset YOLO hoặc COCO, giữ ô "Import the dataset's existing boxes".
2. Chạy một model mạnh với Images = `all`.
3. Mở hàng đợi với bộ lọc `label not confirmed` rồi `possible missing label`.
4. Sửa, duyệt, rồi xuất thành dataset mới. Dataset gốc không bị thay đổi.

### 3.6 Lịch sử thay đổi

Mọi thay đổi do người thực hiện (tạo, sửa, đổi lớp, xoá, duyệt, loại, duyệt ảnh) được ghi
vào nhật ký chỉ thêm, kèm giá trị trước và sau. Xem ở khung **Review history** của từng
ảnh, hoặc qua API `GET /api/labeling/projects/{id}/audit`. Bản này chưa có đăng nhập nên
người thực hiện luôn được ghi là `local-user`.

### 3.7 Hai người (hoặc hai tab) cùng sửa một ảnh

Nếu ảnh đã bị thay đổi ở nơi khác sau khi bạn mở nó (tab khác, người khác, hoặc model vừa
chạy xong), lần lưu của bạn bị từ chối với thông báo "This image was changed somewhere
else…" và nút **Reload image**. Không có gì bị ghi đè âm thầm; sau khi tải lại bạn thấy
trạng thái hiện tại và làm lại phần sửa của mình.

---

## 4. Xuất dataset YOLO

Ở trang dự án, khung **Export as YOLO dataset**:

- Chọn tỉ lệ Train / Val / Test (tổng bằng 1). Việc chia là ngẫu nhiên theo seed cố định
  nên lặp lại được.
- Mặc định chỉ xuất **ảnh đã Approve**. Ô "Also include images that have not been
  reviewed" đưa cả ảnh chưa duyệt vào cùng các khung chưa kiểm tra của chúng; chỉ nên dùng
  để thử nhanh.
- Ảnh bị loại và khung `REJECTED` không bao giờ được xuất.

Mỗi lần xuất tạo **một thư mục mới có số thứ tự**, `storage/label_exports/<dự án>/v1`,
`v2`, …; lần xuất trước không bị sửa. Cấu trúc:

```
v1/
├── data.yaml                 # đường dẫn, tên lớp theo đúng thứ tự của dự án
├── images/train|val|test/    # liên kết cứng tới ảnh gốc (không tốn thêm dung lượng)
└── labels/train|val|test/    # mỗi ảnh một file .txt: lớp cx cy w h (chuẩn hoá 0–1)
```

Thư mục này dùng thẳng được với Ultralytics (`yolo train data=.../data.yaml`) và các công
cụ đọc định dạng YOLO khác. Nút **Download ZIP** tải cả bộ về máy. Bản xuất cũng được
đăng ký thành một dataset trên trang Datasets với tên `<dự án>-labels-vN`.

Bản này chỉ xuất định dạng YOLO; COCO JSON và Pascal VOC chưa có.

---

## 5. Huấn luyện detection

Trang **Training**, chọn Task = **Object detection**.

| Mục | Ghi chú |
|---|---|
| Dataset | Phải ở định dạng YOLO. Dataset COCO: tạo dự án gán nhãn từ nó rồi xuất |
| Architecture | YOLO26, YOLO11, YOLOv8 n/s/m, RT-DETR-L. Để chạy trên Rockchip chọn YOLOv8n. Trên GPU 6 GB dùng bản `n` hoặc `s` |
| Image size | Bội số của 32; 640 là mặc định. Vật thể nhỏ cần 960 hoặc 1280 và batch nhỏ hơn |
| Pretrained weights | Nên bật: khởi đầu từ trọng số COCO |
| Best model by | `val mAP50-95` (mặc định) hoặc `val mAP50` |
| Batch size | 16 ở 640 px cho bản `n` trên 6 GB; giảm nếu hết bộ nhớ |

Việc huấn luyện do thư viện Ultralytics thực hiện; nền tảng lo phần hàng đợi, theo dõi,
dừng và chạy tiếp, lưu cấu hình, đánh giá và đăng ký model. Ngoài lật ngang, Ultralytics
tự áp dụng mosaic, co giãn và biến đổi màu.

Trang theo dõi job hiện box loss, class loss, mAP50, mAP50-95, precision, recall theo
epoch. Khi xong, một lượt đánh giá trên tập test (hoặc val nếu không có test) chạy tự
động. Trang **Model Evaluation** cho detection gồm: mAP50, mAP50-95, precision, recall,
bảng AP từng lớp, đường precision–recall, ma trận nhầm lẫn của detection (có cột
background), và thử trên ảnh tải lên với khung vẽ chồng.

Cách đọc nhanh:

- **mAP50** cao nhưng **mAP50-95** thấp: tìm đúng vật nhưng khung chưa khít. Xem lại độ
  khít của nhãn, tăng kích thước ảnh.
- **Recall** thấp ở một lớp: lớp đó ít mẫu hoặc vật quá nhỏ. Thêm dữ liệu cho lớp đó.
- Cột background của ma trận nhầm lẫn lớn: nhiều báo động giả. Thêm ảnh nền đã duyệt.

Xuất model: **Model Registry → Export**, định dạng ONNX hoặc `.pt`. ONNX được kiểm tra
bằng ONNX Runtime so với PyTorch trước khi báo thành công.

---

## 6. Model Debugger

Trang **Model Debugger** dành cho mô hình **phân loại**: các job đã huấn luyện ở đây, hoặc
các mạng pretrained ImageNet trong Model Zoo (ResNet, MobileNet, …). Mọi phân tích chạy
trên CPU nên không tranh GPU với job đang huấn luyện.

### 6.1 Architecture

Bảng từng lớp theo thứ tự thực thi: loại, kích thước vào và ra, số tham số, số phép
nhân-cộng (MACs), bộ nhớ activation. Các ô tổng phía trên cho biết kích thước trọng số ở
FP32 / FP16 / INT8, có ích khi ước lượng cho thiết bị nhúng. Bấm **Inspect** ở một lớp để
chuyển sang xem feature map của lớp đó.

Cần tìm gì: lớp nào chiếm phần lớn tham số (thường là lớp fully-connected đầu tiên), lớp
nào chiếm phần lớn phép tính (thường là các conv đầu ở độ phân giải cao).

### 6.2 Feature maps

Chọn một ảnh (từ tập val của job, hoặc tải lên) và một lớp. Kết quả: lưới các kênh, bản
đồ trung bình, histogram giá trị, trung bình từng kênh, số kênh im lặng (toàn 0 với ảnh
này), số NaN / Inf.

Cần tìm gì:

- Lớp đầu: các kênh giống bộ lọc cạnh và màu là bình thường.
- Nhiều kênh im lặng trên **nhiều ảnh khác nhau**: có thể là neuron chết (learning rate
  quá cao lúc đầu). Một ảnh đơn lẻ chưa nói lên điều gì.
- NaN / Inf khác 0: lỗi số học, xem lại learning rate và mixed precision.

### 6.3 Grad-CAM / saliency

Ba phương pháp: Grad-CAM, Grad-CAM++, saliency (gradient theo điểm ảnh). Chọn lớp cần
giải thích (mặc định là lớp được dự đoán) và tầng feature map (mặc định là conv cuối).

Cách dùng để tìm lỗi: lấy một ảnh model đoán sai, xem bản đồ nhiệt cho **lớp đoán sai**
rồi cho **lớp đúng**. Nếu vùng nóng nằm trên nền, chữ in, viền ảnh thay vì trên vật thể,
model đang dựa vào dấu hiệu không liên quan, thường do dữ liệu (mỗi lớp chụp ở một nền
riêng).

Để kiểm tra model có dựa vào một dấu hiệu cụ thể không (logo, watermark, dấu ở góc ảnh),
đặt **Explain class** là **lớp bạn nghi ngờ**, không để mặc định. Với ảnh model đoán đúng,
bản đồ của lớp được dự đoán chỉ cho thấy bằng chứng của đáp án đúng.

**Độ phân giải của bản đồ.** Grad-CAM ở conv cuối có ít ô. ResNet18 ở 160 px chỉ có 5×5 ô,
mỗi ô phủ 32×32 điểm ảnh. Bản đồ cỡ đó cho biết *vùng nào* quan trọng nhưng không khoanh
được dấu hiệu nhỏ hơn một ô. Khi lưới từ 7×7 trở xuống, Debugger ghi rõ mỗi ô phủ bao
nhiêu điểm ảnh và đề xuất tầng sâu nhất có lưới mịn gấp đôi. Với ResNet đó là
`layer3.1.relu`, đầu ra khối cuối của `layer3`. Bấm **Use …** để chuyển sang tầng ấy, hoặc
dùng saliency. Tầng sớm hơn cho bản đồ mịn hơn nhưng kém đặc trưng lớp hơn, nên nên so cả
hai. Đây là kết quả đo được, xem [bao-cao-test.md](bao-cao-test.md) mục 8:

| Model có shortcut, 120 ảnh bẫy | Số ảnh có đỉnh nhiệt nằm trên dấu hiệu |
|---|---|
| Conv cuối, 5×5 | 0 |
| `layer3.1.relu`, 10×10 | 83 |
| Saliency | 54 |

Bản đồ nhiệt cho thấy điểm số của lớp nhạy với vùng nào **trên ảnh này**. Nó là bằng chứng
về hành vi của model, không chứng minh model đã học khái niệm gì.

### 6.4 Gradients

Bấm **Run forward + backward on a batch of 32**: một lượt tiến và lùi trên batch thật từ
dataset của job, ở chế độ huấn luyện, không cập nhật gì. Kết quả: loss, chuẩn gradient
toàn cục, chuẩn gradient và tỉ lệ gradient / trọng số của từng lớp, tỉ lệ đơn vị không
hoạt động sau mỗi hàm kích hoạt.

Cần tìm gì:

- Đường cong tụt mạnh về phía lớp đầu: gradient tiêu biến.
- Đỉnh nhọn hoặc giá trị rất lớn: gradient bùng nổ.
- Tỉ lệ gradient / trọng số khoảng 1e-3 ở mỗi bước là vùng thường gặp; nhỏ hơn nhiều bậc
  nghĩa là lớp đó gần như không học.
- Khoảng một nửa đầu ra ReLU bằng 0 là bình thường; đơn vị không bao giờ kích hoạt trên cả
  batch mới đáng xem.

Bấm **Another batch** để kiểm tra kết luận có lặp lại trên batch khác không.

### 6.5 Training diagnostics

Đọc đường cong huấn luyện của một job và nêu các dấu hiệu: overfitting, khoảng cách
train–val lớn, chưa hội tụ, không học được (gần mức đoán mò), validation loss dao động,
loss tăng ngay từ đầu (learning rate cao), learning rate quá nhỏ, gradient đột biến hoặc
gần 0, mất cân bằng lớp, chững lại dưới 90%. Mỗi mục ghi **con số nó dựa vào** và các
bước nên thử. Cũng có nút **Diagnose** ở trang chi tiết job.

Đây là các quy tắc kinh nghiệm tính từ đường cong. Chúng chỉ ra chỗ đáng kiểm tra; chúng
**không xác lập nguyên nhân**. Ví dụ "khoảng cách train–val lớn" có thể là overfitting,
cũng có thể là tập val khác nguồn với tập train.

Quy tắc overfitting (validation loss cao hơn mức thấp nhất 8%) và quy tắc dao động (tăng
hơn 20% giữa hai epoch) còn đòi mức tăng tuyệt đối trên 0.02. Khi loss gần 0, mức tăng
tương đối không có ý nghĩa. Ví dụ, loss 0.018 → 0.022 (+22%) trên 900 ảnh val chỉ ứng với
một hai ảnh bị đoán sai một cách tự tin.

Job phân loại huấn luyện từ bản này trở đi ghi thêm chuẩn gradient trung bình và lớn nhất
mỗi epoch (đồ thị ở trang job). Với FP16, những bước bị GradScaler bỏ qua do tràn số được
đếm riêng thay vì tính vào chuẩn.

### 6.6 Dữ liệu có đáp án để thử Debugger

[`scripts/make_debugger_datasets.py`](../scripts/make_debugger_datasets.py) dựng các bộ
dữ liệu phân loại mà ta biết trước Debugger *phải* thấy gì. Nếu Debugger không thấy, hoặc
model không học như dự định, hoặc Debugger sai. Ảnh không đổi được hard-link từ nguồn nên
gần như không tốn chỗ.

| Bộ | Dựng thế nào | Debugger phải thấy |
|---|---|---|
| `imagenette` | 10 lớp dễ của ImageNet, giữ nguyên | không có cảnh báo (mốc so sánh) |
| `imagenette-noisy50` | 50% nhãn train sai (nhãn nhiễu chính thức của Imagenette), val sạch | overfitting |
| `imagenette-shortcut` | ô vuông tím (15% cạnh ngắn) ở góc dưới phải của **mọi ảnh train** lớp `garbage_truck`. Tập test đóng ô này lên **ảnh các lớp khác** (ảnh bẫy). Tập val sạch | ảnh bẫy bị đoán là `garbage_truck`, và Grad-CAM của lớp đó sáng ở ô tím |
| `hardhat-crops` | ảnh cắt đầu người có / không đội nón từ Hard Hat Workers, tỉ lệ 6 : 1 | mất cân bằng lớp |

Có thêm một job thứ năm: dùng `imagenette` với SGD lr = 1.0 và không có trọng số
pretrained. Debugger phải báo "không học được" và gradient đột biến.

```bash
mkdir -p storage/downloads/imagenette && cd storage/downloads/imagenette
curl -LO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz && tar xzf imagenette2-160.tgz
cd ../../..
docker compose run --rm --no-deps -v ./scripts:/app/scripts:ro worker \
  python scripts/make_debugger_datasets.py \
  --imagenette storage/downloads/imagenette/imagenette2-160 \
  --hardhat storage/imports/detection/hardhat-yolo \
  --out storage/imports/classification
```

`--hardhat` trỏ tới dataset `hardhat-yolo`, xem
[giai-phap-detection.md](giai-phap-detection.md). Bỏ tham số này thì script chỉ dựng ba bộ
Imagenette. Sau đó vào **Datasets → Import** từng thư mục `/app/storage/imports/classification/<bộ>`.
Huấn luyện ResNet18 pretrained với AdamW, lr 3e-4, cosine; vài epoch là đủ. Riêng
`imagenette-noisy50` dùng lr 1e-3, weight decay 0 và 20 epoch để model kịp thuộc lòng
nhãn sai. Kết quả từng job ở [bao-cao-test.md](bao-cao-test.md) mục 8.

Imagenette ([fastai/imagenette](https://github.com/fastai/imagenette)) theo giấy phép
Apache-2.0. Ảnh của nó lấy từ ImageNet, nên chỉ dùng cho nghiên cứu phi thương mại.

---

## 7. CNN Learning Lab

Trang **CNN Learning Lab** có 20 bài bằng tiếng Việt. Mỗi bài gồm phần giải thích ngắn,
các điểm cần nhớ, câu hỏi kiểm tra nhanh, và (với 14 bài) một thí nghiệm tương tác.

| Bài | Thí nghiệm |
|---|---|
| 1. Mạng nơ-ron cơ bản | Mạng 2 tầng nhỏ nhất: xem từng giá trị khi tiến và lùi |
| 2. CNN cơ bản | Kích thước ra và vùng nhìn (receptive field) của chồng tầng |
| 3. Phép tích chập | Convolution Playground: sửa kernel, tải ảnh của bạn, xem feature map |
| 4. Padding và stride | Như trên, cộng máy tính kích thước ra |
| 5. Pooling | Max / average pooling trên lưới số |
| 6. Hàm kích hoạt | Đồ thị hàm và đạo hàm của ReLU, LeakyReLU, sigmoid, tanh, GELU, SiLU |
| 7. Batch Normalization | Chuẩn hoá một phân bố, so chế độ train và eval |
| 8. Kết nối tắt (residual) | Không có thí nghiệm |
| 9. Backpropagation | Từng bước chain rule trên mạng nhỏ |
| 10. Gradient descent | Đi xuống trên mặt loss 2 chiều với learning rate tuỳ chọn |
| 11. Hàm mất mát | Cross-entropy, focal loss theo xác suất của lớp đúng |
| 12. Optimizer | SGD, momentum, Adam trên cùng một mặt loss |
| 13. Overfitting | **Huấn luyện thật** một CNN nhỏ trên bộ chữ số 8×8 |
| 14. Transfer learning | Không có thí nghiệm (làm trên trang Training) |
| 15. Object detection | Kéo hai khung để xem IoU thay đổi |
| 16. Image segmentation | Không có thí nghiệm |
| 17. Lượng tử hoá | Lượng tử một phân bố trọng số về N bit, xem sai số |
| 18–20. ONNX, TensorRT, AI nhúng | Chỉ có lý thuyết; phần ONNX thực hành ở Model Registry |

**Overfitting Playground** là thí nghiệm duy nhất chạy trên máy chủ: nó huấn luyện thật
(vài giây trên CPU) với số ảnh train, độ rộng, độ sâu, dropout, weight decay và tỉ lệ nhãn
nhiễu do bạn chọn, rồi vẽ đường train và validation. Thử: 30 ảnh so với 800 ảnh; thêm
nhãn nhiễu 30%; thêm dropout.

Tiến độ (bài đã đọc, điểm kiểm tra cao nhất, nhật ký thí nghiệm bấm "Lưu vào nhật ký thí
nghiệm") được lưu trên máy chủ. Trang mục lục có nút đặt lại tiến độ.

Gợi ý lộ trình: bài 1 → 3 → 4 → 5 → 6 → 9 → 10 → 12 → 11 → 7 → 8 → 13 → 14, rồi huấn luyện
một model trên trang Training và mở nó trong Model Debugger; sau đó 15 → 17 → 18 → 19 → 20.

---

## 8. Tải dataset từ Roboflow

```bash
# xem dataset có gì (lớp, số ảnh, phiên bản, giấy phép), không tải
.venv/bin/python scripts/fetch_roboflow.py WORKSPACE/PROJECT --info

# tải phiên bản mới nhất ở định dạng YOLO vào storage/imports/<tên>
.venv/bin/python scripts/fetch_roboflow.py WORKSPACE/PROJECT --name ten-thu-muc
```

`WORKSPACE/PROJECT` là phần đuôi địa chỉ trang dataset, ví dụ với
`https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5` thì truyền
`roboflow-universe-projects/hard-hats-fhbh5` (dán cả địa chỉ cũng được).

Khoá API đọc từ dòng `ROBOFLOW_API_KEY=...` trong file `.env` ở thư mục dự án (file này
không vào git và không vào Docker image). Cần **Private API Key** lấy ở Roboflow →
Settings → API Keys. Khoá bắt đầu bằng `rf_` là *Publishable Key* dành cho suy luận trên
trình duyệt và bị API tải dataset từ chối (lỗi 401).

Sau khi tải: **Datasets → Import local directory**, trỏ tới thư mục vừa tạo. File
`SOURCE.txt` trong thư mục ghi nguồn, phiên bản và giấy phép do chủ dataset khai. Đọc
giấy phép trên trang dataset trước khi dùng cho sản phẩm.

---

## 9. Giấy phép của các model

| Thành phần | Giấy phép | Hệ quả |
|---|---|---|
| Ultralytics (YOLOv8, YOLO11, YOLO26, RT-DETR; cả mã huấn luyện và trọng số COCO) | AGPL-3.0 | Dùng nội bộ và nghiên cứu được. Đưa vào sản phẩm đóng mã hoặc dịch vụ cho bên ngoài cần mua Enterprise License của Ultralytics, hoặc mở mã theo AGPL |
| Model detection huấn luyện ở đây | Trọng số là của bạn, nhưng được tạo và chạy bằng mã AGPL | Như trên khi triển khai bằng Ultralytics |
| Faster R-CNN (torchvision) | BSD-3-Clause | Tự do; trọng số huấn luyện trên COCO |
| Grounding DINO, OWL-ViT / OWLv2 | Apache-2.0 | Tự do |
| Dataset COCO (nguồn của các trọng số trên) | Chú thích CC BY 4.0; ảnh theo điều khoản Flickr | Thường được chấp nhận cho trọng số huấn luyện sẵn |

Giao diện hiện giấy phép ngay dưới ô chọn model. Nếu cần tránh AGPL trong sản phẩm, dùng
YOLO chỉ để **gán nhãn** (nhãn do bạn duyệt không mang giấy phép của model), rồi huấn
luyện model triển khai bằng thư viện có giấy phép phù hợp. Phần này không phải tư vấn
pháp lý.

---

## 10. Xử lý sự cố

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| Model hiện "not available" | Thiếu thư viện: `pip install -r ai_providers/requirements.txt` trong `.venv` |
| Job gán nhãn lỗi "the model has no class named …" | Lớp nguồn trong ánh xạ không tồn tại ở model. Chọn lại từ danh sách gợi ý |
| Job đứng ở `queued` | Một job khác đang dùng GPU; xem Training Monitor |
| Lần chạy đầu của một model rất lâu | Đang tải trọng số (Grounding DINO khoảng 700 MB). Lần sau dùng bản đã lưu |
| Hết bộ nhớ GPU khi gán nhãn | Giảm Batch size; dùng checkpoint nhỏ hơn; chọn Device = cpu |
| Model từ vựng mở không ra khung nào | Hạ Confidence (OWL: 0.1); viết prompt cụ thể hơn, bằng tiếng Anh |
| Lưu bị từ chối "changed somewhere else" | Ảnh đã được sửa ở tab khác hoặc model vừa chạy. Bấm Reload image |
| Export báo "no approved images" | Chưa duyệt ảnh nào. Duyệt ở Annotation QA, hoặc tích ô gồm cả ảnh chưa duyệt |
| Training detection báo dataset không phải YOLO | Tạo dự án gán nhãn từ dataset đó (giữ nhãn cũ), duyệt, rồi Export |
| Debugger không thấy job detection | Debugger hiện chỉ hỗ trợ mô hình phân loại |
| `fetch_roboflow.py` báo 401 | Khoá sai loại hoặc đã thu hồi; cần Private API Key (mục 8) |
