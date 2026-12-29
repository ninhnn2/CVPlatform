# Hướng dẫn sử dụng CNN Training Platform

Tài liệu này dành cho người dùng nền tảng qua giao diện web: đưa dataset vào, huấn luyện
mô hình phân loại ảnh, theo dõi, đánh giá, so sánh và xuất mô hình. Cài đặt và triển khai
xem [cai-dat.md](cai-dat.md).

Mở trình duyệt tại `http://localhost:8000` (chạy trực tiếp) hoặc `http://localhost:8080`
(chạy bằng Docker Compose).

## Mục lục

1. [Tổng quan giao diện](#1-tổng-quan-giao-diện)
2. [Quy trình nhanh trong 5 phút](#2-quy-trình-nhanh-trong-5-phút)
3. [Dataset](#3-dataset)
4. [Model Zoo](#4-model-zoo)
5. [Tạo thí nghiệm huấn luyện](#5-tạo-thí-nghiệm-huấn-luyện)
6. [Theo dõi huấn luyện](#6-theo-dõi-huấn-luyện)
7. [Lịch sử và so sánh thí nghiệm](#7-lịch-sử-và-so-sánh-thí-nghiệm)
8. [Đánh giá mô hình](#8-đánh-giá-mô-hình)
9. [Model Registry và xuất mô hình](#9-model-registry-và-xuất-mô-hình)
10. [Dùng mô hình đã xuất](#10-dùng-mô-hình-đã-xuất)
11. [Settings](#11-settings)
12. [Xử lý sự cố](#12-xử-lý-sự-cố)

---

## 1. Tổng quan giao diện

Thanh bên trái có 9 mục:

| Mục | Dùng để |
|---|---|
| Dashboard | Số dataset, mô hình, thí nghiệm; job đang chạy / xong / lỗi; GPU, CPU, RAM, ổ đĩa; hoạt động gần đây |
| Datasets | Tải lên, import, kiểm tra, tạo phiên bản (chia train/val/test), xem ảnh |
| Model Zoo | Danh sách kiến trúc CNN; số tham số, FLOPs, bảng lớp |
| New Experiment | Cấu hình và khởi chạy một lần huấn luyện |
| Training Monitor | Job đang chạy và vừa xong; mở một job để xem đồ thị và log trực tiếp |
| Experiments | Toàn bộ lịch sử; chọn nhiều thí nghiệm để so sánh |
| Evaluation | Độ đo, ma trận nhầm lẫn, ROC, PR; thử suy luận trên một ảnh |
| Model Registry | Mô hình đã đăng ký theo phiên bản; xuất `.pth` / TorchScript / ONNX / RKNN |
| Settings | Tình trạng dịch vụ, phiên bản phần mềm, cấu hình, dung lượng lưu trữ |

Góc trên bên phải luôn hiện GPU (% tải, bộ nhớ), CPU, RAM và nút đổi giao diện sáng/tối.

> Bản hiện tại huấn luyện được **phân loại ảnh**. Dataset dạng COCO và YOLO vẫn import,
> kiểm tra, xem ảnh kèm khung và chia phiên bản được, nhưng chưa huấn luyện được
> (xem [gioi-han-va-lo-trinh.md](gioi-han-va-lo-trinh.md)).

## 2. Quy trình nhanh trong 5 phút

1. Tạo dataset mẫu (CIFAR-10 rút gọn, 6000 ảnh, 10 lớp):
   ```bash
   make demo-data
   ```
2. **Datasets → Import local directory**: đặt tên `cifar10-mini`, đường dẫn
   `<thư mục project>/storage/imports/cifar10-mini` → **Import**. Chờ trạng thái `ready`.
3. **New Experiment**: nhập tên, chọn dataset `cifar10-mini`, kiến trúc `ResNet18`,
   Image size `96`, Epochs `8`, Mixed precision `FP16` → **Validate** → **Start training**.
4. Trang job tự mở: xem loss, accuracy, log cập nhật theo từng epoch.
5. Khi xong: **Evaluate** để xem ma trận nhầm lẫn; **Register model** → trang Registry →
   **Export** → chọn ONNX → **Download**.

Trên RTX 2060, bước 3 mất khoảng 30 giây và đạt chừng 86% accuracy trên tập validation.

## 3. Dataset

### 3.1 Cấu trúc thư mục được hỗ trợ

Nền tảng tự nhận dạng định dạng:

**Thư mục theo lớp** (`class_dirs`) – mỗi thư mục con là một lớp:
```
my-dataset/
├── cat/   001.jpg 002.jpg ...
└── dog/   001.jpg ...
```

**ImageFolder đã chia sẵn** (`imagefolder`) – tên thư mục cấp một là `train`, `val`
(hoặc `valid`, `validation`), `test`:
```
my-dataset/
├── train/ cat/ ...  dog/ ...
├── val/   cat/ ...  dog/ ...
└── test/  cat/ ...  dog/ ...
```

**COCO JSON** – một hay nhiều file `.json` có `images`, `annotations`, `categories`;
ảnh nằm cạnh file JSON, trong `images/`, hoặc bất kỳ đâu trong dataset (tìm theo tên file).
Tên file JSON chứa `train` / `val` / `test` được hiểu là tập tương ứng.

**YOLO** – thư mục `images/` và `labels/` song song, nhãn `.txt` cùng tên ảnh, tên lớp
trong `data.yaml` (`names:`) hoặc `classes.txt`:
```
my-dataset/
├── data.yaml
├── images/ train/ ... val/ ...
└── labels/ train/ ... val/ ...
```

Định dạng ảnh: `.jpg .jpeg .png .bmp .webp .tif .tiff`.

### 3.2 Đưa dataset vào

**Upload ZIP** – nén thư mục dataset thành `.zip` rồi tải lên. Nền tảng chỉ giải nén ảnh
và file chú thích (`.json .txt .yaml .yml`); mọi loại file khác bị bỏ qua. File ZIP có
đường dẫn thoát ra ngoài (`../`) bị từ chối. Giới hạn mặc định: 2 GB file ZIP, 20 GB sau
giải nén (đổi bằng `MAX_UPLOAD_MB`, `MAX_EXTRACTED_MB`).

**Import local directory** – dùng thư mục đã có sẵn trên máy chủ, không sao chép. Đường
dẫn phải nằm trong các thư mục cho phép (`IMPORT_ROOTS`, hiện ngay dưới ô nhập). Hợp với
dataset lớn.

Sau khi nhận, dataset ở trạng thái `processing` trong lúc nền tảng lập chỉ mục và kiểm tra
từng ảnh; sau đó là `ready`, hoặc `invalid` kèm lý do (rê chuột vào nhãn trạng thái).

> **Dữ liệu gốc không bao giờ bị sửa.** Chia tập, resize, augmentation đều làm trong bộ
> nhớ hoặc ghi vào `storage/` của nền tảng. Xóa một dataset đã import chỉ xóa bản ghi và
> chỉ mục, thư mục gốc của bạn vẫn còn nguyên. Xóa dataset đã upload thì xóa bản giải nén.

### 3.3 Trang chi tiết dataset

- **Thống kê**: số ảnh, dung lượng, số lớp, độ phân giải (nhỏ nhất, lớn nhất, trung bình).
- **Kiểm tra toàn vẹn**:
  - *Corrupt* – ảnh không giải mã được. Luôn bị loại khỏi mọi phiên bản.
  - *Duplicates* – ảnh trùng hoàn toàn về nội dung file. Mặc định bị loại khi chia tập
    (để cùng một ảnh không nằm ở cả train lẫn test).
  - Cảnh báo mất cân bằng khi lớp lớn nhất gấp hơn 5 lần lớp nhỏ nhất, và lớp không có mẫu.
- **Class distribution**: số ảnh (hoặc số khung với detection) mỗi lớp.
- **Image browser**: lọc theo phiên bản, tập, lớp, hoặc chỉ ảnh hỏng / trùng. Rê chuột
  vào ảnh để xem đường dẫn và kích thước. Dataset detection hiển thị cả khung.

### 3.4 Phiên bản dataset (chia train / val / test)

Mỗi **phiên bản** là một cách chia cố định, lưu thành file manifest. Thí nghiệm luôn gắn
với một phiên bản cụ thể, nên kết quả tái lập được dù sau này bạn tạo thêm cách chia khác.

- Phiên bản `v1` được tạo tự động: dùng cách chia sẵn của dataset nếu có `train` và `val`,
  nếu không thì 70 / 20 / 10 với seed 42.
- Tạo phiên bản mới ở khung **Versions**: nhập tỉ lệ train / val / test (tổng phải bằng 1),
  seed, ghi chú → **Create version**.
  - Chia **phân tầng theo lớp**: mỗi lớp được chia đúng tỉ lệ.
  - Cùng seed cho cùng kết quả; đổi seed để có cách chia khác.
  - *drop duplicates*: loại ảnh trùng (nên để bật).
  - *use the dataset's own splits*: dùng thư mục `train/val/test` có sẵn.
- Nút **Train** ở mỗi dòng mở form huấn luyện với phiên bản đó.

Huấn luyện cần tập train và val khác rỗng. Tập test dùng cho đánh giá cuối; nếu để 0 thì
đánh giá tự động dùng tập val.

## 4. Model Zoo

Kiến trúc phân loại có sẵn:

| Tên | Trọng số pretrained | Kích thước ảnh mặc định / tối thiểu |
|---|---|---|
| LeNet-5 (bản RGB) | không | 32 / 32 |
| Custom CNN (4 tầng conv-BN-ReLU) | không | 64 / 16 |
| AlexNet | ImageNet-1k | 224 / 64 |
| VGG16 | ImageNet-1k | 224 / 32 |
| ResNet18, ResNet34, ResNet50 | ImageNet-1k | 224 / 32 |
| MobileNetV2 | ImageNet-1k | 224 / 32 |
| MobileNetV3-Small, MobileNetV3-Large | ImageNet-1k | 224 / 32 |
| EfficientNet-B0 | ImageNet-1k | 224 / 32 |

Bấm **Details** để xem, với số lớp và độ phân giải bạn nhập:
số tham số (tổng và phần được huấn luyện), FLOPs cho một ảnh, dung lượng trọng số FP32,
và bảng từng lớp (kiểu, kích thước đầu ra, số tham số). Tích **Freeze backbone** để xem
còn bao nhiêu tham số được huấn luyện khi đóng băng phần thân.

Trọng số pretrained được tải từ torchvision lần đầu dùng (cần mạng) và lưu lại.

## 5. Tạo thí nghiệm huấn luyện

Trang **New Experiment**. Bấm **Validate** để kiểm tra cấu hình mà chưa chạy;
**Start training** kiểm tra rồi đưa job vào hàng đợi. Cấu hình sai được liệt kê ngay đầu
trang, job không được tạo.

### Experiment
| Trường | Ý nghĩa |
|---|---|
| Experiment name | Tên hiển thị (bắt buộc) |
| Dataset, Dataset version | Chỉ hiện dataset phân loại đã `ready` |
| Description | Ghi chú tự do |

### Model
| Trường | Ý nghĩa |
|---|---|
| Architecture | Kiến trúc trong Model Zoo |
| Image size | Ảnh được resize về vuông cạnh này. Đổi kiến trúc sẽ đặt lại giá trị mặc định |
| Pretrained weights | Khởi tạo từ ImageNet. Nên bật với dataset nhỏ |
| Freeze backbone | Chỉ huấn luyện lớp phân loại cuối (cần bật pretrained). Nhanh, ít quá khớp |

Lớp cuối luôn được thay để khớp số lớp của dataset.

### Training
| Trường | Ý nghĩa |
|---|---|
| Epochs, Batch size | Giảm batch size nếu hết bộ nhớ GPU |
| Data workers | Số tiến trình đọc ảnh. 4–8 là hợp lý; 0 = đọc trong tiến trình chính |
| Device | `auto` dùng GPU nếu có; `CUDA` báo lỗi nếu không có GPU; `CPU` |
| Random seed | Cùng seed, cùng cấu hình, cùng phiên bản dataset → cùng thứ tự dữ liệu |
| Mixed precision | `FP16` (cần CUDA, nhanh hơn và tốn ít VRAM hơn), `BF16`, hoặc tắt |
| Grad accumulation | Cộng dồn gradient N batch rồi mới cập nhật: batch hiệu dụng = batch × N |
| Early stop patience | Dừng khi độ đo theo dõi không cải thiện N epoch liền. 0 = tắt |
| Checkpoint every N | Lưu thêm `epoch_000N.pth` mỗi N epoch. `last.pth` và `best.pth` luôn được lưu |
| Best model by | Độ đo chọn mô hình tốt nhất: val accuracy, val F1 hoặc val loss |

### Optimizer and schedule
| Trường | Ý nghĩa |
|---|---|
| Optimizer | SGD (Nesterov), Adam, AdamW, RMSprop |
| Learning rate, Weight decay, Momentum | Momentum chỉ có với SGD và RMSprop |
| LR scheduler | none, StepLR, MultiStepLR, CosineAnnealingLR, ReduceLROnPlateau, OneCycleLR |
| Step size / Milestones / Decay factor / Plateau patience / Peak LR | Hiện tùy scheduler đã chọn. Milestones nhập dạng `10,15` |

### Loss
CrossEntropyLoss (có label smoothing), BCEWithLogitsLoss (mục tiêu one-hot), Focal Loss
(tham số gamma; hợp khi lớp mất cân bằng).

### Preprocessing and augmentation
Normalize (trung bình và độ lệch chuẩn ImageNet), random horizontal flip, random rotation
(± độ), random resized crop, color jitter. Augmentation chỉ áp dụng cho tập train.

### Gợi ý cấu hình khởi đầu

| Tình huống | Cấu hình |
|---|---|
| Dataset nhỏ (vài nghìn ảnh) | ResNet18 hoặc MobileNetV2, pretrained, AdamW lr 0.001, OneCycle hoặc Cosine, 10–20 epoch |
| Rất ít dữ liệu | Thêm Freeze backbone, lr 0.001–0.01 |
| Huấn luyện từ đầu | Custom CNN hoặc ResNet18, SGD lr 0.05, Cosine, nhiều epoch hơn |
| GPU 6 GB | FP16; batch 32–64 ở 224 px với ResNet18; giảm batch và tăng Grad accumulation với ResNet50, VGG16 |

## 6. Theo dõi huấn luyện

**Training Monitor** liệt kê job đang chạy và đang chờ. Job chạy **lần lượt, mỗi lúc một
job**; job gửi thêm nằm ở trạng thái `queued`.

Bấm tên job để mở trang chi tiết (dữ liệu đẩy trực tiếp qua WebSocket):

- **Thanh tiến độ**: epoch, batch hiện tại, loss đang chạy.
- **Thẻ số liệu**: val accuracy tốt nhất và epoch đạt được, val loss, F1, learning rate,
  thời gian, thiết bị.
- **Đồ thị**: Loss (train / val), Accuracy (train / val), Precision / Recall / F1,
  Learning rate, GPU trực tiếp.
- **Configuration**: cấu hình đầy đủ, thông tin môi trường (phiên bản torch, CUDA, GPU),
  mã MLflow run.
- **Training log**: từng epoch một dòng, dấu ★ là epoch tốt nhất; cảnh báo màu vàng,
  lỗi màu đỏ.

### Trạng thái job

| Trạng thái | Ý nghĩa |
|---|---|
| `queued` | Đang chờ worker rảnh |
| `running` | Đang huấn luyện |
| `stopping` | Đã yêu cầu dừng, đang kết thúc batch hiện tại |
| `stopped` | Đã dừng theo yêu cầu; có thể Resume |
| `completed` | Chạy hết số epoch hoặc dừng sớm theo early stopping |
| `failed` | Lỗi. Thông báo lỗi hiện ở đầu trang và trong log; có thể Resume |

### Các nút

- **Stop** – dừng job đang chạy hoặc hủy job đang chờ.
- **Resume** – chạy tiếp job `stopped` hoặc `failed` từ checkpoint của epoch hoàn thành
  gần nhất (khôi phục cả optimizer, scheduler, lịch sử). Nếu chưa xong epoch nào thì nút
  ghi **Restart** và chạy lại từ đầu.
- **Evaluate** – sang trang đánh giá của job này.
- **Register model** – đưa checkpoint tốt nhất vào Model Registry.
- **Delete** – xóa thí nghiệm cùng checkpoint. Không xóa được khi đã có mô hình đăng ký
  từ job này (xóa mô hình trong Registry trước).

Khi một job `completed`, nền tảng tự đánh giá checkpoint tốt nhất trên tập test (hoặc val
nếu không có test); kết quả nằm ở trang Evaluation.

Nếu chạy không dùng Docker và tắt máy chủ giữa chừng, job đang chạy sẽ chuyển thành
`failed` với ghi chú "interrupted by a server restart" khi khởi động lại; bấm **Resume**.

## 7. Lịch sử và so sánh thí nghiệm

Trang **Experiments**: tìm theo tên / mô hình / dataset, lọc theo trạng thái. Mỗi dòng có
số epoch, val accuracy tốt nhất, F1, val loss, thời gian.

Để so sánh: tích 2–8 thí nghiệm → **Compare**.

- **Results**: bảng độ đo cạnh nhau; giá trị tốt nhất mỗi hàng được tô đậm.
- **Đồ thị chồng**: val accuracy, val loss, train loss, learning rate theo epoch.
- **Configuration**: mặc định chỉ hiện tham số **khác nhau** giữa các thí nghiệm; tắt
  "only differences" để xem toàn bộ.

Mỗi thí nghiệm cũng được ghi vào MLflow (tham số, độ đo từng epoch, thời gian, thông tin
GPU). Với Docker Compose, mở MLflow tại `http://localhost:5000`. Log TensorBoard nằm trong
`storage/runs/<job-id>/tensorboard`:

```bash
.venv/bin/tensorboard --logdir storage/runs
```

## 8. Đánh giá mô hình

Trang **Evaluation**:

1. Chọn thí nghiệm đã huấn luyện.
2. Chọn **Split** (train / val / test) và **Checkpoint** (best / last) → **Run evaluation**.
   Việc đánh giá chạy nền; dòng mới xuất hiện trong bảng và tự cập nhật.
3. Bấm một dòng trong bảng để xem kết quả:
   - Accuracy, Precision, Recall, F1 (trung bình macro), ROC AUC, Average Precision.
   - **Confusion matrix**: hàng là lớp thật, cột là lớp dự đoán; màu theo tỉ lệ trong hàng;
     rê chuột để xem số lượng và phần trăm.
   - **Per-class metrics**: precision, recall, F1, số mẫu từng lớp.
   - **ROC** và **Precision-Recall** (một-chọi-phần-còn-lại), kèm AUC / AP từng lớp
     (vẽ tối đa 20 lớp).

**Try an image**: bấm **Upload image**, chọn một ảnh bất kỳ; nền tảng chạy checkpoint tốt
nhất của job và trả về 5 lớp có xác suất cao nhất. Ảnh được tiền xử lý đúng như lúc
huấn luyện.

## 9. Model Registry và xuất mô hình

### Đăng ký
Ở trang job bấm **Register model**, đặt tên. Checkpoint tốt nhất được **sao chép** vào
registry (độc lập với file của thí nghiệm). Dùng lại một tên sẽ tạo phiên bản tiếp theo
(`v2`, `v3`, …).

### Stage
Mỗi phiên bản có một stage: `none`, `staging`, `production`, `archived`. Mỗi tên mô hình
chỉ có một phiên bản `production`; đặt phiên bản khác lên production sẽ chuyển phiên bản
cũ sang `archived`.

### Xuất
Chọn mô hình → **Export**:

| Tùy chọn | Ý nghĩa |
|---|---|
| Format | PyTorch checkpoint (`.pth`), TorchScript (`.torchscript.pt`), ONNX (`.onnx`), RKNN (`.rknn`, chỉ detection: xem [Rockchip](trien-khai-rockchip.md)) |
| Input size | Mặc định là kích thước lúc huấn luyện |
| Batch size | Kích thước batch của đầu vào mẫu |
| Opset version | Chỉ ONNX; mặc định 17 |
| Input name / Output name | Chỉ ONNX; mặc định `input` / `logits` |
| Dynamic batch dimension | Chỉ ONNX; cho phép batch bất kỳ khi suy luận |
| Validate | ONNX: chạy bằng ONNX Runtime và so với PyTorch. Loại khác: nạp lại và so sánh |

Cột **Validation** ghi kết quả kiểm tra, ví dụ
`passed · max |Δ| 1.1e-6 · onnxruntime 1.32.0 (CPU)`: sai lệch lớn nhất giữa đầu ra bản
xuất và PyTorch. Nếu bản xuất không tái tạo được đầu ra của PyTorch, artifact bị đánh dấu
`failed` chứ không được coi là thành công.

**Download** tải file mô hình; **Metadata** tải file `.metadata.json` đi kèm.

### Metadata đi kèm mỗi bản xuất

```json
{
  "architecture": "resnet18",
  "task": "classification",
  "num_classes": 10,
  "class_names": ["airplane", "automobile", "..."],
  "input_size": [3, 96, 96],
  "normalization": {"enabled": true, "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225], "scale": "pixels / 255, RGB"},
  "dataset_version": "cifar10-mini v1",
  "dataset_version_id": "…",
  "experiment_id": "…",
  "export": {"format": "onnx", "opset": 17, "dynamic_batch": true,
             "input_name": "input", "output_name": "logits"}
}
```

Metadata cũng được nhúng trong file: `metadata_props` của ONNX, `_extra_files` của
TorchScript, khóa `metadata` của `.pth`.

## 10. Dùng mô hình đã xuất

Đầu vào: ảnh RGB, resize về `input_size`, chia 255, trừ `mean`, chia `std`, thứ tự NCHW.
Đầu ra là **logits**; lấy softmax để có xác suất.

### ONNX Runtime

```python
import json, cv2, numpy as np, onnxruntime as ort

meta = json.load(open("model.onnx.metadata.json"))
_, h, w = meta["input_size"]
mean = np.array(meta["normalization"]["mean"], np.float32)
std = np.array(meta["normalization"]["std"], np.float32)

img = cv2.cvtColor(cv2.imread("test.jpg"), cv2.COLOR_BGR2RGB)
x = (cv2.resize(img, (w, h)).astype(np.float32) / 255 - mean) / std
x = x.transpose(2, 0, 1)[None]                      # 1 x 3 x H x W

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
logits = session.run(None, {"input": x})[0][0]
probs = np.exp(logits - logits.max()); probs /= probs.sum()
print(meta["class_names"][int(probs.argmax())], float(probs.max()))
```

### TorchScript

```python
import json, torch
extra = {"metadata.json": ""}
model = torch.jit.load("model.torchscript.pt", _extra_files=extra).eval()
meta = json.loads(extra["metadata.json"])
```

### Checkpoint `.pth` (cần gói `training_engine`)

```python
from training_engine.inference import Predictor
p = Predictor("model.pth", device="auto")
print(p.predict(open("test.jpg", "rb").read(), top_k=3))
```

## 11. Settings

- **Services**: database, worker, GPU, MLflow (và Redis khi chạy bằng Celery). Trạng thái
  `degraded` nghĩa là database hoặc worker không sẵn sàng.
- **Environment**: phiên bản Python, PyTorch, torchvision, CUDA.
- **Configuration**: thư mục lưu trữ, loại database, kiểu chạy job, địa chỉ MLflow, các
  thư mục được phép import, giới hạn upload, các task và định dạng xuất được hỗ trợ.
- **Platform storage**: dung lượng từng vùng trong `storage/`.
- **API documentation**: mở Swagger tại `/docs`.

Cấu hình được đọc từ biến môi trường / file `.env` của máy chủ (xem
[cai-dat.md](cai-dat.md)); trang này chỉ hiển thị.

## 12. Xử lý sự cố

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| Dataset `invalid`: "unrecognised dataset layout" | Cấu trúc thư mục không khớp mục 3.1. Thường do thừa một cấp thư mục, hoặc ảnh nằm thẳng ở gốc không theo lớp |
| Import báo "path is outside the allowed import directories" | Thêm thư mục vào `IMPORT_ROOTS` trong `.env` rồi khởi động lại máy chủ |
| Không chọn được dataset trong New Experiment | Dataset chưa `ready`, hoặc là dataset detection (COCO / YOLO) |
| "device 'cuda' selected but no NVIDIA GPU is available" | Kiểm tra `nvidia-smi`; với Docker cần NVIDIA Container Toolkit. Hoặc chọn Device `CPU` |
| "FP16 mixed precision needs a CUDA device" | Chọn `BF16` hoặc tắt Mixed precision khi chạy CPU |
| Job `failed`: `CUDA out of memory` | Giảm Batch size hoặc Image size; bật FP16; tăng Grad accumulation để giữ batch hiệu dụng |
| Job `failed`: `loss became nan` | Giảm Learning rate; tắt FP16 để thử |
| Job `failed`: `No such file or directory: …` | Ảnh trong dataset gốc bị xóa hoặc đổi tên sau khi tạo phiên bản. Khôi phục file, hoặc import lại dataset |
| Job `failed`: "worker process exited with code -9" | Tiến trình huấn luyện bị hệ điều hành dừng, thường do hết RAM. Giảm Data workers hoặc Batch size |
| Job đứng mãi ở `queued` | Có job khác đang chạy (xem Training Monitor). Với Docker: `docker compose logs worker` |
| "MLflow tracking disabled for this run" trong log | Không kết nối được MLflow. Huấn luyện vẫn tiếp tục, chỉ thiếu bản ghi MLflow của lần chạy đó |
| Resume với OneCycleLR sau khi đổi số epoch | Không hỗ trợ: Resume luôn dùng lại đúng cấu hình ban đầu |
| Tải pretrained thất bại | Lần đầu cần mạng để tải trọng số từ torchvision |

Log chi tiết của từng job: `storage/logs/train-<job-id>.log`; luồng sự kiện:
`storage/runs/<job-id>/events.jsonl`.
