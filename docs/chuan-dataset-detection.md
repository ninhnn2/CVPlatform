# Chuẩn dataset detection để import và huấn luyện

Một thư mục đạt chuẩn này thì import vào nền tảng không cần sửa gì, và huấn luyện được ngay.
Có script kiểm tra và tự sửa:
[`scripts/check_yolo_dataset.py`](../scripts/check_yolo_dataset.py).

## Chuẩn

```
<tên-dataset>/
  data.yaml
  images/train/*.jpg     images/val/*.jpg     images/test/*.jpg   (test không bắt buộc)
  labels/train/*.txt     labels/val/*.txt     labels/test/*.txt
```

| Thành phần | Quy định |
|---|---|
| `data.yaml` | `names:` đánh số từ 0; `train`, `val`, `test` là đường dẫn **tương đối** (`images/train`). Không có dòng `path:` tuyệt đối, để chép sang máy khác hay vào Docker vẫn dùng được |
| Ảnh | `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`; mở và giải mã được |
| Nhãn | cùng tên với ảnh, đuôi `.txt`. Mỗi dòng một khung: `lớp cx cy w h`, toạ độ chia cho kích thước ảnh (0 đến 1) |
| Ảnh nền | ảnh không có file nhãn, hoặc file nhãn rỗng. Hợp lệ và nên có (ví dụ ảnh không cháy) |
| Khung | nằm trọn trong ảnh, có diện tích, không lặp lại, số lớp nằm trong `names` |
| Trùng ảnh | một nội dung ảnh chỉ xuất hiện một lần. Trùng giữa train và test làm điểm đánh giá cao giả |
| Split | chia theo **nguồn gốc** (cùng một video, cùng một camera thì ở cùng split), không chia ngẫu nhiên từng ảnh |

## Kiểm tra và sửa

```bash
.venv/bin/python scripts/check_yolo_dataset.py storage/imports/detection/<tên>          # chỉ báo cáo
.venv/bin/python scripts/check_yolo_dataset.py storage/imports/detection/<tên> --fix    # sửa
```

`--fix` chỉ làm những việc không phải đoán: cắt khung tràn ra ngoài ảnh cho vừa ảnh, bỏ dòng
nhãn không dùng được (sai số lớp, không có diện tích, lặp lại, không đọc được), xoá file nhãn
không có ảnh, viết lại `data.yaml` cho gọn. Ảnh trùng thì giữ một bản, ưu tiên test rồi val rồi
train. Script không đụng tới ảnh không trùng. Báo cáo ghi ở `<tên>/check.json`.

Script **sửa trực tiếp** trên thư mục. Nếu ảnh trong đó là hard-link tới một bộ gốc thì bộ gốc
không bị ảnh hưởng khi xoá ảnh trùng, nhưng nên giữ một bản nén trước khi sửa.

## Dataset `safety-unified` (mô hình an toàn công trường)

Bản lấy về từ máy huấn luyện nằm ở `storage/downloads/safety-unified-2026-12-06.tar.zst` (bản
gốc, chưa sửa). Bản đã chuẩn hoá ở `storage/imports/detection/safety-unified`. Lần kiểm tra
ngày 2026-12-09 tìm thấy và đã sửa:

| Lỗi | Số lượng |
|---|---|
| Khung tràn ra ngoài ảnh (đã cắt cho vừa) | 1 504 |
| Ảnh trùng trong cùng split (đều ở train, từ FPI-Det) | 58 |
| Ảnh trùng giữa hai split | 1 |
| Khung không có diện tích | 21 |
| Khung lặp lại | 1 |
| `data.yaml` có đường dẫn tuyệt đối của container | 1 |

Sau khi sửa: 63 761 ảnh, 6 lớp, kiểm tra lại không còn lỗi.

| Split | Ảnh | Ảnh nền | person | fire | smoke | phone | hardhat | no_hardhat |
|---|---|---|---|---|---|---|---|---|
| train | 47 673 | 7 030 | 73 823 | 10 677 | 8 604 | 8 066 | 30 309 | 33 958 |
| val | 7 556 | 823 | 14 862 | 1 130 | 939 | 805 | 9 248 | 3 678 |
| test | 8 532 | 1 956 | 9 951 | 2 878 | 2 311 | 1 070 | 4 482 | 3 934 |

Số ảnh mỗi split giống hệt lần huấn luyện gốc (nền tảng khi đó đã tự bỏ 59 ảnh trùng). Khác
biệt thật sự là nhãn: 1 504 khung được cắt lại và 22 dòng nhãn hỏng bị bỏ.

Chuẩn này **không** kiểm tra nhãn có đúng hay không. `safety-unified` còn hai vấn đề về nội
dung nhãn, tìm thấy khi xem ảnh lỗi của mô hình (xem
[phan-tich-production-an-toan.md](phan-tich-production-an-toan.md)): Hard Hat Workers bỏ sót
nhiều đầu trần trong đám đông, và FPI-Det bỏ sót một số điện thoại.

## Import và huấn luyện

Đã chạy thử trên máy phát triển (RTX 2060) ngày 2026-12-09:

1. **Datasets → Import local directory**, đường dẫn
   `…/storage/imports/detection/safety-unified` (trong Docker:
   `/app/storage/imports/detection/safety-unified`). Kết quả quét: định dạng `yolo`, bài toán
   `detection`, 63 761 ảnh, 0 ảnh hỏng, 0 ảnh trùng.
2. **Tạo version** theo split có sẵn (*use predefined splits*): train 47 673 / val 7 556 /
   test 8 532.
3. **Training**: chọn version, kiến trúc, cấu hình. Cấu hình của mô hình hiện có: YOLO26-s,
   640 px, batch 16, workers 4, SGD lr 0.01, cosine, FP16, 50 epoch (8 giờ 14 phút trên
   RTX 4060 Laptop).

Bước 3 mới chạy thử ngắn: YOLO26-n, nền tảng nhận đúng 47 673 ảnh train và 2 980 bước mỗi
epoch, loss giảm, dừng tay sau 600 bước rồi xoá job thử. Chưa huấn luyện lại đủ 50 epoch trên
bản đã chuẩn hoá, nên chưa biết việc sửa nhãn thay đổi điểm số bao nhiêu.

Qua API thay cho giao diện:

```bash
curl -X POST localhost:8000/api/datasets/import -H 'Content-Type: application/json' \
  -d '{"name":"safety-unified","path":"/đường/dẫn/tuyệt/đối/safety-unified"}'
curl -X POST localhost:8000/api/datasets/<id>/versions -H 'Content-Type: application/json' \
  -d '{"use_predefined":true,"drop_duplicates":true}'
```
