# Triển khai detector an toàn công trường lên Jetson Orin Nano: từ file ONNX đến 30 khung hình/giây

*Bài 2/2. Bài 1: [Huấn luyện mô hình 6 lớp](01-huan-luyen-detector-an-toan-cong-truong.md).*

Mô hình ở bài 1 là một YOLO26-s 6 lớp (người, lửa, khói, điện thoại, có nón, không nón), huấn
luyện ở 640 px. Bài này kể việc đưa nó lên một Jetson Orin Nano gắn camera CSI, và cách chúng
tôi chứng minh bản trên thiết bị cho ra đúng kết quả của bản trên máy phát triển.

Kết quả, đo với camera 1920×1080 30 khung hình/giây ở chế độ nguồn 15 W:

| | ONNX Runtime, CUDA | ONNX Runtime, TensorRT FP16 |
|---|---|---|
| Số khung hình mô hình xử lý kịp | 25,6 trên 29,5 mỗi giây | 29,4 trên 29,5 mỗi giây |
| Thời gian chạy mạng (trung vị) | 54 ms | 22 ms |
| Độ trễ từ cảm biến đến kết quả (trung vị) | 98 ms | 65 ms |
| CPU | 64 % một nhân | 32 % một nhân |
| Bộ nhớ | 743 MB | 1 774 MB |

Trên 800 ảnh kiểm tra, bản TensorRT trên board cho đúng số hộp từng lớp và đúng cảnh báo như
máy phát triển ở cả 800 ảnh.

Ba việc quyết định kết quả này: có một con số mốc trước khi động vào thiết bị, chọn đúng đầu ra
khi xuất ONNX, và giao phần chạy mạng cho TensorRT. Việc thứ hai là chỗ chúng tôi vấp.

## 1. Thiết bị và ràng buộc

| | |
|---|---|
| Thiết bị | Jetson Orin Nano Developer Kit (Super), 6 nhân, 7,6 GB RAM |
| Hệ thống | L4T R36.4.7 (JetPack 6.2), TensorRT 10.3, CUDA 12.6 |
| Camera | IMX219 qua CSI |
| Chế độ nguồn | 15 W |

Board dùng chung với nhiều dự án khác, nên có ba quy tắc ngay từ đầu: không cài thêm gói hệ
thống, không đổi chế độ nguồn hay cấu hình xung nhịp, và mọi thứ nằm gọn trong một thư mục
riêng, xoá đi là hết. Các quy tắc này loại luôn lựa chọn dễ nhất là cài PyTorch và Ultralytics
lên board.

## 2. Trước tiên: một bộ ảnh kiểm chứng và một con số mốc

"Chạy không lỗi" không có nghĩa là chạy đúng. Sai thứ tự kênh màu, sai cách đệm ảnh hay sai
kiểu số thực đều cho ra hộp trông hợp lý. Vì vậy trước khi chép gì sang board, chúng tôi cố
định một phép đo lặp lại được:

- 800 ảnh không dùng để huấn luyện, 200 ảnh từ mỗi nguồn dữ liệu.
- Ngưỡng cố định: lửa 0,2, khói 0,25, không nón 0,3, còn lại 0,35.
- Kết quả mốc trên máy phát triển: **2 902 hộp**, gồm 1 383 người, 141 lửa, 98 khói, 84 điện
  thoại, 704 có nón, 492 không nón.

Mọi bản triển khai sau đó đều phải tái lập con số này, so từng ảnh: số hộp mỗi lớp, và tập
cảnh báo (lớp lửa, khói, không nón, điện thoại có mặt trong ảnh hay không).

## 3. Bản tối thiểu: Python và TensorRT, không cài gì

Bước đầu chỉ nhằm trả lời một câu: mô hình có chạy đúng trên GPU này không. JetPack có sẵn
TensorRT (kèm `trtexec` và gói Python), numpy và OpenCV, nhưng không có PyTorch, ONNX Runtime,
pycuda hay cuda-python.

- Build engine bằng `trtexec` từ file ONNX: 5 phút cho FP32, 11 phút cho FP16.
- Một file Python chạy engine và tự làm phần còn lại: đệm ảnh thành 640×640, giải mã đầu ra,
  lọc hộp trùng (NMS), quy tắc cảnh báo.
- Thiếu binding CUDA thì gọi thẳng `libcudart` qua `ctypes`, khoảng 90 dòng. TensorRT chỉ cần
  địa chỉ vùng nhớ trên GPU dưới dạng số nguyên.

| Chạy bằng | Số hộp | Đúng số hộp từng lớp | Đúng cảnh báo |
|---|---|---|---|
| Máy phát triển, ONNX Runtime FP32 (mốc) | 2 902 | | |
| Board, TensorRT FP32 | 2 902 | 800 / 800 ảnh | 800 / 800 |
| Board, TensorRT FP16 | 2 901 | 797 / 800 ảnh | 800 / 800 |

FP32 khớp hoàn toàn, điểm tin cậy lệch nhiều nhất 0,008. FP16 khác ở 3 ảnh, do hộp nằm sát
ngưỡng, và nhanh gấp đôi (10,4 ms so với 20,5 ms mỗi khung hình, đo bằng `trtexec`).
Với camera CSI, bản Python này đạt 27 khung hình/giây.

Bản này đủ để tin vào mô hình và engine. Nó chưa phải thứ để chạy lâu dài: tiền xử lý làm trên
CPU, chưa có theo vết, chưa có đường đưa kết quả ra ngoài.

## 4. Bản chạy thật: đường ống C++ giữ ảnh trên GPU

Bản chạy thật là một chương trình C++ có sẵn của chúng tôi, vốn dùng cho một bài toán đếm vật
thể khác trên cùng loại board:

```
camera CSI (libargus)
  → bề mặt RGBA trên GPU
  → kernel CUDA thu nhỏ và đệm ảnh (letterbox)
  → ONNX Runtime, đầu vào gắn thẳng vào vùng nhớ GPU
  → giải mã, ngưỡng theo lớp
  → theo vết → sự kiện, ảnh chụp, luồng kết quả ra mạng
```

Ảnh không quay về CPU ở bước nào trước khi vào mạng. Với mô hình 6 lớp và ONNX Runtime chạy
bằng CUDA, đường ống đạt 25,6 trên 29,5 khung hình/giây: mỗi lần chạy mạng mất 54 ms, dài hơn
khoảng cách 33 ms giữa hai khung hình, nên 178 khung hình trong 45 giây không được xử lý.

### Giao phần chạy mạng cho TensorRT

ONNX Runtime có execution provider cho TensorRT, và bản dựng cho Jetson đã kèm sẵn. Bật nó là
thay đổi nhỏ trong mã: vẫn file ONNX đó, vẫn đường ống đó, chỉ thêm provider TensorRT đứng
trước CUDA với ba lựa chọn.

- **FP16.** Theo `trtexec`, với mô hình này FP16 nhanh gấp đôi FP32.
- **Lưu engine ra đĩa.** Lần đầu, TensorRT build engine mất khoảng 10 phút trên Orin Nano (đo
  được 517 và 594 giây). Các lần sau nạp trong một hai giây.
- **Khoá thư mục engine bằng hash nội dung file mô hình.** Bản đầu khoá bằng kích thước và
  thời gian sửa file; lệnh triển khai chép lại file mô hình mỗi lần, nên board sẽ phải build
  lại 10 phút sau mỗi lần triển khai. Hash nội dung giải quyết cả hai chiều: chép lại cùng
  một mô hình thì dùng
  engine cũ, xuất mô hình mới dưới tên cũ thì có engine mới.

Khi người dùng yêu cầu TensorRT mà TensorRT không dùng được, chương trình báo lỗi và dừng. Nó
không lặng lẽ chạy bằng thứ chậm hơn, vì khi đó không ai biết vì sao hệ thống rớt khung hình.

Bảng ở đầu bài là kết quả. Thời gian chạy mạng giảm từ 54 xuống 22 ms, mô hình theo kịp camera,
và CPU giảm một nửa.

Cái giá là bộ nhớ: thêm khoảng 1 GB. Chúng tôi thử bỏ hẳn provider CUDA để xem phần đó của ai,
kết quả vẫn là 1 782 MB, tức là của TensorRT. Trên board 8 GB chạy một mô hình thì chấp nhận
được; chạy nhiều mô hình thì phải tính lại.

## 5. Cái bẫy: YOLO26 có hai đầu ra, và xuất mặc định cho đầu ra khác với lúc đánh giá

Chương trình C++ vốn chỉ nhận đầu ra dạng `[1, N, 6]`: mỗi dòng là một hộp đã hoàn chỉnh, không
cần NMS. Xuất ONNX theo mặc định của Ultralytics cho đúng dạng đó, nên chúng tôi dùng luôn. Mọi
thứ chạy, hộp trông đúng.

Phép đối chiếu 800 ảnh thì không qua: cảnh báo chỉ khớp PyTorch ở **787 / 800 ảnh**. Nhìn vào
từng ảnh lệch thấy một kiểu lặp lại: cùng một đám lửa, PyTorch cho một hộp điểm 0,81, còn bản
ONNX cho hai hộp chồng nhau điểm 0,76 và 0,26.

Truy nguyên nhân theo cách loại trừ:

1. Chạy chính file ONNX đó bằng Ultralytics trên máy phát triển. Kết quả giống chương trình C++
   ở 800 / 800 ảnh. Vậy mã C++ không sai; khác biệt nằm trong file ONNX.
2. Xem mô hình PyTorch dùng đầu ra nào khi dự đoán. YOLO26 có hai đầu ra: một đầu end-to-end
   (mỗi vật một hộp, không cần NMS) và một đầu thường (nhiều hộp ứng viên, cần NMS). Với
   checkpoint này, Ultralytics 8.4.231 dự đoán bằng đầu thường kèm NMS. Mọi con số ở bài 1 đo
   qua đầu đó.
3. Xuất ONNX mặc định lại lấy đầu end-to-end, là đầu yếu hơn với checkpoint này.

Nói cách khác, mô hình trên thiết bị không phải mô hình đã được đánh giá. Cách sửa gồm hai
phần:

```sh
yolo export model=best.pt format=onnx imgsz=640 end2end=False dynamic=False simplify=True
# đầu ra phải là [1, 10, 8400]: 4 số của hộp + 6 điểm lớp cho mỗi trong 8 400 vị trí
```

và thêm vào chương trình C++ phần giải mã đầu ra thô: lấy lớp điểm cao nhất ở mỗi vị trí, đổi
tâm và kích thước thành bốn góc, rồi NMS theo từng lớp với IoU 0,7. Tên tham số xuất thay đổi
giữa các phiên bản Ultralytics, nên điều cần kiểm là **kích thước đầu ra của file ONNX**, không
phải dòng lệnh.

Sau khi sửa:

| Chạy ở đâu | Số hộp | Đúng số hộp từng lớp so với mốc | Đúng cảnh báo |
|---|---|---|---|
| Máy phát triển, C++ với ONNX Runtime CUDA (mốc) | 2 902 | | |
| Board, ONNX Runtime CUDA | 2 903 | 799 / 800 ảnh | 800 / 800 |
| Board, TensorRT FP16 | 2 902 | 800 / 800 ảnh | 800 / 800 |
| Máy phát triển, Ultralytics PyTorch | 2 869 | 769 / 800 ảnh | 800 / 800 |

2 902 cũng là con số của bản Python độc lập ở mục 3, viết trước đó một ngày bằng mã khác hẳn.
Ultralytics ra ít hơn 33 hộp; cả 2 869 hộp của nó đều có hộp tương ứng ở bản C++, phần dư là
các hộp sát ngưỡng, nhiều khả năng do cách đệm ảnh khác nhau (Ultralytics đệm vừa đủ theo tỉ
lệ ảnh, bản triển khai luôn đệm thành hình vuông 640×640).

Không có bộ 800 ảnh thì lỗi này đã lên thiết bị. Nó không làm chương trình hỏng, chỉ làm mô
hình kém đi một cách lặng lẽ.

## 6. Cấu hình triển khai

Toàn bộ cấu hình trên board là một file văn bản trong thư mục triển khai:

```
camera = csi
rotate = 180
model = <thư mục triển khai>/out/models/safety-640.onnx
compute = trt
conf = 0.35
class-conf = fire=0.2,smoke=0.25,no_hardhat=0.3
watch = fire,smoke,no_hardhat,phone
headless = true
serve = 9000
```

`class-conf` là ngưỡng riêng từng lớp, lấy từ phân tích ở bài 1. Mô hình chạy một lần ở ngưỡng
thấp nhất rồi mới lọc theo từng lớp, nên không tốn thêm thời gian.

Chương trình chạy nền dưới dạng một service của người dùng trong systemd, ghi log ra file.
Service này không tự chạy lại sau khi board khởi động lại; đó là việc còn phải làm.

Lệnh triển khai đồng bộ mã nguồn sang board rồi build và chạy test ngay trên board. Hai chi
tiết nhỏ nhưng đáng ghi: file cấu hình của board được loại khỏi lệnh đồng bộ để không bị ghi
đè, và nên xem trước lệnh đồng bộ sẽ gửi gì (`rsync --dry-run`). Thư mục làm việc của chúng tôi
có 43 GB mã nguồn kernel không thuộc dự án; nếu không loại trừ, lệnh triển khai sẽ đẩy cả chỗ
đó sang một board còn 15 GB trống.

## 7. GPU tự hạ xung nhịp giữa hai khung hình

`trtexec` báo 10,4 ms mỗi khung hình khi chạy liên tục. Trong đường ống thật, cùng engine đó
mất khoảng 22 ms. Phần chênh không phải do mã: bộ điều tốc GPU của board (`nvhost_podgov`) hạ
xung nhịp mỗi khi GPU rảnh, mà ở 30 khung hình/giây thì GPU rảnh sau mỗi khung hình.

Khoá xung nhịp bằng `sudo jetson_clocks` sẽ lấy lại phần này. Chúng tôi chưa làm, vì đó là thay
đổi cấu hình hệ thống trên một board dùng chung, và 22 ms đã đủ cho camera 30 khung hình/giây.
Điều cần nhớ khi đọc số đo: con số của `trtexec` là giới hạn trên, không phải thứ sẽ thấy trong
đường ống chạy theo nhịp camera.

## 8. Đưa kết quả về máy tính

Board gửi qua TCP một luồng gồm ảnh NV12 chưa nén, danh sách hộp của từng khung hình và dòng
trạng thái. Ảnh 1080p chưa nén ở 30 khung hình/giây là khoảng 750 Mbit/s: vừa mạng dây 1 Gbps,
không vừa Wi-Fi. Vì vậy giao thức có thêm một thông điệp để phía nhận nói nó cần gì:

| Phía nhận yêu cầu | Băng thông | CPU của board (một nhân) |
|---|---|---|
| Chỉ kết quả, không ảnh | 0,02 Mbit/s | 33 % |
| 5 ảnh mỗi giây | 124 Mbit/s | 35 % |
| 15 ảnh mỗi giây | 373 Mbit/s | 38 % |
| 30 ảnh mỗi giây | 747 Mbit/s | 42 % |

Ở mọi mức, mô hình vẫn chạy đủ 30 khung hình/giây, và phía nhận luôn có kết quả của mọi khung
hình dù chỉ lấy một phần ảnh. Khi không ai cần ảnh, board không đổi màu khung hình nào.

Phía máy tính là một ứng dụng Python: một thư viện nhận luồng (tự nối lại khi mất kết nối), bộ
quy tắc cảnh báo cấu hình bằng file, phần ghi sự kiện kèm ảnh chụp, và một cửa sổ hiển thị. Bộ
test của nó dùng một board giả lập nói đúng giao thức, nên chạy được mà không cần thiết bị.

## 9. Chưa làm

- **Cảnh thật.** Hôm đo, camera nhìn vào một phòng tối: không có phát hiện nào, cũng không có
  báo nhầm trên nhiễu. Đường đi của cảnh báo từ board đến ứng dụng mới được kiểm với board giả
  lập. Chưa có người, lửa hay nón thật trước camera này.
- **Chạy dài.** Chưa chạy liền nhiều giờ; chưa đo nhiệt độ, rò bộ nhớ, hay hành vi khi camera
  mất tín hiệu.
- **Engine 1280 px** cho camera bao quát; chưa build, chưa đo.
- **Nén ảnh khi truyền.** Luồng hiện tại chỉ hợp mạng dây.
- **Vùng quan tâm theo camera**, và tự chạy lại sau khi khởi động.

## 10. Danh sách kiểm tra khi đưa một detector lên thiết bị nhúng

1. Cố định một bộ ảnh và một con số mốc trên máy phát triển trước khi chép gì sang thiết bị.
2. Khảo sát thiết bị: phiên bản hệ thống, thư viện có sẵn, dung lượng trống, ai khác đang dùng.
3. Kiểm kích thước đầu ra của file ONNX, và chắc rằng đó là đầu ra đã dùng khi đánh giá.
4. Chứng minh mô hình đúng bằng bản đơn giản nhất chạy được, rồi mới tối ưu.
5. So từng ảnh, không chỉ tổng số hộp. Lệch thì tìm cho ra trước khi đi tiếp.
6. Đo trong đường ống thật, theo nhịp camera; số đo chạy liên tục là giới hạn trên.
7. Ghi cả cái giá của mỗi tối ưu: TensorRT đổi 1 GB bộ nhớ và 10 phút build lấy 32 ms.
8. Ghi lại mọi thay đổi đã làm trên thiết bị và cách gỡ.
