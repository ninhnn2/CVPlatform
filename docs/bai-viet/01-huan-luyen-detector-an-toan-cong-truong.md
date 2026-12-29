# Huấn luyện một detector an toàn công trường 6 lớp từ bốn bộ dữ liệu không cùng nhãn

*Bài 1/2. Bài 2: [Triển khai lên Jetson Orin Nano](02-trien-khai-len-jetson-orin-nano.md).*

Chúng tôi cần một mô hình duy nhất phát hiện người, lửa, khói, điện thoại và đầu có hay không
đội nón bảo hộ, để chạy trên một thiết bị nhúng cạnh camera. Không có bộ dữ liệu công khai nào
gán đủ các lớp đó. Bài này kể lại cách ghép bốn bộ dữ liệu thành một, huấn luyện YOLO26-s trên
một laptop, và quan trọng hơn là cách đo để biết mô hình thật sự làm được gì.

Kết quả chính, đo trên ảnh không dùng để huấn luyện và chỉ so với nhãn do người vẽ:

| Cảnh báo | Bắt được | Báo nhầm |
|---|---|---|
| Lửa hoặc khói | 89 % ảnh có sự việc | 1,0 % ảnh không có |
| Không đội nón, ảnh chụp gần | 95 % | 0,8 % |
| Không đội nón, công trường chụp rộng | 86 % | 2,8 % |
| Điện thoại | 82 % | 6,3 % |

Mô hình đủ tốt để chạy thử có người giám sát, chưa đủ để tự động báo động. Phần cuối bài nói rõ
vì sao.

## 1. Bài toán và sáu lớp

| Lớp | Ý nghĩa |
|---|---|
| `person` | cả người |
| `fire` | ngọn lửa |
| `smoke` | khói; thường xuất hiện trước lửa, và bộ dữ liệu lửa có sẵn nhãn này |
| `phone` | điện thoại |
| `hardhat` | đầu có nón bảo hộ |
| `no_hardhat` | đầu không có nón bảo hộ, kể cả mũ lưỡi trai, mũ len |

"Đang dùng điện thoại" không phải một lớp. Đó là một quy tắc chạy sau mô hình: hộp điện thoại
nằm trong một hộp người, hoặc cách tâm một cái đầu dưới 1,5 lần chiều cao đầu. Tách hành vi ra
khỏi mô hình giúp đổi quy tắc mà không phải huấn luyện lại.

Trong bài, "hộp" là hình chữ nhật bao quanh một vật (bounding box), "khung hình" là một ảnh
trong video.

## 2. Dữ liệu: vì sao không thể gộp thẳng

Bốn bộ công khai, mỗi bộ chỉ gán nhãn cho bài toán của riêng nó:

| Nguồn | Số ảnh | Có nhãn người vẽ | Thiếu |
|---|---|---|---|
| D-Fire | 21 527 | lửa, khói | người, điện thoại, nón |
| Hard Hat Workers | 19 745 | có nón, không nón | người, điện thoại |
| FPI-Det (ảnh cắt từng người từ camera giám sát) | 22 879 | điện thoại, đầu | người; đầu chưa biết có nón hay không |
| Construction-PPE | 1 000 | người, có nón, không nón | điện thoại |

Nếu gộp thẳng, mọi vật không có nhãn sẽ trở thành "nền". Mô hình sẽ học rằng người đứng trong
ảnh đám cháy không phải người, và điện thoại trong ảnh công trường không phải điện thoại. Tệ
nhất là 29 000 cái đầu của FPI-Det: chúng có hộp nhưng không ai nói có nón hay không.

Cách xử lý là gán nhãn chéo: lớp nào một nguồn thiếu thì để một mô hình khác, gọi là mô hình
thầy (teacher), điền vào, và chỉ giữ những hộp nó đủ chắc.

- **Người, điện thoại:** YOLO26-x huấn luyện sẵn trên COCO, ngưỡng tin cậy 0,5.
- **Nón:** một YOLO26-s huấn luyện riêng trên Hard Hat Workers trong 25 epoch (mAP50 0,947 trên
  tập test của bộ đó).
- **Lửa, khói:** không điền ở đâu cả. Ảnh công trường và văn phòng gần như không có lửa, và việc
  mô hình học "tia hàn không phải lửa" lại là điều mong muốn.

## 3. Mô hình thầy cũng sai, và phải xem bằng mắt trước khi huấn luyện

Lần gộp đầu tiên đã sai theo đúng kiểu nguy hiểm nhất. Mô hình thầy về nón đổi 712 cái đầu
trong FPI-Det thành `hardhat`. Xem 32 mẫu thì chỉ khoảng 10 là nón bảo hộ thật; còn lại là mũ
lưỡi trai, mũ nồi, mũ len, có cả đầu trần. Huấn luyện trên nhãn đó thì mô hình sẽ học rằng đội
mũ lưỡi trai là an toàn.

Xếp các mẫu theo độ tin cậy của mô hình thầy, 10 mẫu mỗi dải:

| Độ tin cậy của mô hình thầy | Là nón bảo hộ thật |
|---|---|
| 0,50–0,70 | khoảng 1/10 |
| 0,70–0,85 | khoảng 6/10 |
| 0,85–0,90 | 10/10 |

Từ đó có quy tắc ba ngả: từ 0,85 trở lên là `hardhat`; dưới 0,25 là `no_hardhat`; nằm giữa thì
**bỏ cả ảnh** thay vì đoán. Quy tắc này bỏ 1 331 ảnh FPI-Det (5,8 %) và chỉ còn 38 đầu được
gán `hardhat`; xem lại 16 mẫu thì 15 đúng.

Lỗi thứ hai: cột khói trong ảnh D-Fire bị gọi là nón. Cách chặn là một điều kiện hình học: hộp
đầu do mô hình thầy vẽ chỉ được giữ khi tâm của nó nằm ở nửa trên của một hộp người.

Bài học ở đây không nằm ở con số 0,85. Con số đó chỉ có được nhờ mở ảnh ra xem theo từng dải
độ tin cậy, trước khi tốn tám giờ huấn luyện.

Bộ dữ liệu sau khi gộp có 63 820 ảnh, chia theo đúng split gốc của từng nguồn: 47 673 ảnh
train, 7 556 val, 8 532 test. Chia theo nguồn gốc quan trọng hơn chia ngẫu nhiên: các khung
hình từ cùng một video mà rơi vào cả train lẫn test thì điểm đánh giá sẽ cao giả.

## 4. Kiểm tra định dạng: việc nên làm trước, chúng tôi làm sau

Ba ngày sau khi huấn luyện, chúng tôi viết một script kiểm tra bộ dữ liệu theo một chuẩn cố
định và chạy nó trên bộ đã gộp. Nó tìm thấy:

| Lỗi | Số lượng |
|---|---|
| Hộp tràn ra ngoài ảnh | 1 504 |
| Ảnh trùng trong cùng split | 58 |
| Ảnh trùng giữa hai split | 1 |
| Hộp không có diện tích | 21 |
| Hộp lặp lại | 1 |

Ảnh trùng đã được công cụ huấn luyện tự bỏ từ trước, nên số ảnh không đổi. Các hộp tràn thì
đã đi vào lần huấn luyện. Chúng tôi chưa huấn luyện lại trên bản đã sửa, nên chưa biết việc
sửa này thay đổi điểm số bao nhiêu. Lần sau, script kiểm tra sẽ chạy trước khi import.

Kiểm tra định dạng không nói gì về nội dung nhãn. Phần phân tích lỗi bên dưới cho thấy Hard Hat
Workers bỏ sót nhiều đầu trần trong đám đông, còn FPI-Det bỏ sót một số điện thoại.

## 5. Huấn luyện

| | |
|---|---|
| Kiến trúc | YOLO26-s (khoảng 10 triệu tham số), khởi tạo từ trọng số COCO |
| Ảnh vào | 640 px |
| Batch / worker nạp dữ liệu | 16 / 4 |
| Tối ưu | SGD, lr 0,01, momentum 0,937, weight decay 0,0005, lịch cosine, FP16 |
| Epoch | 50, dừng sớm nếu mAP50-95 trên val không tăng sau 12 epoch |
| Máy | laptop RTX 4060 8 GB; 9,9 phút mỗi epoch, tổng 8 giờ 14 phút |

| Epoch | 1 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| mAP50 (val) | 0,695 | 0,798 | 0,821 | 0,829 | 0,839 | 0,845 |
| mAP50-95 (val) | 0,424 | 0,516 | 0,547 | 0,558 | 0,569 | 0,577 |

Điểm vẫn tăng nhẹ ở epoch cuối (khoảng +0,0005 mỗi epoch), nên bản tốt nhất là epoch 50.
Huấn luyện lâu hơn có thể còn tăng một chút; chưa thử.

Một chi tiết vận hành: dùng 8 worker thì bộ nhớ của tiến trình lên khoảng 10 GB và đẩy các
ứng dụng khác của máy ra swap, trong khi 4 worker cho cùng tốc độ (5,4 bước mỗi giây, GPU
97 %). Ultralytics nhân đôi số worker khi validate và mỗi worker giữ một bản sao danh sách
nhãn, nên bộ nhớ tăng theo số worker.

## 6. Đánh giá: một con số mAP là không đủ

Trên tập test gộp, mô hình đạt mAP50 0,880. Con số này lạc quan, vì phần lớn nhãn người và
một phần nhãn điện thoại trong tập đó do mô hình thầy vẽ. Ở những lớp ấy, mAP đo độ giống mô
hình thầy nhiều hơn là độ đúng.

Vì vậy chúng tôi chấm theo từng nguồn, và mỗi nguồn chỉ chấm những lớp nó có nhãn người vẽ:

| Nguồn | Lớp | Số hộp | Precision | Recall | AP50 |
|---|---|---|---|---|---|
| D-Fire | lửa | 2 875 | 0,713 | 0,644 | 0,722 |
| D-Fire | khói | 2 311 | 0,805 | 0,778 | 0,828 |
| Hard Hat Workers | có nón | 4 479 | 0,918 | 0,918 | 0,944 |
| Hard Hat Workers | không nón | 1 038 | 0,898 | 0,901 | 0,934 |
| FPI-Det | điện thoại | 1 102 | 0,888 | 0,824 | 0,879 |
| Construction-PPE | người | 481 | 0,950 | 0,906 | 0,955 |
| Construction-PPE | không nón | 179 | 0,835 | 0,592 | 0,667 |

Bảng này lộ ra hai điều mà con số gộp che mất. Lửa có AP theo hộp thấp nhất. Và trên ảnh công
trường chụp rộng, mô hình bỏ sót 4 trên 10 đầu không nón.

Cách nhìn thứ ba sát với cách dùng nhất: tính theo ảnh. Ảnh có sự việc thì có cảnh báo không,
ảnh không có thì có báo nhầm không. Bảng ở đầu bài là kết quả theo cách này, ở ngưỡng 0,35.
Lửa có AP theo hộp chỉ 0,72 nhưng 85 % ảnh có lửa vẫn được báo. Lý do là cùng một đám cháy, có
ảnh người gán vẽ một hộp, có ảnh vẽ nhiều hộp; mô hình vẽ khác cách chia đó thì bị tính sai dù
đã thấy lửa.

## 7. Phân tích lỗi: ba phát hiện thay đổi cách triển khai

**Điểm tin cậy thấp hơn thực tế.** Trong các hộp mô hình chấm 0,3–0,4, có 55–62 % là đúng; ở
0,6–0,7 là 88–95 %. Phần lớn vật bị "bỏ sót" thật ra mô hình có thấy, chỉ là điểm nằm dưới
ngưỡng: với lửa, 889 hộp thấy nhưng dưới ngưỡng so với 442 hộp không thấy. Một ngưỡng chung
0,35 vì vậy quá cao cho lửa.

| Cảnh báo (bắt được / báo nhầm) | Ngưỡng 0,2 | 0,25 | 0,3 | 0,35 | 0,5 |
|---|---|---|---|---|---|
| Lửa | 95 % / 1,2 % | 92 % / 0,9 % | 90 % / 0,7 % | 85 % / 0,5 % | 66 % / 0,1 % |
| Khói | 93 % / 4,8 % | 91 % / 4,0 % | 88 % / 3,3 % | 84 % / 2,7 % | 69 % / 1,5 % |
| Không nón, ảnh gần | 98 % / 1,0 % | 97 % / 0,9 % | 96 % / 0,9 % | 95 % / 0,8 % | 91 % / 0,6 % |
| Điện thoại | 88 % / 11,8 % | 86 % / 9,6 % | 84 % / 8,0 % | 82 % / 6,3 % | 72 % / 3,8 % |

Bỏ sót lửa đắt hơn báo nhầm, nên bản triển khai dùng ngưỡng riêng từng lớp: lửa 0,2, khói
0,25, không nón 0,3, các lớp còn lại 0,35.

**Vật nhỏ là nguồn bỏ sót lớn nhất.** Tỉ lệ bắt được theo kích thước vật trong ảnh đưa vào
mạng:

| Lớp | dưới 16 px | 16–32 px | 32–64 px | trên 64 px |
|---|---|---|---|---|
| Không nón (Hard Hat Workers) | 0 % | 67 % | 88 % | 93–96 % |
| Người (Construction-PPE) | 14–41 % | 77 % | 89 % | 100 % |
| Lửa (D-Fire) | 6–27 % | 47 % | 62 % | 69–75 % |

Muốn kết luận về nón một cách tin được, đầu phải rộng từ 32 px trong ảnh đưa vào mạng. Với
camera 1920 px góc ngang 90° thu về 640 px, điều đó tương ứng người đứng cách camera khoảng
2,5 m (tính theo hình học, chưa đo trên camera thật). Camera bao quát cả công trường không đủ
điểm ảnh cho bài toán nón nếu đưa cả khung hình vào mạng một lần.

Chạy thẳng ở 1280 px không phải lời giải chung. Nó giúp ảnh chụp rộng (AP50 lớp không nón trên
Construction-PPE từ 0,667 lên 0,760) nhưng làm xấu ảnh gần (khói trên D-Fire từ 0,828 xuống
0,675), vì mô hình được huấn luyện ở 640 px. Hướng hợp lý hơn là hai bước: tìm người trên cả
khung hình, rồi cắt vùng người ở độ phân giải gốc để xét nón và điện thoại. Việc này chưa làm.

**Nhiều "báo nhầm" là lỗi của nhãn.** Xem 48 ca báo nhầm điểm cao nhất mỗi lớp: khoảng một phần
ba ca điện thoại là điện thoại thật mà bộ dữ liệu không gán; gần như toàn bộ ca "không nón" trên
Hard Hat Workers là đầu trần thật bị bỏ sót khi gán. Độ chính xác thật cao hơn con số đo được.
Phần báo nhầm thật sự của lớp điện thoại là vật cầm tay: ly nước, chai, ví, giấy.

## 8. Giới hạn

- Mọi con số đo trên ảnh của bốn bộ dữ liệu công khai. Chưa có số nào từ camera công trường
  thật, và chưa có số theo sự kiện trên video (cảnh báo nhầm mỗi giờ, tỉ lệ sự kiện bị sót).
- Không có ảnh đêm, hồng ngoại, mưa, ngược sáng trong tập đánh giá.
- Nón lá, mũ vải, khăn trùm ở công trường Việt Nam chưa có trong dữ liệu.
- Nón màu tối nhìn từ xa dễ bị gọi là không nón; đầu hói và tóc bạc có khi bị gọi là có nón.
- Mô hình báo mọi đầu trần, kể cả người đi đường ngoài hàng rào. Triển khai thật cần vùng quan
  tâm theo camera và theo vết để mỗi người chỉ sinh một cảnh báo.
- Phát hiện lửa bằng camera là cảnh báo sớm bổ sung, không thay đầu báo cháy theo quy chuẩn.
- Ultralytics dùng giấy phép AGPL-3.0; Hard Hat Workers không ghi giấy phép rõ ràng. Cần xem
  lại cả hai trước khi dùng thương mại.

## 9. Điều chúng tôi sẽ làm lại y như vậy, và điều sẽ làm khác

Làm lại y như vậy:

1. Gán nhãn chéo thay vì gộp thẳng, và bỏ ảnh khi mô hình thầy không chắc.
2. Xem mẫu theo từng dải độ tin cậy trước khi huấn luyện.
3. Chấm theo nguồn, chỉ trên nhãn người vẽ, và chấm thêm theo cảnh báo ở mức ảnh.
4. Chọn ngưỡng riêng từng lớp từ đường cong bắt được / báo nhầm.

Làm khác:

1. Chạy script kiểm tra định dạng trước khi huấn luyện, không phải sau.
2. Thu vài giờ video từ camera sẽ dùng ngay từ đầu, để có thước đo theo sự kiện.
3. Thêm ảnh âm khó (vật cầm tay, đầu hói, nón tối màu, đèn, hoàng hôn, tia hàn) trước lần
   huấn luyện tiếp theo.

Bài 2 kể tiếp việc đưa mô hình này lên Jetson Orin Nano: chọn đúng đầu ra khi xuất ONNX,
TensorRT, và cách chứng minh bản trên thiết bị cho ra đúng kết quả của bản trên máy phát triển.
