# Nghiên cứu: calib camera để tính khoảng cách tới vật thể

Ngày 2026-12-09. Đây là tài liệu nghiên cứu: **chưa có phần nào được xây vào nền tảng**, và
chưa có phép đo nào trên camera thật. Các bảng sai số là mô phỏng
([`scripts/distance_study.py`](../scripts/distance_study.py)), có dùng sai số khung đo được từ
mô hình an toàn công trường.

## Khuyến nghị

Với camera giám sát **cố định**, dùng **hình học mặt đất**: calib camera một lần, rồi lấy điểm
chân của khung người chiếu xuống mặt đất để ra vị trí tính bằng mét. Không cần thêm mô hình,
không tốn thêm thời gian chạy, và sai số tính trước được.

| Nhu cầu | Cách nên dùng | Sai số dự kiến |
|---|---|---|
| Người cách camera bao xa; người cách vùng nguy hiểm, cách đám cháy bao xa | Hình học mặt đất (mục 3) | Khoảng 0.2–0.7 m trong 20 m; tăng nhanh sau 30 m |
| Vật không chạm đất, hoặc chân bị che | Kích thước đã biết (mục 4) | Khoảng 5–10 % khoảng cách |
| Cảnh không có mặt đất phẳng, camera di động | Mô hình ước lượng độ sâu từ một ảnh (mục 5) | Cỡ 10 % trở lên, không bảo đảm |
| Cần chính xác cỡ centimet | Camera stereo, LiDAR hoặc ToF (mục 6) | Tuỳ thiết bị |

Thứ tự làm: calib nội → calib mặt đất bằng 4–8 điểm đo bằng thước → kiểm tra bằng người đứng
ở mốc đã đo → mới tin con số.

Hình học mặt đất cho **vị trí trên mặt bằng**, nên khoảng cách giữa hai vật bất kỳ (người và
đám cháy, người và xe nâng) cũng tính được, không chỉ khoảng cách tới camera.

## 1. Một camera đo được gì

Một ảnh chỉ cho biết **hướng** của tia sáng tới mỗi pixel, không cho biết vật nằm ở đâu trên
tia đó. Muốn có khoảng cách phải thêm một thông tin:

- vật **đứng trên mặt đất** mà ta biết mặt đất nằm đâu so với camera (hình học mặt đất);
- vật có **kích thước thật đã biết** (người cao khoảng 1.7 m, nón rộng khoảng 0.25 m);
- một mô hình đã **học** cách đoán độ sâu từ hình dạng cảnh;
- một **cảm biến thứ hai** (stereo, LiDAR).

Cả bốn cách đều cần biết camera đổi hướng tia thành pixel thế nào. Đó là calib nội.

## 2. Calib nội (intrinsics): làm một lần cho mỗi camera

Kết quả cần có: tiêu cự `f` tính bằng pixel, tâm ảnh `(cx, cy)`, và hệ số méo ống kính.

| Cách | Khi nào dùng | Độ chính xác |
|---|---|---|
| **Bàn cờ hoặc ChArUco + OpenCV** (`cv2.calibrateCamera`; ống kính rất rộng dùng `cv2.fisheye`) | Cầm được camera, hoặc mang được bảng tới trước camera đã lắp | Tốt nhất. Sai số chiếu lại nên dưới 0.5 px |
| **Thông số nhà sản xuất**: `f = W / (2·tan(HFOV/2))` | Không calib được; ống kính ít méo | Vài phần trăm. Không có hệ số méo |
| **Ước lượng từ một ảnh** bằng mô hình (ví dụ GeoCalib, ECCV 2024: cho tiêu cự và hướng trọng lực) | Chỉ có ảnh, không tới được camera | Kém hơn bàn cờ. Dùng để khởi tạo hoặc kiểm tra chéo |

Cách làm với bàn cờ:

- 20–30 ảnh, bảng phủ **mọi vùng của khung hình** kể cả bốn góc, nghiêng nhiều hướng. Méo ống
  kính mạnh nhất ở góc, không có ảnh ở góc thì hệ số méo sai.
- Calib ở **đúng độ phân giải và mức zoom** sẽ dùng. Đổi độ phân giải thì `f`, `cx`, `cy` đổi
  theo tỉ lệ; đổi zoom thì phải calib lại. Camera PTZ và camera tự lấy nét cần xử lý riêng.
- Camera giám sát thường có ống kính rộng, méo rõ. **Khử méo toạ độ trước** (`cv2.undistortPoints`)
  rồi mới áp các công thức bên dưới. Chỉ cần khử méo vài điểm của khung, không cần khử méo cả
  ảnh, nên không tốn thời gian.

## 3. Hình học mặt đất: cách chính

Biết mặt đất nằm đâu so với camera thì mỗi pixel dưới đường chân trời ứng với đúng một điểm
trên mặt đất. Điểm giữa cạnh dưới của khung người là chỗ chân chạm đất.

Với camera cao `H` mét, chúc xuống một góc `θ`, người ở giữa khung hình có chân ở hàng pixel `v`:

```
D = H / tan(θ + atan((v − cy) / f))
```

Điểm bất kỳ (lệch trái phải, camera có nghiêng ngang) dùng cùng nguyên lý: xem hàm
`ground_point` trong script. Script chiếu 6 000 điểm mặt đất lên ảnh rồi tính ngược lại, sai
lệch lớn nhất 10⁻¹³ m, tức công thức và mã khớp nhau.

### Calib mặt đất: ba cách

| Cách | Cần gì | Nhận xét |
|---|---|---|
| **Homography từ điểm mốc** (khuyến nghị) | 4 điểm trở lên trên mặt đất, đo toạ độ bằng thước dây hoặc máy đo laser; nên 6–8 điểm rải khắp vùng quan tâm, cả gần lẫn xa | `cv2.findHomography` cho thẳng phép đổi pixel → mét. Không cần biết `H`, `θ`. Tự kiểm tra được: điểm thừa cho biết sai số |
| **Đo `H` và `θ`** | Thước đo chiều cao; góc chúc đo bằng thước đo góc, hoặc suy từ đường chân trời trong ảnh | Nhanh nhưng `θ` khó đo chính xác tới 1°, mà 1° đã là sai số lớn (bảng dưới) |
| **Tự calib từ người đi lại** | Vài phút video có người đi; giả định chiều cao trung bình | Không cần ra hiện trường. Nhiễu hơn hai cách trên. Hướng nghiên cứu đã có từ lâu (Liu, Collins, Liu, BMVC 2011; Huang và cộng sự, CVPR 2016). Hợp để **kiểm tra chéo** và phát hiện camera bị lệch sau này |

Mặt đất phải **gần phẳng** trong vùng quan tâm. Công trường có dốc, hố, giàn giáo nhiều tầng:
chia thành từng vùng phẳng, mỗi vùng một homography; người đứng trên giàn giáo sẽ bị tính sai
nếu dùng mặt đất tầng trệt.

### Sai số: mô phỏng

Camera 1920×1080, góc ngang 90° (`f` = 960 px), người cao 1.7 m ở giữa khung hình. Sai số
(mét) do **một** nguyên nhân:

| Camera | Khoảng cách | Người cao (px) | Góc chúc sai 1° | Chiều cao camera sai 5 % | Tiêu cự sai 3 % | Mép dưới khung (mô hình) |
|---|---|---|---|---|---|---|
| Cao 4 m, chúc 15° | 5 m | 256 | 0.18 | 0.25 | 0.11 | 0.09 |
| | 10 m | 149 | 0.49 | 0.50 | 0.10 | 0.18 |
| | 20 m | 81 | 1.67 | 1.00 | 0.19 | 0.35 |
| | 30 m | 55 | 3.53 | 1.50 | 0.83 | 0.53 |
| | 50 m | 34 | 9.01 | 2.50 | 3.06 | 0.87 |
| Cao 8 m, chúc 25° | 10 m | 112 | 0.35 | 0.50 | 0.14 | 0.09 |
| | 20 m | 73 | 0.97 | 1.00 | 0.09 | 0.18 |
| | 30 m | 54 | 1.97 | 1.50 | 0.59 | 0.27 |
| | 50 m | 35 | 5.04 | 2.50 | 2.35 | 0.44 |

Cột cuối dùng sai số thật của mô hình: trên 425 khung người có nhãn người vẽ
(Construction-PPE, ảnh vào 640 px), mép dưới khung lệch trung bình 0.2 % và độ lệch chuẩn
4.1 % chiều cao khung.

Ba điều rút ra:

- **Góc chúc là nguồn sai số lớn nhất**, và sai số tăng theo bình phương khoảng cách:
  `ΔD ≈ (D² + H²) / H × Δθ`. Vì vậy nên calib bằng điểm mốc thay vì đo góc bằng tay.
- **Camera đặt cao thì chính xác hơn**: cùng 30 m, sai 1° gây lệch 3.5 m ở camera 4 m nhưng
  2.0 m ở camera 8 m.
- **Sai số của khung detect là nhỏ** so với sai số calib trong tầm 30 m.

Gộp mọi nguồn (góc chúc ±0.5°, chiều cao camera ±2 %, tiêu cự ±2 %, sai số khung của mô
hình; 20 000 lần thử), sai số giữa và mức mà 90 % trường hợp nằm trong:

| Camera | Khoảng cách | Mặt đất | Kích thước đã biết (người đứng thẳng) |
|---|---|---|---|
| Cao 4 m, chúc 15° | 5 m | 0.12 m (90 %: 0.30 m) | 0.53 m (0.98 m) |
| | 10 m | 0.25 m (0.62 m) | 0.48 m (1.18 m) |
| | 20 m | 0.73 m (1.75 m) | 0.93 m (2.25 m) |
| | 30 m | 1.48 m (3.67 m) | 1.47 m (3.43 m) |
| | 50 m | 4.11 m (10.20 m) | 2.65 m (6.07 m) |
| Cao 8 m, chúc 25° | 10 m | 0.20 m (0.49 m) | 0.64 m (1.48 m) |
| | 20 m | 0.46 m (1.12 m) | 0.98 m (2.35 m) |
| | 30 m | 0.88 m (2.16 m) | 1.63 m (3.76 m) |
| | 50 m | 2.29 m (5.61 m) | 4.29 m (8.01 m) |

Mặt đất tốt hơn rõ trong 20 m. Với camera thấp nhìn xa (4 m, trên 30 m) hai cách ngang nhau
rồi kích thước đã biết tốt hơn, vì tia nhìn gần như song song mặt đất. Mức ±0.5° là giả định
cho calib bằng điểm mốc làm cẩn thận; **phải đo lại ở hiện trường**.

### Khi nào hình học mặt đất sai

- **Chân bị che** (sau vật liệu, sau người khác, bị cắt ở mép ảnh): mép dưới khung không còn là
  chân, khoảng cách bị tính **gần hơn** thật. Nhận biết: khung thấp bất thường so với chiều cao
  người ở vị trí đó. Khi đó chuyển sang dùng điểm đầu với chiều cao giả định, hoặc kích thước
  đã biết.
- **Người không đứng**: cúi, ngồi, leo thang. Chân vẫn đúng nếu còn chạm đất.
- **Chạy mô hình ở 1280 px trên ảnh có người lớn**: khung bị cắt cụt (mép dưới lệch trung bình
  6.7 %, độ lệch chuẩn 12.5 %; ở 640 px là 0.2 % và 4.1 %). Lấy vị trí người từ lần chạy
  640 px.
- **Vật không chạm đất**: lửa trên mái, điện thoại trên tay. Gán vị trí theo người đang cầm,
  hoặc theo chân cột khói, hoặc chấp nhận chỉ có hướng.
- **Camera bị xê dịch** (gió, va chạm, bảo trì): calib hết đúng mà không ai biết. Cần kiểm tra
  định kỳ bằng vài điểm mốc cố định trong ảnh.

## 4. Kích thước đã biết: cách dự phòng

```
Z = f × S / s        S: kích thước thật (m), s: kích thước trong ảnh (px)
```

Không cần calib mặt đất, chỉ cần `f`. Sai số tương đối bằng tổng sai số tương đối của `S` và
`s`:

- Người trưởng thành cao 1.55–1.85 m: riêng giả định 1.70 m đã lệch tới ±9 %.
- Khung người của mô hình: chiều cao lệch chuẩn 4.9 % (đo trên 425 khung).
- Người cúi hoặc ngồi thì sai hẳn. Camera nhìn từ trên xuống thì người bị thu ngắn, phải bù
  theo góc nhìn (trong mô phỏng đã bù bằng góc chúc đã biết; không bù thì lệch thêm).
- Dùng nón (rộng khoảng 0.25 m, ít thay đổi hơn chiều cao người) thì `S` ổn định hơn, nhưng
  nón chỉ vài chục pixel nên sai 2 px đã là 5–10 %.

Dùng khi chân bị che hoặc vật không chạm đất, và để **kiểm tra chéo**: hai cách lệch nhau nhiều
là dấu hiệu chân bị che hoặc calib hỏng.

## 5. Mô hình ước lượng độ sâu từ một ảnh

Các mô hình nền tảng gần đây đoán độ sâu tính bằng mét cho từng pixel từ một ảnh: Depth
Anything (V2, 3), Depth Pro (Apple), UniDepth V2, Metric3D v2, MoGe-2. Một số tự đoán luôn
tiêu cự.

| | Hình học mặt đất | Mô hình độ sâu |
|---|---|---|
| Cần calib | Có | Không bắt buộc (cho tiêu cự thì tốt hơn) |
| Sai số | Tính trước được, vài % trong 20 m | Sai số tương đối thường cỡ 10 % hoặc hơn trên cảnh mới; **không có bảo đảm** cho một cảnh cụ thể |
| Chi phí chạy | Gần như bằng 0 | Thêm một mạng lớn cho mỗi khung hình |
| Vật không chạm đất, mặt đất không phẳng | Không xử lý được | Xử lý được |

Số liệu tham khảo: một bài đánh giá năm 2026 trên Jetson AGX Orin ghi Depth Anything 3
Metric-L có sai số tương đối 12.3 % ở ảnh 350×504, và kết quả đổi mạnh theo độ phân giải ảnh
vào (Metric3D v2-S từ 60 % lên 133 % khi tăng gấp đôi cạnh ảnh). Chưa đọc toàn văn bài này để
biết họ đo trên dữ liệu nào, và chưa chạy thử mô hình nào trong số này. Một bài khác ghi mô hình
tốt nhất **thay đổi theo từng bộ dữ liệu**.

Vai trò hợp lý với camera cố định: **bổ sung**, không thay hình học. Hai cách dùng đáng thử:

- Lấy độ sâu **tương đối** từ mô hình, rồi dùng vài điểm mặt đất đã calib để quy ra mét. Cách
  này sửa được sai lệch tỉ lệ của mô hình và cho độ sâu của vật không chạm đất.
- Chạy mô hình **một lần** trên ảnh nền của mỗi camera để dựng bản đồ độ sâu của cảnh (tường,
  giàn giáo, tầng), không chạy trên từng khung hình.

**Giấy phép** của từng mô hình và từng cỡ trọng số khác nhau, có bản chỉ cho phi thương mại.
Chưa kiểm tra; phải xem file giấy phép trong kho chính thức trước khi chọn.

## 6. Khi cần chính xác hơn

| Thiết bị | Tầm và sai số điển hình | Ghi chú |
|---|---|---|
| Camera stereo | Sai số tăng theo bình phương khoảng cách; tốt trong 10–20 m với hai ống kính cách nhau 10–20 cm | Cần calib cặp camera; kém trong tối và trên bề mặt trơn |
| LiDAR | Centimet, tới hàng chục hoặc hàng trăm mét | Đắt hơn; phải calib LiDAR với camera để ghép với khung detect |
| ToF / camera độ sâu | Centimet, vài mét | Trong nhà, tầm ngắn; yếu ngoài nắng |

Các con số trong bảng này là hiểu biết chung về loại thiết bị, không phải số đo trong nghiên cứu này. Chỉ
đáng cân nhắc khi bài toán cần sai số dưới 10 cm, ví dụ khoảng cách an toàn tới máy đang chạy.

## 7. Đề xuất đưa vào nền tảng

Chưa xây. Phạm vi đề xuất, theo thứ tự:

1. **Hồ sơ camera** (một file JSON cho mỗi camera): độ phân giải, `K`, hệ số méo, homography
   mặt đất, ngày calib, sai số kiểm tra.
2. **Trang "Camera Calibration"**:
   - tải lên 20–30 ảnh bàn cờ → `K`, hệ số méo, sai số chiếu lại, ảnh độ phủ để thấy vùng nào
     của khung hình chưa có bàn cờ;
   - hoặc nhập góc nhìn của nhà sản xuất khi không calib được;
   - bấm chọn điểm mốc trên ảnh camera và nhập toạ độ mét → homography, kèm sai số của từng
     điểm;
   - **vẽ lưới mét lên ảnh** để người dùng nhìn là biết calib đúng hay sai.
3. **Dùng hồ sơ trong suy luận**: mỗi khung người có thêm vị trí (x, y) tính bằng mét và khoảng
   cách tới camera; vùng quan tâm vẽ theo mét; quy tắc theo khoảng cách (người trong bán kính
   N mét quanh đám cháy, quanh máy).
4. **Kiểm tra tại chỗ**: một người đứng lần lượt ở 5–10 mốc đã đo; nền tảng báo sai số từng
   mốc. Không qua bước này thì không tin con số.
5. **Theo dõi lệch camera**: so vị trí vài điểm mốc cố định mỗi ngày.

Bước 1–3 không cần mô hình mới và không cần GPU. Mô hình độ sâu (mục 5) để sau, khi đã có số
đo thật cho thấy hình học không đủ.

## 8. Cần biết trước khi làm

- **Khoảng cách dùng để làm gì**, và sai số bao nhiêu thì chấp nhận được. "Người vào vùng
  cấm" chịu được sai 1 m; "cách máy đang chạy dưới 2 m" thì không.
- Camera **cố định hay PTZ**; có zoom, có tự lấy nét không.
- **Tầm xa nhất** cần đo, và chiều cao lắp camera. Hai con số này quyết định sai số (bảng mục 3).
- Mặt bằng **phẳng hay nhiều tầng**.
- Có **ra hiện trường đo điểm mốc** được không. Nếu không, phải dựa vào tự calib từ người đi
  lại và chấp nhận sai số lớn hơn.

## Nguồn

- [Which Depth Estimator for Jetson AGX Orin? A 2026 Benchmark of Monocular and Stereo Methods](https://arxiv.org/pdf/2610.27199)
- [Survey on Monocular Metric Depth Estimation](https://arxiv.org/pdf/2501.11841)
- [MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details](https://arxiv.org/pdf/2507.02546)
- [Depth Pro: Sharp Monocular Metric Depth in Less Than a Second](https://arxiv.org/pdf/2410.02073)
- [FoundationGeo: Learning Spatial Pixel-Wise Fields for Monocular Metric Geometry](https://arxiv.org/pdf/2607.11588)
- [GeoCalib: Learning Single-image Calibration with Geometric Optimization](https://arxiv.org/abs/2409.06704) và [mã nguồn](https://github.com/cvg/GeoCalib)
- [Liu, Collins, Liu: Surveillance Camera Autocalibration based on Pedestrian Height Distributions (BMVC 2011)](https://www.bmva-archive.org.uk/bmvc/2011/proceedings/paper117/paper117.pdf)
- [Huang và cộng sự: Camera Calibration from Periodic Motion of a Pedestrian (CVPR 2016)](https://openaccess.thecvf.com/content_cvpr_2016/papers/Huang_Camera_Calibration_From_CVPR_2016_paper.pdf)

Phần OpenCV (bàn cờ, `findHomography`, `undistortPoints`) và bảng thiết bị ở mục 6 viết theo
hiểu biết chung, không kèm nguồn tra cứu trong lần nghiên cứu này.
