import { useState, type ReactNode } from "react";
import { Link as RouterLink, useNavigate, useParams } from "react-router-dom";
import { Alert, Box, Button, Chip, LinearProgress, Link, Paper, Radio, Typography } from "@mui/material";
import CheckIcon from "@mui/icons-material/CheckCircle";
import { Cols, Loading, Page, Panel } from "../components/common";
import {
  ActivationPlayground, BackpropPlayground, BatchNormPlayground, ConvPlayground, IoUPlayground, LossPlayground, OptimizerPlayground,
  OverfitPlayground, PoolingPlayground, QuantizationPlayground, ReceptiveField,
} from "../components/lab";
import { useApi } from "../hooks";
import { api } from "../services/api";

interface Quiz { q: string; options: string[]; answer: number; why: string }
interface Topic {
  id: string; title: string; path: string; summary: string; text: string[]; points: string[];
  widget?: (onRun: (note: string) => void) => ReactNode; widgetTitle?: string;
  second?: () => ReactNode; secondTitle?: string;
  links?: { to: string; label: string }[]; quiz: Quiz[];
}
type Progress = Record<string, { read?: boolean; quiz?: { score: number; total: number; best: number }; experiments?: { at: string; note: string }[] }>;

const PATHS = ["Nền tảng", "Mạng tích chập", "Huấn luyện", "Bài toán thị giác", "Triển khai nhúng"];

const TOPICS: Topic[] = [
  { id: "nn-basics", path: "Nền tảng", title: "1. Mạng nơ-ron cơ bản",
    summary: "Neuron, tầng, forward pass, và vì sao cần hàm phi tuyến.",
    text: [
      "Một neuron tính tổng có trọng số của các đầu vào rồi đưa qua một hàm kích hoạt: y = f(w·x + b). Một tầng là nhiều neuron cùng nhận một đầu vào; một mạng là nhiều tầng nối tiếp, đầu ra tầng này là đầu vào tầng sau.",
      "Nếu bỏ hàm kích hoạt, nhiều tầng tuyến tính nối nhau vẫn chỉ là một phép tuyến tính, nên mạng không biểu diễn được quan hệ cong. Hàm phi tuyến là thứ cho mạng sâu sức biểu diễn.",
      "Huấn luyện là tìm w và b sao cho hàm mất mát (loss) trên dữ liệu nhỏ nhất. Thí nghiệm bên dưới là mạng nhỏ nhất có đủ các thành phần: hai trọng số, một ReLU, một loss.",
    ],
    points: ["Tham số = trọng số + bias; siêu tham số (learning rate, số tầng…) do người chọn.", "Forward pass tính đầu ra; backward pass tính gradient.", "Không có phi tuyến thì sâu bao nhiêu cũng chỉ là một tầng tuyến tính."],
    widget: () => <BackpropPlayground />, widgetTitle: "Thí nghiệm: mạng 2 tầng nhỏ nhất",
    quiz: [
      { q: "Ba tầng tuyến tính nối nhau, không có hàm kích hoạt, tương đương với gì?", options: ["Một mạng sâu 3 tầng đầy đủ sức biểu diễn", "Một tầng tuyến tính duy nhất", "Một hàm bậc ba"], answer: 1, why: "Tích của các ma trận là một ma trận: W₃(W₂(W₁x)) = (W₃W₂W₁)x." },
      { q: "Trong thí nghiệm, khi z ≤ 0 thì ∂L/∂w₁ bằng bao nhiêu?", options: ["Bằng ∂L/∂w₂", "0", "Vô cùng"], answer: 1, why: "ReLU′(z) = 0 khi z ≤ 0, nên gradient không đi qua được." },
    ] },
  { id: "cnn-basics", path: "Mạng tích chập", title: "2. CNN cơ bản",
    summary: "Vì sao ảnh cần tích chập thay vì tầng fully-connected.",
    text: [
      "Ảnh 224×224×3 có 150 528 giá trị. Một tầng fully-connected 1 000 neuron trên ảnh đó cần 150 triệu trọng số, và phải học lại cùng một đặc trưng ở mỗi vị trí.",
      "Tầng tích chập dùng một kernel nhỏ (ví dụ 3×3) trượt khắp ảnh. Hai hệ quả: chia sẻ trọng số (cùng một bộ phát hiện cạnh dùng cho mọi vị trí) và kết nối cục bộ (mỗi đầu ra chỉ phụ thuộc một vùng nhỏ). Số tham số không phụ thuộc kích thước ảnh.",
      "Xếp chồng nhiều tầng thì vùng nhìn (receptive field) lớn dần: tầng đầu thấy cạnh và màu, tầng giữa thấy hoạ tiết và bộ phận, tầng cuối thấy cả vật thể. Có thể xem điều này trực tiếp trong Model Debugger → Feature maps.",
    ],
    points: ["Tham số của một conv = (kernel × kernel × kênh vào + 1) × kênh ra.", "Chia sẻ trọng số → đẳng biến với dịch chuyển (vật dịch, feature map dịch theo).", "Cấu trúc điển hình: [conv → norm → activation] × N, giảm kích thước dần, cuối cùng là đầu phân loại."],
    widget: () => <ReceptiveField />, widgetTitle: "Thí nghiệm: kích thước ra và vùng nhìn của chồng tầng",
    links: [{ to: "/debugger?source=zoo:resnet18&tab=architecture", label: "Xem từng tầng của ResNet18 trong Model Debugger" }, { to: "/debugger?source=zoo:resnet18&tab=features", label: "Xem feature map của ResNet18 trên ảnh của bạn" }],
    quiz: [
      { q: "Conv 3×3, 64 kênh vào, 128 kênh ra, có bias. Bao nhiêu tham số?", options: ["73 856", "1 152", "8 192"], answer: 0, why: "(3·3·64 + 1) · 128 = 73 856. Không phụ thuộc kích thước ảnh." },
      { q: "Vì sao các tầng sâu nhận ra được vật thể lớn?", options: ["Vì kernel của chúng lớn hơn", "Vì vùng nhìn tích luỹ qua các tầng và các lần giảm kích thước", "Vì chúng có nhiều kênh hơn"], answer: 1, why: "Mỗi tầng cộng thêm (kernel − 1) × bước hiện tại vào vùng nhìn; stride làm bước tăng gấp bội." },
    ] },
  { id: "convolution", path: "Mạng tích chập", title: "3. Phép tích chập",
    summary: "Kernel làm gì với ảnh: tự sửa kernel và xem feature map.",
    text: [
      "Tại mỗi vị trí, tích chập nhân từng phần tử của kernel với điểm ảnh bên dưới rồi cộng lại. Kernel quyết định đầu ra phản ứng với cái gì: kernel Sobel X cho giá trị lớn ở nơi độ sáng thay đổi theo chiều ngang, tức là cạnh dọc.",
      "Trong CNN, các kernel không do người thiết kế mà được học bằng gradient descent. Kernel của tầng đầu trong mạng đã huấn luyện thường trông giống các bộ lọc cạnh và màu bạn thử ở đây.",
    ],
    points: ["Kernel tổng = 0 → chỉ phản ứng với thay đổi (cạnh). Tổng = 1 → giữ độ sáng trung bình.", "Đầu ra âm mang thông tin (cạnh sáng→tối khác tối→sáng); ReLU sau đó xoá phần âm.", "Mỗi kênh ra là một kernel riêng trượt trên tất cả các kênh vào."],
    widget: (onRun) => <ConvPlayground onRun={onRun} />, widgetTitle: "Convolution Playground",
    quiz: [
      { q: "Kernel [[1,1,1],[1,1,1],[1,1,1]]/9 làm gì?", options: ["Tìm cạnh", "Làm mờ (lấy trung bình vùng 3×3)", "Làm nét"], answer: 1, why: "Mỗi điểm ra là trung bình của 9 điểm lân cận." },
      { q: "Dùng Sobel X trên vùng ảnh có độ sáng đồng đều, đầu ra là gì?", options: ["Bằng độ sáng đó", "0", "Giá trị lớn nhất"], answer: 1, why: "Tổng kernel bằng 0, nên vùng không đổi cho ra 0." },
    ] },
  { id: "padding-stride", path: "Mạng tích chập", title: "4. Padding và stride",
    summary: "Điều khiển kích thước feature map.",
    text: [
      "Không có padding, kernel 3×3 làm ảnh nhỏ đi 2 điểm mỗi chiều sau mỗi tầng và các điểm ở rìa được dùng ít hơn. Padding thêm viền (thường là 0) để giữ kích thước: với kernel k lẻ, padding = (k − 1)/2 giữ nguyên kích thước khi stride = 1.",
      "Stride là bước trượt của kernel. Stride 2 giảm mỗi chiều còn một nửa, tức là giảm 4 lần số giá trị và số phép tính của các tầng sau. Nhiều mạng hiện đại dùng conv stride 2 thay cho pooling.",
      "Công thức: ra = ⌊(vào + 2·padding − kernel) / stride⌋ + 1. Hãy đổi stride và padding trong Convolution Playground và đối chiếu với công thức.",
    ],
    points: ["'same' padding: p = (k−1)/2 với stride 1.", "Stride 2 = giảm mẫu; thông tin vị trí chi tiết mất dần.", "Detection cần ảnh vào chia hết cho tổng stride của mạng (32 với YOLO)."],
    widget: (onRun) => <ConvPlayground onRun={onRun} />, widgetTitle: "Thí nghiệm: đổi stride và padding",
    second: () => <ReceptiveField />, secondTitle: "Máy tính kích thước ra",
    quiz: [
      { q: "Ảnh 32×32, conv 5×5, stride 1, padding 0. Kích thước ra?", options: ["32×32", "28×28", "27×27"], answer: 1, why: "(32 + 0 − 5)/1 + 1 = 28." },
      { q: "Ảnh 224, conv 7×7, stride 2, padding 3 (tầng đầu ResNet). Kích thước ra?", options: ["112", "109", "224"], answer: 0, why: "⌊(224 + 6 − 7)/2⌋ + 1 = 111 + 1 = 112." },
    ] },
  { id: "pooling", path: "Mạng tích chập", title: "5. Pooling",
    summary: "Giảm kích thước không cần tham số.",
    text: [
      "Pooling gom mỗi cửa sổ thành một giá trị: lớn nhất (max) hoặc trung bình (average). Nó giảm kích thước, giảm tính toán và làm đầu ra ít nhạy với dịch chuyển nhỏ.",
      "Global average pooling lấy trung bình cả feature map thành một số cho mỗi kênh. Hầu hết mạng phân loại hiện đại dùng nó trước tầng fully-connected cuối, nhờ vậy mạng nhận được ảnh vào ở nhiều kích thước.",
    ],
    points: ["Pooling không có tham số học.", "Max pooling giữ đặc trưng mạnh nhất; average làm trơn.", "Global average pooling thay cho việc flatten một feature map lớn."],
    widget: () => <PoolingPlayground />, widgetTitle: "Pooling Playground",
    quiz: [
      { q: "Max pooling 2×2 stride 2 trên feature map 56×56×64 cho ra gì?", options: ["28×28×64", "28×28×32", "56×56×32"], answer: 0, why: "Pooling chỉ giảm chiều không gian; số kênh giữ nguyên." },
    ] },
  { id: "activations", path: "Mạng tích chập", title: "6. Hàm kích hoạt",
    summary: "ReLU, SiLU, GELU… và đạo hàm của chúng.",
    text: [
      "Hàm kích hoạt quyết định hai việc: sức biểu diễn phi tuyến và cách gradient truyền ngược. Gradient qua một tầng bị nhân với đạo hàm của hàm kích hoạt tại điểm đó.",
      "Sigmoid và tanh bão hoà: đạo hàm gần 0 ở hai đầu, nên qua nhiều tầng gradient teo dần. ReLU giữ đạo hàm bằng 1 ở phía dương, là lý do chính giúp mạng sâu huấn luyện được. Các hàm trơn như SiLU, GELU thường cho kết quả nhỉnh hơn một chút với chi phí tính toán cao hơn.",
    ],
    points: ["Dead ReLU: neuron luôn nhận đầu vào âm thì không bao giờ được cập nhật.", "Model Debugger → Gradients đếm số unit không hoạt động trên một batch thật.", "Trên thiết bị nhúng, ReLU/ReLU6/Hardswish rẻ và lượng tử hoá tốt hơn SiLU/GELU."],
    widget: () => <ActivationPlayground />, widgetTitle: "Thí nghiệm: hàm và đạo hàm",
    links: [{ to: "/debugger?tab=gradients", label: "Đếm unit không hoạt động trên mô hình đã huấn luyện" }],
    quiz: [
      { q: "Đạo hàm lớn nhất của sigmoid là bao nhiêu?", options: ["1", "0.5", "0.25"], answer: 2, why: "s(1−s) đạt cực đại 0.25 tại x = 0. Mười tầng sigmoid nhân gradient với tối đa 0.25¹⁰ ≈ 10⁻⁶." },
    ] },
  { id: "batchnorm", path: "Mạng tích chập", title: "7. Batch Normalization",
    summary: "Chuẩn hoá activation theo batch để huấn luyện ổn định.",
    text: [
      "BatchNorm chuẩn hoá mỗi kênh về trung bình 0, độ lệch 1 theo thống kê của batch, rồi nhân γ và cộng β (hai tham số học được). Nhờ vậy phân bố đầu vào của mỗi tầng không trôi theo các tầng trước, cho phép dùng learning rate lớn hơn và bớt phụ thuộc vào khởi tạo.",
      "Lúc huấn luyện dùng thống kê của batch hiện tại; lúc suy luận dùng trung bình trượt đã lưu. Đây là nguồn lỗi hay gặp: quên chuyển model.eval(), hoặc batch quá nhỏ làm thống kê nhiễu.",
      "Khi triển khai, BatchNorm được gộp (fold) vào conv đứng trước, nên không tốn thêm phép tính nào.",
    ],
    points: ["Train và eval cho kết quả khác nhau — phải gọi model.eval() khi suy luận.", "Batch 1–2 ảnh: cân nhắc GroupNorm hoặc đóng băng BatchNorm.", "Conv + BN gộp thành một conv khi xuất ONNX/TensorRT."],
    widget: () => <BatchNormPlayground />, widgetTitle: "Thí nghiệm: BatchNorm trên một phân bố",
    quiz: [
      { q: "Vì sao mô hình có BatchNorm cho kết quả khác khi quên model.eval()?", options: ["Vì trọng số bị thay đổi", "Vì nó dùng thống kê của batch đang chạy thay cho thống kê đã lưu", "Vì dropout tắt"], answer: 1, why: "Ở chế độ train, μ và σ lấy từ batch hiện tại; với batch 1 ảnh thống kê đó rất nhiễu." },
    ] },
  { id: "residual", path: "Mạng tích chập", title: "8. Kết nối tắt (residual)",
    summary: "y = F(x) + x: cách ResNet huấn luyện được mạng rất sâu.",
    text: [
      "Mạng sâu thuần (plain) gặp vấn đề thoái hoá: thêm tầng làm lỗi huấn luyện tăng, không phải do overfitting mà do khó tối ưu. Khối residual cho tín hiệu một đường tắt: y = F(x) + x, tầng chỉ cần học phần chênh lệch F(x).",
      "Về gradient: ∂y/∂x = ∂F/∂x + 1. Số 1 đó cho gradient một đường đi thẳng về các tầng đầu mà không bị nhân qua hàng chục tầng. Vì vậy ResNet-50, -101 huấn luyện được, còn VGG khó vượt quá khoảng 19 tầng.",
      "Bạn có thể kiểm chứng: huấn luyện VGG16 và ResNet18 từ đầu trên cùng dataset, rồi mở Model Debugger → Gradients để so gradient ở tầng đầu.",
    ],
    points: ["Khối residual học phần dư F(x) = y − x.", "Đường tắt giữ gradient không biến mất theo độ sâu.", "Khi số kênh hoặc kích thước đổi, đường tắt dùng conv 1×1 (downsample)."],
    links: [{ to: "/debugger?source=zoo:resnet18&tab=architecture", label: "Xem các khối và tầng downsample của ResNet18" }, { to: "/train?model=resnet18", label: "Huấn luyện ResNet18" }, { to: "/train?model=vgg16", label: "Huấn luyện VGG16 để so sánh" }],
    quiz: [
      { q: "Đường tắt giúp gradient như thế nào?", options: ["Làm gradient lớn gấp đôi", "Thêm số hạng 1 vào ∂y/∂x, cho gradient một đường không bị suy giảm", "Loại bỏ nhu cầu dùng BatchNorm"], answer: 1, why: "∂(F(x)+x)/∂x = ∂F/∂x + 1." },
    ] },
  { id: "backprop", path: "Huấn luyện", title: "9. Lan truyền ngược (backpropagation)",
    summary: "Quy tắc chuỗi, từng bước, trên số thật.",
    text: [
      "Backpropagation là quy tắc chuỗi áp dụng từ loss ngược về đầu vào. Mỗi nút nhận gradient từ phía sau (∂L/∂đầu ra), nhân với đạo hàm cục bộ của chính nó, rồi chuyển tiếp về phía trước.",
      "Trong thí nghiệm, kéo các thanh trượt và theo dõi: gradient của w₂ tỉ lệ với h (đầu vào của nó); gradient của w₁ phải đi qua w₂ và ReLU. Nếu w₂ nhỏ hoặc ReLU đóng, tầng đầu nhận gradient nhỏ — đó là gradient biến mất ở dạng nhỏ nhất.",
    ],
    points: ["Gradient của một trọng số = gradient ở đầu ra của nút × đầu vào của nút.", "Một lần backward tính gradient cho mọi tham số, chi phí cỡ một lần forward.", "Gradient biến mất / bùng nổ = tích của nhiều đạo hàm cục bộ nhỏ hơn / lớn hơn 1."],
    widget: () => <BackpropPlayground />, widgetTitle: "Backpropagation từng bước",
    links: [{ to: "/debugger?tab=gradients", label: "Xem gradient từng tầng của mô hình thật" }],
    quiz: [
      { q: "Trong mạng thí nghiệm, ∂L/∂w₂ bằng gì?", options: ["∂L/∂y · h", "∂L/∂y · w₂", "∂L/∂y · x"], answer: 0, why: "y = w₂·h + b₂ nên ∂y/∂w₂ = h." },
    ] },
  { id: "gradient-descent", path: "Huấn luyện", title: "10. Gradient descent",
    summary: "Learning rate quyết định hội tụ, dao động hay phân kỳ.",
    text: [
      "Gradient chỉ hướng tăng nhanh nhất của loss; đi ngược lại một bước có độ dài tỉ lệ learning rate: w ← w − lr · ∇L. SGD dùng gradient ước lượng từ một mini-batch thay cho cả dataset, nên mỗi bước nhiễu nhưng rẻ.",
      "Learning rate quá nhỏ: hội tụ chậm. Quá lớn: nhảy qua đáy, dao động rồi phân kỳ. Trên mặt 'thung lũng hẹp', learning rate bị giới hạn bởi hướng dốc nhất, nên hướng thoải tiến rất chậm — đó là lý do cần momentum và các optimizer thích nghi.",
    ],
    points: ["Thử lr trên thang log: 1e-4, 3e-4, 1e-3, 3e-3…", "Loss tăng ngay từ đầu thường là lr quá lớn.", "Lịch lr (cosine, warm-up) cho bước lớn lúc đầu, nhỏ lúc cuối."],
    widget: () => <OptimizerPlayground />, widgetTitle: "Thí nghiệm: đi xuống trên mặt loss 2 chiều",
    quiz: [
      { q: "Trên 'thung lũng hẹp' với SGD, tăng learning rate lên 0.11 thì sao?", options: ["Hội tụ nhanh hơn", "Phân kỳ theo hướng dốc (y)", "Không đổi"], answer: 1, why: "Theo y, mỗi bước nhân y với (1 − 20·lr). Khi lr > 0.1, |1 − 20·lr| > 1 nên y lớn dần. Hãy thử." },
    ] },
  { id: "loss", path: "Huấn luyện", title: "11. Hàm mất mát",
    summary: "Cross-entropy, focal, label smoothing.",
    text: [
      "Hàm mất mát biến 'mô hình sai bao nhiêu' thành một con số có thể lấy đạo hàm. Phân loại dùng cross-entropy: −log của xác suất gán cho lớp đúng. Nó phạt nặng sự tự tin sai chỗ.",
      "Focal loss nhân thêm (1 − p)^γ để giảm đóng góp của mẫu dễ, có ích khi lớp mất cân bằng nặng hoặc trong detection, nơi nền chiếm áp đảo. Label smoothing thay đích 1/0 bằng 1−ε/ε, ngăn mô hình đẩy logit ra vô cùng và cải thiện độ tin cậy của xác suất.",
    ],
    points: ["Loss giảm không đồng nghĩa accuracy tăng: loss đo cả độ tự tin.", "Detection cộng nhiều loss: vị trí khung (box), lớp (cls), và tuỳ mô hình thêm DFL hoặc L1.", "Chọn loss theo cách sai lầm được tính giá trong ứng dụng."],
    widget: () => <LossPlayground />, widgetTitle: "Thí nghiệm: loss theo xác suất của lớp đúng",
    quiz: [
      { q: "Mô hình gán 0.01 cho lớp đúng. Cross-entropy xấp xỉ?", options: ["0.01", "4.6", "0.99"], answer: 1, why: "−ln(0.01) ≈ 4.605." },
      { q: "Focal loss với γ = 2 thay đổi gì so với cross-entropy?", options: ["Tăng trọng số mẫu dễ", "Giảm trọng số mẫu dễ (p cao)", "Bỏ hẳn mẫu khó"], answer: 1, why: "Hệ số (1−p)² gần 0 khi p gần 1." },
    ] },
  { id: "optimizers", path: "Huấn luyện", title: "12. Optimizer",
    summary: "SGD, momentum, Adam, AdamW.",
    text: [
      "Momentum cộng dồn gradient qua các bước: hướng nhất quán được tăng tốc, hướng dao động triệt tiêu nhau. Adam chia mỗi gradient cho căn của trung bình bình phương gradient gần đây, nên mỗi tham số có bước riêng và ít nhạy với tỉ lệ của gradient.",
      "AdamW tách weight decay khỏi phần thích nghi của Adam, cho regularization đúng nghĩa; đây là mặc định hợp lý khi fine-tune. SGD + momentum với lịch lr tốt vẫn thường cho kết quả tổng quát hoá tốt nhất khi huấn luyện CNN từ đầu, nhưng cần chỉnh lr kỹ hơn.",
    ],
    points: ["Điểm bắt đầu thường dùng: AdamW lr 1e-3 (từ đầu) hoặc 1e-4 (fine-tune); SGD lr 0.01–0.1, momentum 0.9.", "Adam với lr của SGD thường phân kỳ; SGD với lr của Adam thường quá chậm.", "So sánh ba optimizer trên cùng mặt loss ở thí nghiệm bên dưới."],
    widget: () => <OptimizerPlayground />, widgetTitle: "Thí nghiệm: SGD, momentum, Adam",
    links: [{ to: "/train", label: "Huấn luyện cùng cấu hình với hai optimizer, rồi so sánh ở trang Experiments" }],
    quiz: [
      { q: "Trên 'yên ngựa' bắt đầu gần y = 0, vì sao Adam thoát nhanh hơn SGD?", options: ["Adam có lr lớn hơn", "Adam chuẩn hoá theo độ lớn gradient, nên gradient rất nhỏ theo y vẫn cho bước đáng kể", "Adam bỏ qua trục x"], answer: 1, why: "Bước của Adam xấp xỉ lr · m/√v, gần như không phụ thuộc độ lớn tuyệt đối của gradient." },
    ] },
  { id: "overfitting", path: "Huấn luyện", title: "13. Overfitting và regularization",
    summary: "Huấn luyện thật và xem đường train/validation tách nhau.",
    text: [
      "Overfitting là khi mô hình khớp cả những chi tiết ngẫu nhiên của tập huấn luyện: train loss tiếp tục giảm trong khi validation loss tăng. Underfitting là khi cả hai đều cao.",
      "Thí nghiệm bên dưới huấn luyện một CNN thật. Thử lần lượt: (1) 40 ảnh, độ rộng 64 — khoảng cách train/val lớn; (2) cùng mô hình với 1 000 ảnh — khoảng cách co lại; (3) 40 ảnh thêm augmentation, dropout hoặc weight decay; (4) nhiễu nhãn 0.3 — mô hình lớn học thuộc cả nhãn sai (train accuracy cao, accuracy trên nhãn sạch thấp hơn).",
      "Trên job thật của bạn, Model Debugger → Training diagnostics đọc cùng các dấu hiệu này từ đường cong huấn luyện.",
    ],
    points: ["Thêm dữ liệu là cách chữa overfitting hiệu quả nhất; augmentation là cách rẻ nhất.", "Luôn chọn checkpoint theo validation, không theo epoch cuối.", "Tập validation phải không trùng (kể cả gần trùng) với tập train."],
    widget: (onRun) => <OverfitPlayground onRun={onRun} />, widgetTitle: "Overfitting Playground (huấn luyện thật)",
    links: [{ to: "/debugger?tab=diagnostics", label: "Chẩn đoán đường cong của một job thật" }],
    quiz: [
      { q: "Train loss giảm đều, validation loss giảm rồi tăng từ epoch 12. Nên dùng checkpoint nào?", options: ["Epoch cuối", "Epoch có validation loss (hoặc metric validation) tốt nhất", "Epoch 1"], answer: 1, why: "Sau epoch 12 mô hình khớp thêm vào đặc thù của tập train. Nền tảng lưu riêng checkpoint 'best' vì lý do này." },
      { q: "Với 30% nhãn sai, train accuracy vẫn đạt gần 100%. Điều đó cho biết gì?", options: ["Nhãn sai không ảnh hưởng", "Mô hình đủ lớn để học thuộc cả nhãn sai", "Dataset quá dễ"], answer: 1, why: "Mạng đủ dung lượng sẽ nhớ được nhãn ngẫu nhiên; accuracy trên nhãn sạch và validation mới phản ánh chất lượng thật." },
    ] },
  { id: "transfer", path: "Huấn luyện", title: "14. Transfer learning",
    summary: "Dùng lại đặc trưng đã học từ ImageNet / COCO.",
    text: [
      "Các tầng đầu của một CNN học đặc trưng chung (cạnh, hoạ tiết) dùng được cho hầu hết bài toán ảnh. Transfer learning lấy mạng đã huấn luyện trên dataset lớn, thay tầng cuối cho số lớp của bạn, rồi huấn luyện tiếp.",
      "Hai chế độ: đóng băng backbone và chỉ huấn luyện đầu phân loại (nhanh, cần ít dữ liệu, hợp khi dữ liệu giống ImageNet); hoặc fine-tune toàn bộ với learning rate nhỏ (tốt hơn khi có vài nghìn ảnh trở lên hoặc miền dữ liệu khác xa).",
      "Trên nền tảng này, ResNet18 pretrained đã đạt 86.6% validation trên CIFAR-10 rút gọn (xem báo cáo kiểm thử). Hãy huấn luyện cùng cấu hình mà không dùng pretrained rồi so hai đường cong ở trang Experiments.",
    ],
    points: ["Fine-tune dùng lr nhỏ hơn huấn luyện từ đầu khoảng 10 lần.", "Giữ đúng chuẩn hoá đầu vào (mean/std) mà trọng số pretrained đã dùng.", "Detection: bắt đầu từ trọng số COCO gần như luôn tốt hơn từ đầu."],
    links: [{ to: "/train?model=resnet18", label: "Huấn luyện ResNet18 với pretrained + freeze backbone" }, { to: "/experiments", label: "So sánh pretrained với from-scratch ở trang Experiments" }],
    quiz: [
      { q: "Có 300 ảnh cho 3 lớp vật thể thông thường. Cách bắt đầu hợp lý nhất?", options: ["ResNet50 từ đầu, lr 0.1", "Mô hình pretrained, đóng băng backbone, huấn luyện đầu phân loại", "Tự thiết kế CNN 50 tầng"], answer: 1, why: "Ít dữ liệu và miền gần ImageNet: đặc trưng có sẵn đủ tốt, chỉ cần học tầng cuối; ít tham số huấn luyện nên khó overfit." },
    ] },
  { id: "detection", path: "Bài toán thị giác", title: "15. Object detection",
    summary: "Khung, IoU, NMS, mAP.",
    text: [
      "Detection trả về danh sách (khung, lớp, độ tin cậy). Mô hình một giai đoạn như YOLO dự đoán khung trực tiếp trên lưới feature map ở vài tỉ lệ; mô hình hai giai đoạn như Faster R-CNN đề xuất vùng rồi phân loại; RT-DETR dùng transformer và không cần NMS.",
      "IoU (diện tích giao / diện tích hợp) đo độ khớp của hai khung. NMS loại các dự đoán trùng: giữ khung tin cậy nhất, bỏ các khung cùng lớp có IoU với nó vượt ngưỡng. YOLO26 học để mỗi vật thể chỉ ra một khung, nên bỏ được bước NMS.",
      "mAP50 là trung bình trên các lớp của diện tích dưới đường precision–recall, tính với ngưỡng IoU 0.5. mAP50-95 lấy trung bình trên các ngưỡng 0.5…0.95, phạt khung lệch. Trong ứng dụng cảnh báo, số cảnh báo nhầm mỗi giờ và tỉ lệ bỏ sót sự kiện quan trọng hơn mAP.",
    ],
    points: ["Nhãn YOLO: lớp cx cy w h, chuẩn hoá theo kích thước ảnh.", "Vật thể nhỏ: tăng kích thước ảnh vào có tác dụng hơn đổi kiến trúc.", "Chất lượng nhãn giới hạn chất lượng mô hình: dùng Auto Labeling → Annotation QA để kiểm nhãn."],
    widget: () => <IoUPlayground />, widgetTitle: "Thí nghiệm: IoU",
    links: [{ to: "/labeling", label: "Gán nhãn tự động rồi duyệt" }, { to: "/train?task=detection", label: "Huấn luyện YOLO" }],
    quiz: [
      { q: "Hai khung cùng kích thước, lệch nhau nửa chiều rộng theo chiều ngang. IoU?", options: ["0.5", "0.33", "0.25"], answer: 1, why: "Giao = 0.5, hợp = 1.5 (đơn vị diện tích một khung) → 1/3. Dùng thí nghiệm để kiểm tra." },
      { q: "mAP50 cao nhưng mAP50-95 thấp nghĩa là gì?", options: ["Mô hình tìm đúng vật nhưng khung chưa khít", "Mô hình bỏ sót nhiều vật", "Dataset mất cân bằng"], answer: 0, why: "Ngưỡng IoU cao đòi khung chính xác; điểm rơi ở các ngưỡng đó cho thấy lỗi định vị." },
    ] },
  { id: "segmentation", path: "Bài toán thị giác", title: "16. Image segmentation",
    summary: "Gán lớp cho từng điểm ảnh.",
    text: [
      "Semantic segmentation gán một lớp cho mỗi điểm ảnh; instance segmentation còn tách từng cá thể. Kiến trúc điển hình là encoder–decoder: encoder (một CNN phân loại) giảm kích thước để hiểu ngữ cảnh, decoder tăng kích thước trở lại, và các kết nối tắt (U-Net) trả lại chi tiết vị trí đã mất.",
      "Chỉ số: IoU theo lớp (mIoU) và Dice = 2·|A∩B| / (|A|+|B|). Pixel accuracy dễ gây hiểu nhầm khi nền chiếm phần lớn ảnh.",
      "Nền tảng này chưa huấn luyện segmentation; phần này hiện chỉ có lý thuyết.",
    ],
    points: ["Dice và IoU liên hệ: Dice = 2·IoU / (1 + IoU).", "Lớp nhỏ cần Dice/focal loss thay cho cross-entropy thuần.", "Nhãn segmentation tốn công gấp nhiều lần nhãn khung."],
    quiz: [
      { q: "IoU = 0.5 thì Dice bằng bao nhiêu?", options: ["0.5", "0.667", "0.75"], answer: 1, why: "Dice = 2·0.5 / 1.5 = 0.667." },
    ] },
  { id: "quantization", path: "Triển khai nhúng", title: "17. Lượng tử hoá mô hình",
    summary: "FP32 → FP16 → INT8: nhỏ hơn, nhanh hơn, sai số bao nhiêu.",
    text: [
      "Lượng tử hoá biểu diễn trọng số và activation bằng ít bit hơn. FP16 giảm một nửa kích thước, gần như không mất độ chính xác, và là lựa chọn mặc định trên GPU nhúng (Jetson). INT8 giảm 4 lần và nhanh hơn nữa, nhưng cần calibration: chạy vài trăm ảnh đại diện để chọn khoảng giá trị cho mỗi tầng.",
      "Sai số lượng tử phụ thuộc vào khoảng giá trị: một giá trị ngoại lai kéo giãn thang đo và làm các giá trị còn lại mất độ phân giải. Thí nghiệm bên dưới cho thấy điều đó trên một phân bố trọng số.",
      "Post-training quantization (PTQ) không cần huấn luyện lại; quantization-aware training (QAT) mô phỏng lượng tử trong lúc huấn luyện để lấy lại độ chính xác khi PTQ làm rơi nhiều.",
    ],
    points: ["Luôn đo lại accuracy / mAP sau lượng tử trên tập validation thật.", "Tầng đầu và tầng cuối thường nhạy nhất với INT8.", "Nền tảng này xuất ONNX FP32; lượng tử INT8 thực hiện ở bước build engine (ví dụ TensorRT) và chưa được tự động hoá ở đây."],
    widget: () => <QuantizationPlayground />, widgetTitle: "Thí nghiệm: lượng tử hoá một phân bố trọng số",
    quiz: [
      { q: "Mô hình 44 MB ở FP32 chiếm khoảng bao nhiêu ở INT8?", options: ["22 MB", "11 MB", "5.5 MB"], answer: 1, why: "8 bit / 32 bit = 1/4." },
      { q: "Vì sao INT8 cần dữ liệu calibration?", options: ["Để huấn luyện lại mô hình", "Để biết khoảng giá trị activation của mỗi tầng và chọn thang lượng tử", "Để kiểm tra bản quyền dữ liệu"], answer: 1, why: "Trọng số thì đã biết, nhưng khoảng giá trị của activation phụ thuộc vào ảnh đầu vào." },
    ] },
  { id: "onnx", path: "Triển khai nhúng", title: "18. ONNX",
    summary: "Định dạng trung gian giữa framework huấn luyện và runtime triển khai.",
    text: [
      "ONNX mô tả mô hình như một đồ thị các toán tử chuẩn (Conv, Relu, Gemm…) cùng trọng số, độc lập với PyTorch. Runtime như ONNX Runtime, TensorRT, OpenVINO đọc file này và tối ưu cho phần cứng của chúng.",
      "Ba điều cần quyết định khi xuất: opset (phiên bản bộ toán tử — runtime đích phải hỗ trợ), kích thước đầu vào cố định hay động, và tên đầu vào/ra. File ONNX không chứa tiền xử lý: resize, thứ tự kênh, chuẩn hoá mean/std phải được làm lại giống hệt lúc huấn luyện ở phía triển khai — đây là nguồn lỗi phổ biến nhất.",
      "Nền tảng này xuất ONNX từ Model Registry, ghi metadata (lớp, kích thước, chuẩn hoá) vào file, rồi chạy file bằng ONNX Runtime và so đầu ra với PyTorch. Xuất được ONNX không bảo đảm mọi runtime hay bộ tăng tốc chạy được nó: mỗi đích hỗ trợ một tập toán tử riêng.",
    ],
    points: ["Kiểm tra sai khác đầu ra ONNX so với PyTorch trước khi triển khai (nền tảng báo max_abs_diff).", "Batch động tiện cho server; thiết bị nhúng thường dùng kích thước cố định.", "Đọc file .metadata.json đi kèm để lấy đúng tiền xử lý."],
    links: [{ to: "/registry", label: "Xuất ONNX từ Model Registry" }],
    quiz: [
      { q: "Mô hình ONNX cho kết quả sai hoàn toàn trên thiết bị dù đã kiểm tra khớp PyTorch. Nghi ngờ đầu tiên?", options: ["Trọng số bị hỏng khi xuất", "Tiền xử lý khác lúc huấn luyện (BGR/RGB, thang 0–255, mean/std)", "Opset quá mới"], answer: 1, why: "File đã được kiểm chứng với cùng đầu vào; khác biệt nằm ở cách tạo đầu vào." },
    ] },
  { id: "tensorrt", path: "Triển khai nhúng", title: "19. TensorRT",
    summary: "Biên dịch ONNX thành engine tối ưu cho GPU NVIDIA.",
    text: [
      "TensorRT nhận ONNX và tạo một 'engine': gộp tầng (Conv+BN+ReLU), chọn kernel nhanh nhất cho từng tầng trên đúng GPU đó, và tuỳ chọn hạ độ chính xác xuống FP16 hoặc INT8. Engine gắn với phiên bản TensorRT và dòng GPU đã build, nên phải build trên thiết bị đích (hoặc thiết bị cùng loại).",
      "Lệnh điển hình trên Jetson: trtexec --onnx=model.onnx --saveEngine=model.engine --fp16. FP16 đôi khi gây sai khác ở một số tầng (ví dụ tầng chuẩn hoá có giá trị trung gian lớn); cần so đầu ra engine với ONNX trên ảnh thật trước khi dùng.",
      "Nền tảng này chưa build engine TensorRT. Quy trình hiện tại: xuất ONNX ở đây, build engine trên thiết bị đích.",
    ],
    points: ["Engine không mang được giữa các phiên bản TensorRT hay dòng GPU khác nhau.", "Đo độ trễ cả đường ống (tiền xử lý + suy luận + hậu xử lý), không chỉ suy luận.", "INT8 cần tập calibration đại diện cho ảnh thật."],
    links: [{ to: "/registry", label: "Xuất ONNX để build engine trên thiết bị" }],
    quiz: [
      { q: "Build engine TensorRT trên PC RTX rồi chép sang Jetson có chạy không?", options: ["Có, engine là định dạng chung", "Không, engine gắn với GPU và phiên bản TensorRT đã build", "Có nếu cùng hệ điều hành"], answer: 1, why: "Engine chứa các lựa chọn kernel đã tối ưu cho đúng phần cứng đó." },
    ] },
  { id: "embedded", path: "Triển khai nhúng", title: "20. Tối ưu mô hình cho AI nhúng",
    summary: "Chọn mô hình theo ngân sách độ trễ, bộ nhớ và năng lượng.",
    text: [
      "Trên thiết bị nhúng, ràng buộc là độ trễ mỗi khung hình, bộ nhớ và công suất. Thứ tự các đòn bẩy, từ rẻ đến đắt: giảm kích thước ảnh vào (tính toán tỉ lệ với số điểm ảnh); chọn kiến trúc nhỏ hơn (MobileNet, YOLO-n/s); FP16; INT8; pruning và distillation.",
      "Số tham số và FLOPs/MACs chỉ là ước lượng: độ trễ thật phụ thuộc vào toán tử nào được phần cứng tăng tốc, băng thông bộ nhớ và các bước ngoài mô hình. Depthwise conv ít FLOPs nhưng trên một số GPU không nhanh tương ứng. Vì vậy phải đo trên thiết bị đích.",
      "Model Debugger → Architecture cho số tham số, MACs và bộ nhớ activation của từng tầng — dùng để tìm tầng tốn kém nhất trước khi tối ưu.",
    ],
    points: ["Giảm ảnh vào từ 640 xuống 480 cắt khoảng 44% tính toán; kiểm tra lại độ chính xác với vật thể nhỏ.", "Đo: độ trễ trung bình và p99, thông lượng, bộ nhớ đỉnh, nhiệt độ khi chạy lâu.", "Mỗi bộ tăng tốc (Jetson, TDA4, Rockchip NPU) hỗ trợ một tập toán tử riêng — kiểm tra trước khi chọn kiến trúc."],
    links: [{ to: "/debugger?source=zoo:mobilenet_v3_small&tab=architecture", label: "So MobileNetV3-Small với ResNet50 theo MACs và bộ nhớ" }, { to: "/models", label: "Model Zoo: tham số và FLOPs của từng kiến trúc" }],
    quiz: [
      { q: "Mô hình A có ít FLOPs hơn B 30%. Có chắc A nhanh hơn trên thiết bị của bạn không?", options: ["Chắc chắn", "Không: phải đo trên thiết bị, vì độ trễ phụ thuộc toán tử và phần cứng", "Chỉ khi cùng số tham số"], answer: 1, why: "FLOPs không tính băng thông bộ nhớ, mức hỗ trợ toán tử, hay chi phí tiền/hậu xử lý." },
    ] },
];

function QuizBlock({ topic, saved, onDone }: { topic: Topic; saved?: { best: number; total: number }; onDone: (score: number, total: number) => void }) {
  const [picked, setPicked] = useState<Record<number, number>>({});
  const [checked, setChecked] = useState(false);
  const score = topic.quiz.filter((q, i) => picked[i] === q.answer).length;
  return (
    <Panel title="Kiểm tra nhanh" actions={saved && <Chip size="small" color={saved.best === saved.total ? "success" : "default"} label={`tốt nhất ${saved.best}/${saved.total}`} />}>
      {topic.quiz.map((q, i) => (
        <Box key={i} sx={{ mb: 1.5 }}>
          <Typography variant="body2" sx={{ fontWeight: 600 }}>{i + 1}. {q.q}</Typography>
          {q.options.map((o, k) => (
            <Box key={k} onClick={() => !checked && setPicked((p) => ({ ...p, [i]: k }))} sx={{ display: "flex", alignItems: "center", cursor: checked ? "default" : "pointer",
              color: checked && k === q.answer ? "success.main" : checked && picked[i] === k ? "error.main" : "text.primary" }}>
              <Radio size="small" checked={picked[i] === k} disabled={checked} sx={{ p: 0.5 }} /><Typography variant="body2">{o}</Typography>
            </Box>
          ))}
          {checked && <Typography variant="caption" color="text.secondary" sx={{ display: "block", ml: 3.5 }}>{q.why}</Typography>}
        </Box>
      ))}
      <Box sx={{ display: "flex", gap: 1, alignItems: "center" }}>
        {!checked ? <Button variant="contained" disabled={Object.keys(picked).length < topic.quiz.length} onClick={() => { setChecked(true); onDone(score, topic.quiz.length); }}>Chấm điểm</Button>
          : <><Typography sx={{ fontWeight: 600 }} color={score === topic.quiz.length ? "success.main" : "warning.main"}>{score} / {topic.quiz.length} câu đúng</Typography>
            <Button onClick={() => { setChecked(false); setPicked({}); }}>Làm lại</Button></>}
      </Box>
    </Panel>
  );
}

function TopicView({ topic, progress, reload }: { topic: Topic; progress: Progress; reload: () => void }) {
  const navigate = useNavigate();
  const state = progress[topic.id] ?? {};
  const put = async (body: object) => { try { await api(`/api/learn/progress/${topic.id}`, { method: "PUT", json: body }); reload(); } catch { /* progress is best-effort */ } };
  const [lastNote, setLastNote] = useState("");
  const idx = TOPICS.findIndex((t) => t.id === topic.id);
  return (
    <Page title={topic.title} subtitle={`${topic.path} · ${topic.summary}`}
      actions={<>
        <Button onClick={() => navigate("/learn")}>Mục lục</Button>
        {idx > 0 && <Button onClick={() => navigate(`/learn/${TOPICS[idx - 1].id}`)}>Bài trước</Button>}
        {idx < TOPICS.length - 1 && <Button onClick={() => navigate(`/learn/${TOPICS[idx + 1].id}`)}>Bài sau</Button>}
        <Button variant={state.read ? "outlined" : "contained"} color="success" startIcon={state.read ? <CheckIcon /> : undefined} onClick={() => put({ read: !state.read })}>{state.read ? "Đã học" : "Đánh dấu đã học"}</Button>
      </>}>
      <Box sx={{ display: "grid", gap: 2 }}>
        <Cols min={420}>
          <Panel>
            {topic.text.map((t, i) => <Typography key={i} variant="body1" sx={{ mb: 1.25, lineHeight: 1.7, fontSize: 14 }}>{t}</Typography>)}
          </Panel>
          <Panel title="Điểm cần nhớ">
            <ul style={{ margin: 0, paddingLeft: 18 }}>{topic.points.map((p) => <li key={p}><Typography variant="body2" sx={{ mb: 0.75, lineHeight: 1.6 }}>{p}</Typography></li>)}</ul>
            {topic.links && (
              <Box sx={{ mt: 1.5 }}>
                <Typography variant="body2" sx={{ fontWeight: 600 }}>Thử trên nền tảng</Typography>
                {topic.links.map((l) => <Link key={l.to} component={RouterLink} to={l.to} sx={{ display: "block", fontSize: 13, mt: 0.5 }}>→ {l.label}</Link>)}
              </Box>
            )}
          </Panel>
        </Cols>
        {topic.widget && (
          <Panel title={topic.widgetTitle} actions={lastNote && <Button onClick={() => { put({ experiment: lastNote }); }}>Lưu vào nhật ký thí nghiệm</Button>}>
            {topic.widget(setLastNote)}
          </Panel>
        )}
        {topic.second && <Panel title={topic.secondTitle}>{topic.second()}</Panel>}
        <Cols min={420}>
          <QuizBlock key={topic.id} topic={topic} saved={state.quiz} onDone={(score, total) => put({ quiz_score: score, quiz_total: total })} />
          <Panel title="Nhật ký thí nghiệm của bài này">
            {state.experiments?.length ? [...state.experiments].reverse().slice(0, 12).map((e, i) => (
              <Typography key={i} variant="caption" sx={{ display: "block" }} color="text.secondary">{e.at} · {e.note}</Typography>
            )) : <Typography variant="body2" color="text.secondary">Chưa có. Chạy thí nghiệm rồi bấm "Lưu vào nhật ký thí nghiệm" để ghi lại cấu hình và kết quả.</Typography>}
          </Panel>
        </Cols>
      </Box>
    </Page>
  );
}

export default function LearningLab() {
  const { topic: topicId } = useParams();
  const progress = useApi<Progress>("/api/learn/progress");
  const p = progress.data ?? {};
  const topic = TOPICS.find((t) => t.id === topicId);
  if (topic) return <TopicView key={topic.id} topic={topic} progress={p} reload={progress.reload} />;
  const read = TOPICS.filter((t) => p[t.id]?.read).length;
  const quizzed = TOPICS.filter((t) => p[t.id]?.quiz && p[t.id]!.quiz!.best === p[t.id]!.quiz!.total).length;
  const reset = async () => { if (confirm("Xoá toàn bộ tiến độ học?")) { await api("/api/learn/progress", { method: "DELETE" }); progress.reload(); } };
  return (
    <Page title="CNN Learning Lab" subtitle="Học CNN bằng cách thử: mỗi bài có giải thích ngắn, thí nghiệm tương tác và câu hỏi kiểm tra"
      actions={<Button onClick={reset} disabled={!Object.keys(p).length}>Xoá tiến độ</Button>}>
      <Loading error={progress.error} loading={progress.loading}>
        <Box sx={{ display: "grid", gap: 2 }}>
          <Panel>
            <Box sx={{ display: "flex", gap: 3, flexWrap: "wrap", alignItems: "center" }}>
              <Box sx={{ flex: 1, minWidth: 240 }}>
                <Typography variant="body2">Đã học {read} / {TOPICS.length} bài · {quizzed} bài đạt điểm tối đa</Typography>
                <LinearProgress variant="determinate" value={(read / TOPICS.length) * 100} sx={{ height: 8, borderRadius: 4, mt: 0.5 }} />
              </Box>
              {(() => { const next = TOPICS.find((t) => !p[t.id]?.read); return next ? <Button variant="contained" component={RouterLink} to={`/learn/${next.id}`}>Học tiếp: {next.title}</Button> : <Chip color="success" label="Đã học hết lộ trình" />; })()}
            </Box>
          </Panel>
          {PATHS.map((path) => (
            <Box key={path}>
              <Typography variant="h6" sx={{ mb: 1 }}>{path}</Typography>
              <Cols min={300}>
                {TOPICS.filter((t) => t.path === path).map((t) => {
                  const s = p[t.id];
                  return (
                    <Paper key={t.id} variant="outlined" component={RouterLink} to={`/learn/${t.id}`}
                      sx={{ p: 1.5, textDecoration: "none", color: "inherit", display: "block", "&:hover": { borderColor: "primary.main" } }}>
                      <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
                        <Typography sx={{ fontWeight: 600, flex: 1 }}>{t.title}</Typography>
                        {s?.read && <CheckIcon color="success" fontSize="small" />}
                      </Box>
                      <Typography variant="body2" color="text.secondary" sx={{ minHeight: 40 }}>{t.summary}</Typography>
                      <Box sx={{ display: "flex", gap: 0.5, mt: 0.5, flexWrap: "wrap" }}>
                        {t.widget ? <Chip size="small" color="primary" variant="outlined" label="có thí nghiệm" /> : <Chip size="small" variant="outlined" label="lý thuyết + liên kết" />}
                        {s?.quiz && <Chip size="small" variant="outlined" color={s.quiz.best === s.quiz.total ? "success" : "warning"} label={`quiz ${s.quiz.best}/${s.quiz.total}`} />}
                        {s?.experiments?.length ? <Chip size="small" variant="outlined" label={`${s.experiments.length} thí nghiệm đã lưu`} /> : null}
                      </Box>
                    </Paper>
                  );
                })}
              </Cols>
            </Box>
          ))}
          <Alert severity="info" sx={{ py: 0 }}>Thí nghiệm tích chập, pooling, hàm kích hoạt, optimizer, backprop, loss, BatchNorm, IoU và lượng tử hoá tính ngay trong trình duyệt. Overfitting Playground huấn luyện một CNN thật trên máy chủ.</Alert>
        </Box>
      </Loading>
    </Page>
  );
}
