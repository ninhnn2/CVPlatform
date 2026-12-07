# Cài đặt và triển khai

Có hai cách chạy, dùng chung một mã nguồn:

| | Chạy trực tiếp | Docker Compose |
|---|---|---|
| Database | SQLite (file trong `storage/`) | PostgreSQL |
| Hàng đợi job | luồng nền trong API server | Redis + Celery worker |
| MLflow | file SQLite, không có giao diện riêng | MLflow server tại cổng 5000 |
| Địa chỉ | `http://localhost:8000` | `http://localhost:8080` |
| Hợp với | một người, một máy, phát triển | chạy lâu dài, nhiều người dùng |

## 1. Yêu cầu

- Linux, GPU NVIDIA với driver còn mới (đã chạy thử: RTX 2060 6 GB, driver 595, Ubuntu,
  kernel 6.8). Không có GPU vẫn chạy được bằng CPU.
- Chạy trực tiếp: conda (Miniconda). Python 3.12 và Node 22 được cài vào `./.venv`.
- Docker Compose: Docker ≥ 24, Compose v2, và NVIDIA Container Toolkit để dùng GPU.
- Ổ đĩa: khoảng 8 GB cho môi trường Python (PyTorch kèm CUDA), cộng dataset và checkpoint.

## 2. Chạy trực tiếp

```bash
git clone https://github.com/ninhnn2/CVPlatform.git
cd CVPlatform
make install          # tạo ./.venv, cài PyTorch + phụ thuộc, build giao diện (10–15 phút lần đầu)
cp .env.example .env  # tùy chọn; sửa IMPORT_ROOTS cho thư mục dataset của bạn
make run              # http://localhost:8000
```

Chạy nền: `make start` (log ở `storage/logs/server.log`), `make stop`, hoặc
`scripts/serve.sh restart|status`. Server chỉ nghe trên `127.0.0.1`.

`make install` cài cả Ultralytics và Transformers (`ai_providers/requirements.txt`) cho
gán nhãn tự động và huấn luyện detection. Trọng số của các model này được tải về
`storage/weights/` ở lần dùng đầu, nên lần đó cần Internet.

`make install` mặc định cài PyTorch bản CUDA 13.0. Bản CUDA khác hoặc CPU:

```bash
make install TORCH_INDEX=https://download.pytorch.org/whl/cu126
make install TORCH_INDEX=https://download.pytorch.org/whl/cpu
```

Kiểm tra sau khi chạy:

```bash
curl -s localhost:8000/api/system/health
# {"status":"ok","checks":{"database":{"ok":true,…},"worker":{"ok":true,…},"gpu":{"ok":true,"detail":"NVIDIA GeForce RTX 2060"},…}}
make test             # 80 test, khoảng 2 phút
```

Dữ liệu mẫu và một lượt chạy thử đầy đủ qua API:

```bash
make demo-data
# Import bằng giao diện (Datasets → Import local directory) rồi:
.venv/bin/python scripts/demo_run.py --dataset cifar10-mini
```

Phát triển giao diện với hot reload: giữ `make run` chạy, mở terminal khác chạy
`make dev-ui` → `http://localhost:5173` (proxy `/api` và `/ws` sang cổng 8000). Sau khi sửa
giao diện, `make ui` để build lại bản mà API server phục vụ.

Máy chủ chỉ nghe trên `127.0.0.1`. Nền tảng **không có đăng nhập**; chỉ mở ra mạng
(`--host 0.0.0.0`) khi mạng đó tin cậy được.

## 3. Docker Compose

```bash
cd CVPlatform
docker compose up -d --build      # lần đầu build image ~10 phút (tải PyTorch)
docker compose ps
```

- Giao diện: `http://localhost:8080`
- MLflow: `http://localhost:5000`

Các dịch vụ:

| Dịch vụ | Vai trò |
|---|---|
| `postgres` | Cơ sở dữ liệu (volume `pgdata`) |
| `redis` | Broker của Celery |
| `mlflow` | MLflow tracking server (volume `mlflow`) |
| `backend` | FastAPI + giao diện đã build |
| `worker` | Celery worker chạy job huấn luyện / đánh giá / xuất trên GPU; mỗi lúc một job |

`backend`, `worker`, `mlflow` dùng chung một image (`docker/Dockerfile`).

Mọi dịch vụ có `restart: unless-stopped`: khởi động lại máy thì stack tự chạy lại (miễn là
dịch vụ Docker bật cùng máy: `systemctl is-enabled docker`). Đã `docker compose stop` hoặc
`down` thì giữ nguyên trạng thái dừng.

MLflow chạy một tiến trình web và tắt bộ chạy job của MLflow 3
(`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`), vì nền tảng chỉ ghi tham số, metric và
artifact. Mặc định của MLflow (4 tiến trình web cùng 8 tiến trình job) chiếm khoảng 2.8 GB
RAM ngay cả khi không làm gì; cấu hình này còn khoảng 0.5 GB.

Tùy biến bằng biến môi trường hoặc file `.env` cạnh `docker-compose.yml`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `PORT` | `8080` | Cổng giao diện trên máy chủ |
| `MLFLOW_PORT` | `5000` | Cổng MLflow |
| `BIND_ADDR` | `127.0.0.1` | Đặt `0.0.0.0` để mở ra mạng (không có đăng nhập!) |
| `STORAGE_PATH` | `./storage` | Thư mục máy chủ chứa dataset, checkpoint, artifact |
| `DATASETS_PATH` | `./storage/imports` | Thư mục dataset của máy chủ, gắn **chỉ đọc** vào `/data` trong container |
| `POSTGRES_PASSWORD` | `cnn` | Mật khẩu PostgreSQL |
| `TORCH_INDEX` | (trống = PyPI) | Nguồn PyTorch khi build image. PyPI cho bản CUDA 13, cần driver NVIDIA ≥ 580. Driver cũ hơn (vd 535): `TORCH_INDEX=https://download.pytorch.org/whl/cu126` rồi `docker compose build` |

Kiểm tra driver: `nvidia-smi` (góc trên bên phải ghi "CUDA Version" tối đa driver hỗ trợ).
Image tải gói Debian qua HTTPS, vì có mạng chặn HTTP thường tới `deb.debian.org`.

Ví dụ dùng dataset ở `/mnt/data/datasets`:

```bash
DATASETS_PATH=/mnt/data/datasets docker compose up -d
```

rồi trong giao diện import đường dẫn `/data/<tên-thư-mục>` (đường dẫn **bên trong**
container).

Lệnh thường dùng:

```bash
docker compose logs -f worker     # log huấn luyện
docker compose logs -f backend
docker compose restart worker
docker compose down               # dừng; dữ liệu còn trong volume và STORAGE_PATH
docker compose down -v            # xóa cả database và dữ liệu MLflow
```

**Máy không có GPU**: xóa hai khối `deploy:` trong `docker-compose.yml`.

**GPU trong Docker không nhận**: kiểm tra
`docker run --rm --gpus all ubuntu:22.04 nvidia-smi`. Nếu lỗi, cài NVIDIA Container
Toolkit và chạy `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.

Container chạy bằng root nên file trong `STORAGE_PATH` thuộc root. Nếu cũng chạy trực tiếp
trên cùng máy, nên dùng hai thư mục lưu trữ khác nhau.

## 4. Chạy trực tiếp nhưng dùng PostgreSQL / Redis / Celery

Trong `.env`:

```bash
DATABASE_URL=postgresql+psycopg://cnn:cnn@localhost:5432/cnn_platform
JOB_LAUNCHER=celery
REDIS_URL=redis://localhost:6379/0
MLFLOW_TRACKING_URI=http://localhost:5000
```

rồi `make run` ở một terminal và `make worker` ở terminal khác.

## 5. Biến cấu hình

Xem `.env.example`. Tóm tắt:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `STORAGE_DIR` | `./storage` | Gốc lưu trữ |
| `DATABASE_URL` | SQLite trong `STORAGE_DIR` | Chuỗi kết nối SQLAlchemy |
| `JOB_LAUNCHER` | `local` | `local` hoặc `celery` |
| `REDIS_URL` | `redis://localhost:6379/0` | Chỉ dùng với `celery` |
| `MLFLOW_TRACKING_URI` | SQLite trong `STORAGE_DIR` | `disabled` để tắt MLflow |
| `MLFLOW_UI_URL` | rỗng | Hiện nút "Open MLflow" ở trang Settings |
| `IMPORT_ROOTS` | `STORAGE_DIR/imports` | Các thư mục được phép import, cách nhau dấu phẩy |
| `MAX_UPLOAD_MB` / `MAX_EXTRACTED_MB` | 2048 / 20480 | Giới hạn ZIP |
| `CNN_PLATFORM_PLUGINS` | rỗng | Module plugin kiến trúc, cách nhau dấu phẩy |
| `CNN_PLATFORM_PROVIDER_PLUGINS` | rỗng | Module plugin model gán nhãn, cách nhau dấu phẩy |
| `ROBOFLOW_API_KEY` | rỗng | Private API Key, chỉ `scripts/fetch_roboflow.py` dùng |

## 6. Sao lưu

Sao lưu thư mục `storage/` (hoặc `STORAGE_PATH`) và database: file `storage/platform.db`
khi dùng SQLite, hoặc `docker compose exec postgres pg_dump -U cnn cnn_platform` khi dùng
PostgreSQL. Dataset import cục bộ không nằm trong `storage/`; chúng ở nguyên chỗ cũ.
