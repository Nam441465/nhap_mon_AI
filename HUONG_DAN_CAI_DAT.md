# Hướng dẫn Cài đặt, Huấn luyện & Chạy Demo — `nhap_mon_AI`

Tài liệu hướng dẫn từng bước để cài đặt từ đầu, chuẩn bị dữ liệu `NF-UNSW-NB15-v3`, huấn luyện lại 6 mô hình phân lớp 10 lớp, kiểm chứng kết quả và chạy giao diện Web Mô phỏng CSV trên máy mới.

---

## 1. Lưu ý quan trọng khi clone từ GitHub

Do GitHub giới hạn kích thước mỗi tệp tối đa `100 MB`, tệp `.gitignore` của dự án không đẩy các tệp dữ liệu và mô hình nhị phân lớn lên kho lưu trữ:

- `data/raw/NF-UNSW-NB15-v3.csv` (`551 MB`)
- `data/processed/full_dedup/*.parquet` (`train.parquet`, `val.parquet`, `heldout_test.parquet`)
- `results/**/*.joblib` và `results/**/*.npy`

Khi clone repo về máy mới, bạn đã có sẵn toàn bộ:
- Mã nguồn xử lý, huấn luyện, đánh giá và giao diện Web (`src/`)
- Bộ kiểm thử tự động (`tests/`)
- Các bảng tổng hợp, ma trận nhầm lẫn, báo cáo lỗi, biểu đồ `.png` (`results/`)
- `5` tệp CSV mẫu trích xuất từ `heldout_test` (`demo_csv/`)
- Tài liệu mô tả kiến trúc & công thức toán học (`docs/kien_truc_va_toan_hoc.md`)

Để chạy huấn luyện mô hình hoặc chạy Web Demo cục bộ, bạn chỉ cần thực hiện các bước tải `NF-UNSW-NB15-v3.csv`, chạy tiền xử lý và huấn luyện bên dưới.

---

## 2. Yêu cầu hệ thống

- **Hệ điều hành:** Linux (Ubuntu 22.04/24.04), Windows (qua **WSL2 Ubuntu** — khuyến nghị), hoặc Windows thuần.
- **Python:** `>= 3.10` (dự án phát triển & kiểm chứng trên Python `3.12`).
- **RAM khuyến nghị:**
  - Chạy Web Demo / suy luận: tối thiểu `4 GB` RAM trống.
  - Huấn luyện toàn bộ 6 mô hình trên `1,455,832` luồng (đặc biệt `XGBoost` 3-fold CV & `Random Forest` 150 cây): khuyến nghị `>= 16 GB` RAM.
- **Ổ cứng trống:** tối thiểu `3 GB` để chứa CSV thô, Parquet sạch và các tệp `.joblib`.

---

## 3. Tải mã nguồn & Cài đặt thư viện

### Bước 1: Clone repository

```bash
git clone https://github.com/Nam441465/nhap_mon_AI.git
cd nhap_mon_AI
```

*(Hoặc dùng SSH nếu đã cấu hình khóa SSH:)*

```bash
git clone git@github.com:Nam441465/nhap_mon_AI.git
cd nhap_mon_AI
```

### Bước 2: Tạo môi trường ảo Python (`venv`)

Trên Linux / WSL2:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Trên Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Bước 3: Cài đặt thư viện phụ thuộc

```bash
pip install -r requirements.txt
pip install -e ".[dev]" --no-build-isolation --no-deps
```

Danh sách phiên bản đã khóa trong `requirements.txt`:
- `joblib==1.6.0`
- `matplotlib==3.11.2`
- `numpy==2.5.3`
- `pandas==3.0.6`
- `pyarrow==25.0.1`
- `pytest==7.4.4`
- `scikit-learn==1.9.1`
- `scipy==1.18.1`
- `xgboost-cpu==3.4.1`

> **Lưu ý:** Dùng `xgboost-cpu` thay cho gói `xgboost` bản GPU để tránh lỗi `cudaErrorInsufficientDriver` hoặc thiếu CUDA runtime trên máy chỉ chạy CPU.

---

## 4. Tải & Chuẩn bị dữ liệu `NF-UNSW-NB15-v3`

### Bước 1: Tải dữ liệu thô

Tải bộ dữ liệu NetFlow **NF-UNSW-NB15-v3** (`NF-UNSW-NB15-v3.csv`, `2,365,424` dòng × `55` cột, khoảng `551 MB`) từ nguồn chính thức của tác giả Sarhan et al. (UQ NIDS Datasets: `https://staff.itee.uq.edu.au/marius/NIDS_datasets/`).

Đặt tệp vừa tải vào đúng đường dẫn:

```text
nhap_mon_AI/data/raw/NF-UNSW-NB15-v3.csv
```

*(Tệp mô tả cột `data/raw/NetFlow_v3_Features.csv` đã có sẵn trong repo.)*

### Bước 2: Chạy tiền xử lý & chia tập sạch `full_dedup`

```bash
MALLOC_ARENA_MAX=2 python -u src/prepare_nf_v3_data.py
```

*(Trên Windows PowerShell chạy trực tiếp: `python -u src/prepare_nf_v3_data.py`)*

Lệnh này thực hiện tự động:
1. Loại `6` cột rò rỉ / phụ thuộc hạ tầng phòng lab (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`, `MIN_TTL`, `MAX_TTL`) &rarr; giữ lại `47` đặc trưng hành vi.
2. Khôi phục `122,493` luồng `FLOW_DURATION_MILLISECONDS == 0` bị chia 0 (`NaN`/`Inf`) bằng mẫu số an toàn `1.0 ms` (không xóa bỏ dòng).
3. Khử trùng lặp và chia Group-Aware Stratified (`0%` trùng vector 47 chiều giữa các tập):
   - `data/processed/full_dedup/train.parquet`: `1,455,832` luồng (`68.05%`)
   - `data/processed/full_dedup/val.parquet`: `205,077` luồng (`9.59%`)
   - `data/processed/full_dedup/heldout_test.parquet`: `478,513` luồng (`22.37%`)

---

## 5. Huấn luyện toàn bộ 6 mô hình

### Cách 1: Chạy toàn bộ pipeline một lượt

```bash
MALLOC_ARENA_MAX=2 python -u src/run_pipeline.py --train-all --n-jobs 12
```

*(Nếu máy ít nhân CPU hoặc ít RAM, giảm `--n-jobs` xuống `4` hoặc `8`. Tham số `MALLOC_ARENA_MAX=2` giúp glibc trên Linux/WSL2 tránh phân mảnh bộ nhớ khi chạy nhiều luồng OpenMP/Joblib.)*

Nếu muốn huấn luyện lại từ đầu cả `XGBoost` khi đã có checkpoint/kết quả cũ:

```bash
MALLOC_ARENA_MAX=2 python -u src/run_pipeline.py --train-all --n-jobs 12 --force
```

### Cách 2: Chạy riêng từng giai đoạn

```bash
# 1. Mô hình chính: XGBoost 10 lớp (có lưu checkpoint sau mỗi ứng viên CV tại results/models/xgboost/cv_checkpoints/)
MALLOC_ARENA_MAX=2 python -u src/train_multiclass_xgb.py --n-jobs 12

# 2. Mô hình chính: Random Forest 10 lớp (150 cây)
MALLOC_ARENA_MAX=2 python -u src/train_multiclass_rf.py

# 3. Baseline: Multinomial Logistic Regression
MALLOC_ARENA_MAX=2 python -u src/train_multiclass_logreg.py

# 4. Ba baseline còn lại: Decision Tree, Gaussian Naive Bayes, MLP Neural Network
MALLOC_ARENA_MAX=2 python -u src/train_additional_baselines.py --models dt gnb mlp

# 5. Tổng hợp bảng so sánh & biểu đồ 6 mô hình
python -u src/run_pipeline.py --compare-only --error-analysis
```

> **Mẹo khi train XGBoost:** Script `train_multiclass_xgb.py` lưu checkpoint từng ứng viên CV (`cand_00.json` ... `cand_11.json`). Nếu cần tạm dừng giữa chừng (Ctrl+C sau khi xong một ứng viên), khi chạy lại script sẽ tự đọc các checkpoint đã xong và chạy tiếp phần còn lại.

---

## 6. Kiểm chứng mô hình & Chạy demo CLI

Sau khi có đầy đủ dữ liệu `full_dedup/*.parquet` và `results/models/*/model.joblib`:

```bash
# Kiểm chứng toàn bộ 6 mô hình trên 478,513 luồng Held-out Test
python src/run_pipeline.py --verify-only

# Chạy demo nhanh 4 tình huống trên terminal
python src/demo_case_study.py
```

---

## 7. Khởi chạy Web Dashboard (`demo_web_app.py`)

### Bước 1: Bật web server

```bash
python src/demo_web_app.py --host 127.0.0.1 --port 8501
```

Mở trình duyệt tại: **http://127.0.0.1:8501**

*(Nếu chạy bên trong WSL2 và mở trình duyệt trên Windows, `127.0.0.1:8501` hoạt động trực tiếp nhờ port forwarding của WSL2; nếu không truy cập được, truyền `--host 0.0.0.0`.)*

### Bước 2: Sử dụng 2 tab chính trên Web

1. **Tab `Kết quả thực nghiệm (6 mô hình)`:**
   - Bảng xếp hạng tổng hợp 6 mô hình (sắp xếp theo cột, chuyển đổi `Default` vs `Val-Tuned`).
   - Biểu đồ đánh đổi `Macro F1 vs Benign FPR` (log-scale), biểu đồ `Macro F1 vs Macro OvR PR-AUC`, heatmap F1 từng lớp.
   - Khu vực soi chi tiết từng mô hình (`XGBoost`, `Random Forest`, `Decision Tree`, `MLP`, `LogReg`, `GaussianNB`): Ma trận nhầm lẫn `10×10`, Classification Report, lịch sử tìm kiếm tham số, Top đặc trưng quan trọng.
   - Bằng chứng khoa học: Trần lý thuyết Bayes Upper Bound, xung đột nhãn 47 chiều, kiểm toán rò rỉ `MIN_TTL`/`MAX_TTL`, đóng góp 8 đặc trưng IAT v3.

2. **Tab `Mô phỏng CSV`:**
   - Kéo thả hoặc bấm **Tải tệp CSV lên** (hỗ trợ cả CSV thô 55 cột NF-UNSW-NB15-v3 — tự loại 6 cột rò rỉ và sửa `dur=0` — lẫn CSV sạch 47 cột; hỗ trợ cả file **có nhãn** và **không nhãn**).
   - Có sẵn **5 tệp CSV kiểm thử thật trích từ `heldout_test.parquet`** trong thư mục `demo_csv/`:
     - `01_test_hon_hop_5000_co_nhan.csv` (5,000 luồng đúng tỷ lệ thật, có nhãn)
     - `02_test_hon_hop_5000_khong_nhan.csv` (5,000 luồng không nhãn để thử mô phỏng ẩn nhãn)
     - `03_test_10_lop_can_bang_1835_co_nhan.csv` (1,835 luồng phủ đều cả 10 lớp)
     - `04_test_tan_cong_hiem_1000_co_nhan.csv` (1,000 luồng tập trung các lớp hiếm/khó)
     - `05_test_benign_sach_5000_co_nhan.csv` (5,000 luồng `Benign` thuần để kiểm tra báo động giả)
   - Hỗ trợ **2 chế độ xem**:
     - **`1 mô hình (Mô hình chính)`**: mặc định chạy thẳng mô hình chính `XGBoost (10-Class)`, xem KPI, phân bố lớp, ma trận nhầm lẫn live và nhật ký chi tiết từng luồng.
     - **`Tất cả mô hình (Chia màn hình)`**: chia lưới 6 khung song song chạy đồng bộ trên cùng tệp CSV kèm bảng đối chiếu các luồng bất đồng.
   - Khi mô phỏng chạy hết `100%`, hệ thống tự động mở khối **Tổng kết đối chiếu thực tế sau đợt mô phỏng** (kể cả khi upload CSV không nhãn thuộc `NF-UNSW-NB15-v3`, web vẫn ẩn nhãn lúc đang chạy và chỉ mở đối chiếu lại từ chỉ mục hash sau khi chạy xong).

---

## 8. Xử lý sự cố thường gặp

| Hiện tượng | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `FileNotFoundError: Missing ... split_metadata.json` | Chưa tạo dữ liệu sạch `full_dedup/` | Tải `NF-UNSW-NB15-v3.csv` vào `data/raw/` và chạy `prepare_nf_v3_data.py`. |
| `FileNotFoundError` hoặc thiếu `model.joblib` khi chạy web | Chưa huấn luyện mô hình sau khi clone | Chạy `run_pipeline.py --train-all --n-jobs 12`. |
| Lỗi `Assertion failed` / hết RAM khi train XGBoost trên WSL2 | Phân mảnh arena của glibc / `--n-jobs` quá cao | Chạy kèm `MALLOC_ARENA_MAX=2` và giảm `--n-jobs` xuống `8` hoặc `6`. |
| `OSError: [Errno 98] Address already in use` trên cổng `8501` | Đã có tiến trình `demo_web_app.py` khác đang mở | Tắt tiến trình cũ (`Ctrl+C`) hoặc đổi cổng `--port 8502`. |
| CSV tải lên bị báo thiếu cột | Sử dụng tệp `NF-UNSW-NB15-v2` (thiếu 8 cột IAT v3) hoặc sai tên cột | Dùng tệp đúng lược đồ `NF-UNSW-NB15-v3` (47 cột sạch hoặc 55 cột thô) hoặc dùng sẵn các tệp trong `demo_csv/`. |
