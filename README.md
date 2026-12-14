# Nhập môn AI (`nhap_mon_AI`) — Benchmark Phát hiện Xâm nhập Mạng Đa lớp (10 Lớp) trên NF-UNSW-NB15-v3

Dự án độc lập đánh giá bài toán **Phát hiện Xâm nhập Mạng Đa lớp (10 lớp)** trên **100% bộ dữ liệu `NF-UNSW-NB15-v3` đã làm sạch**, so sánh hệ thống **4 mô hình baseline** (*Gaussian Naive Bayes, Logistic Regression, MLP Neural Network, Decision Tree*) và **2 mô hình cây kết hợp** (*Random Forest 10 lớp* vs *XGBoost 10 lớp*), đi kèm **Web Dashboard trực quan** hỗ trợ hiển thị kết quả khoa học và mô phỏng tệp CSV qua cả 6 mô hình.

> **Hướng dẫn cài đặt chi tiết từ đầu tới cuối (clone, tải dữ liệu, huấn luyện, chạy web):** xem tại [HUONG_DAN_CAI_DAT.md](HUONG_DAN_CAI_DAT.md).

---

## 1. Dữ liệu sạch `full_dedup` (`2,139,422` luồng × `47` đặc trưng hành vi)

- Nguồn thô: `data/raw/NF-UNSW-NB15-v3.csv` (`2,365,424` luồng × `55` cột — xem hướng dẫn tải trong [HUONG_DAN_CAI_DAT.md](HUONG_DAN_CAI_DAT.md)).
- Loại bỏ `6` cột rò rỉ / phụ thuộc hạ tầng phòng thí nghiệm (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`, `MIN_TTL`, `MAX_TTL`).
- Khôi phục `122,493` luồng siêu ngắn (`FLOW_DURATION_MILLISECONDS == 0`) bằng mẫu số an toàn `1.0 ms` (`0` dòng bị xóa do `NaN`/`Inf`).
- Khử trùng lặp cùng nhãn (`225,998` dòng) và xung đột nhị phân (`4` dòng), chia phân tầng theo nhóm hash 47 chiều (`0%` trùng lặp vector giữa các phân vùng):
  - **Train:** `1,455,832` (`68.05%`) | **Val:** `205,077` (`9.59%`) | **Held-out Test:** `478,513` (`22.37%`).

---

## 2. Cấu trúc dự án (`nhap_mon_AI`)

```text
nhap_mon_AI/
├── README.md                        # Tổng quan dự án & bảng kết quả benchmark
├── HUONG_DAN_CAI_DAT.md             # Tài liệu cài đặt chi tiết (môi trường, dữ liệu, train, chạy web)
├── pyproject.toml                   # Cấu hình đóng gói PEP 621 (`nhap-mon-ai`) & pytest
├── requirements.txt                 # Phiên bản thư viện đã kiểm chứng
├── data/
│   ├── raw/                         # Đặt NF-UNSW-NB15-v3.csv vào đây; NetFlow_v3_Features.csv có sẵn
│   └── processed/full_dedup/        # train.parquet, val.parquet, heldout_test.parquet, metadata
├── demo_csv/                        # 5 tệp CSV mẫu thật trích từ Held-out Test (0% trùng Train/Val)
├── docs/
│   └── kien_truc_va_toan_hoc.md     # Bài toán, Nghiên cứu tương đương & Công thức toán học
├── src/
│   ├── run_pipeline.py              # CLI thống nhất (--verify-only, --prepare-data, --train-all)
│   ├── demo_web_app.py              # Web Dashboard (Kết quả 6 mô hình + Mô phỏng CSV 2 chế độ)
│   ├── demo_case_study.py           # Demo CLI nhanh trên terminal (4 kịch bản trên Held-out Test)
│   ├── prepare_nf_v3_data.py        # Kiểm toán dữ liệu, xử lý dur=0, lọc 47 đặc trưng, chia full_dedup
│   ├── train_multiclass_xgb.py      # Mô hình chính: XGBoost 10 lớp (3-fold CV + Val tuning)
│   ├── train_multiclass_rf.py       # Baseline Bagging: Random Forest 10 lớp (150 cây)
│   ├── train_multiclass_logreg.py   # Baseline Tuyến tính: Multinomial Logistic Regression
│   ├── train_additional_baselines.py# Baselines GaussianNB, DecisionTree, MLP + tổng hợp 6 mô hình
│   ├── analyze_multiclass_errors.py # Phân tích cặp nhầm lẫn & xung đột vector 47 chiều
│   └── pipeline_utils.py            # Tiện ích nạp dữ liệu & đánh giá thống nhất
├── results/
│   ├── models/{gaussian_nb,decision_tree,logreg,mlp,rf,xgboost}/
│   ├── comparison/                  # Bảng tổng hợp CSV, 2 biểu đồ & report_benchmark_6models.md
│   └── ttl_leakage_evidence/        # Bằng chứng kiểm toán 2 cột TTL
└── tests/
    └── test_benchmark_pipeline.py   # Kiểm thử tự động cấu trúc, dữ liệu và kết quả benchmark
```

---

## 3. Kết quả tổng hợp 6 mô hình trên `Held-out Test` (`478,513` luồng)

Xem đầy đủ bảng từng lớp và biểu đồ tại [results/comparison/report_benchmark_6models.md](results/comparison/report_benchmark_6models.md):

| Mô hình | Nhóm | Accuracy | Macro F1 (Def → Tuned) | OvR PR-AUC | Benign FPR (Báo giả) | Nhị phân suy ra F1 | Suy luận (ms) | Dung lượng |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Gaussian Naive Bayes** | Probabilistic | 0.6397 | 0.1587 → **0.1610** | 0.1415 | 33.4319% (151,380) | 0.2640 | 2,218.7 | 0.01 MB |
| **Logistic Regression** | Linear | 0.9708 | 0.4060 → **0.4210** | 0.3723 | 0.3010% (1,363) | 0.9741 | 703.9 | 0.01 MB |
| **MLP Neural Network** | Neural Tabular | 0.9818 | 0.5254 → **0.5731** | 0.5805 | 0.0117% (53) | 0.9975 | 1,376.7 | 0.17 MB |
| **Decision Tree (Single)** | Single Tree | 0.9845 | 0.6455 → **0.6508** | 0.6347 | 0.0205% (93) | 0.9978 | 56.0 | 0.14 MB |
| **Random Forest (150 trees)** | Bagging Ensemble | 0.9854 | 0.6716 → **0.6643** | 0.7067 | 0.0086% (39) | 0.9994 | 2,221.4 | 65.79 MB |
| **XGBoost (10-Class)** | Gradient Boosting | **0.9860** | 0.6684 → **0.6702** | 0.7019 | **0.0040% (18)** | **0.9995** | 2,133.3 | 9.43 MB |

---

## 4. Cài đặt nhanh & Khởi chạy

Xem hướng dẫn chi tiết từng bước tại [HUONG_DAN_CAI_DAT.md](HUONG_DAN_CAI_DAT.md). Tóm tắt lệnh chính:

```bash
# 1. Tạo môi trường & cài thư viện
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]" --no-build-isolation --no-deps

# 2. (Sau khi đặt NF-UNSW-NB15-v3.csv vào data/raw/) Tiền xử lý & train 6 mô hình
MALLOC_ARENA_MAX=2 python -u src/prepare_nf_v3_data.py
MALLOC_ARENA_MAX=2 python -u src/run_pipeline.py --train-all --n-jobs 12

# 3. Kiểm chứng mô hình & chạy Web Dashboard (http://127.0.0.1:8501)
python src/run_pipeline.py --verify-only
python src/demo_web_app.py --port 8501
```
