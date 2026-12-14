# Benchmark Độc lập Đa lớp 10 Lớp trên NF-UNSW-NB15-v3 (Không dùng mô hình bài báo)

- **Tập dữ liệu sạch (`full_dedup`):** `2,139,422` luồng × `47` đặc trưng hành vi thuần túy (`0%` trùng lặp vector giữa các tập; loại bỏ 2 IP, 2 Timestamp, `MIN_TTL`/`MAX_TTL`, sửa `122,493` luồng `dur=0`).
- **Phân chia:** Train `1,455,832` (68.05%) | Val `205,077` (9.59%) | Held-out Test `478,513` (22.37%).

## 1. Bảng tổng hợp 6 mô hình trên Held-out Test (478,513 luồng)

| Mô hình | Nhóm | Accuracy | Macro F1 (Def → Tuned) | OvR PR-AUC | Benign FPR (Số báo giả) | Nhị phân suy ra F1 | Suy luận (ms) | Dung lượng |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Gaussian Naive Bayes** | Probabilistic Baseline | 0.6397 | 0.1587 → **0.1610** | 0.1415 | 33.4319% (151,380) | 0.2640 | 2218.7 | 0.01 MB |
| **Decision Tree (Single)** | Single-Tree Baseline | 0.9845 | 0.6455 → **0.6508** | 0.6347 | 0.0205% (93) | 0.9978 | 56.0 | 0.14 MB |
| **Logistic Regression** | Linear Baseline | 0.9708 | 0.4060 → **0.4210** | 0.3723 | 0.3010% (1,363) | 0.9741 | 703.9 | 0.01 MB |
| **MLP Neural Network** | Neural Tabular Baseline | 0.9818 | 0.5254 → **0.5731** | 0.5805 | 0.0117% (53) | 0.9975 | 1376.7 | 0.17 MB |
| **Random Forest (150 trees)** | Bagging Ensemble | 0.9854 | 0.6716 → **0.6643** | 0.7067 | 0.0086% (39) | 0.9994 | 2221.4 | 65.79 MB |
| **XGBoost (10-Class)** | Gradient Boosting (Main) | 0.9860 | 0.6684 → **0.6702** | 0.7019 | 0.0040% (18) | 0.9995 | 2133.3 | 9.43 MB |

## 2. F1 từng lớp trên Held-out Test (Val-Tuned)

| Lớp | Support | Gaussian Naive Bayes | Decision Tree (Single) | Logistic Regression | MLP Neural Network | Random Forest (150 trees) | XGBoost (10-Class) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Benign` | 452,801 | 0.7992 | 0.9999 | 0.9984 | 0.9998 | 1.0000 | 1.0000 |
| `Exploits` | 9,544 | 0.0302 | 0.7504 | 0.5815 | 0.7163 | 0.7742 | 0.7780 |
| `Fuzzers` | 7,394 | 0.1453 | 0.7702 | 0.6166 | 0.7473 | 0.7802 | 0.7872 |
| `Reconnaissance` | 3,776 | 0.0028 | 0.7329 | 0.4951 | 0.6853 | 0.7372 | 0.7346 |
| `Generic` | 1,806 | 0.2293 | 0.7136 | 0.3777 | 0.5856 | 0.7509 | 0.7608 |
| `DoS` | 1,324 | 0.0091 | 0.3492 | 0.1035 | 0.2943 | 0.4538 | 0.4556 |
| `Backdoor` | 1,025 | 0.0072 | 0.2655 | 0.0672 | 0.1246 | 0.2976 | 0.3498 |
| `Shellcode` | 534 | 0.0413 | 0.6878 | 0.3900 | 0.5973 | 0.6848 | 0.6828 |
| `Analysis` | 274 | 0.3451 | 0.4632 | 0.3912 | 0.4451 | 0.4544 | 0.4490 |
| `Worms` | 35 | 0.0001 | 0.7750 | 0.1885 | 0.5352 | 0.7097 | 0.7042 |
