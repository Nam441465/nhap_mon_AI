# Baseline Đa lớp 10 Lớp: Random Forest vs Logistic Regression vs M3 XGBoost (NF-UNSW-NB15-v3 Full-Dedup)

- **Cấu hình RF thắng (chọn trên Val):** `n_estimators=150`, `max_depth=20`, `min_samples_leaf=2`, `max_features='sqrt'`, `weight_mode=sqrt_balanced` (`fit=93.9s`).
- **Held-out Test (`478,513` luồng):**
  - Default argmax: `Macro F1 = 0.6716`, `5-Target F1 = 0.5468`, `Accuracy = 0.9858`, `OvR PR-AUC = 0.7067`, `Benign FPR = 0.0077%` (35 FP).
  - Val-Tuned Multipliers: `Macro F1 = 0.6643`, `5-Target F1 = 0.5434`, `Accuracy = 0.9854`, `Benign FPR = 0.0086%` (39 FP).
  - Nhị phân suy ra (`1 - P(Benign)`): `F1(0.50) = 0.9988`, `F1(Val th=0.8) = 0.9994` (`PR-AUC = 1.0000`).
  - Vận hành: `test_pred = 2221.5 ms` (`215,405.4` luồng/s), `model.joblib = 67370.12 KB` (`65.79 MB`).

## Đối sánh 3 mô hình 10 lớp trên Held-out Test (Val-Tuned)

| Chỉ số | Logistic Regression | Random Forest (10 lớp) | M3 XGBoost (10 lớp) | Δ (XGB − RF) |
|---|---:|---:|---:|---:|
| Accuracy (10 lớp) | 0.9708 | 0.9854 | 0.9860 | +0.0006 |
| **Macro F1 (10 lớp)** | 0.4210 | 0.6643 | **0.6702** | **+0.0059** |
| **5-Target Macro F1** | 0.3277 | 0.5434 | **0.5534** | **+0.0100** |
| Weighted F1 | 0.9723 | 0.9853 | 0.9857 | +0.0003 |
| Macro OvR PR-AUC | 0.3723 | 0.7067 | 0.7019 | -0.0048 |
| Benign FPR (%) | 0.3010% (1363) | 0.0086% (39) | 0.0040% (18) | -0.0046% |
| Nhị phân suy ra (F1) | 0.9741 | 0.9994 | 0.9995 | +0.0001 |
| Suy luận 478k (ms) | 703.9 | 2221.5 | 2133.3 | — |
| Dung lượng (KB) | 5.5 | 67370.1 | 9653.4 | — |

## F1 từng lớp trên Held-out Test (Val-Tuned)

| Lớp | Support | LogReg | RF 10 lớp | M3 XGBoost | Δ (XGB − RF) |
|---|---:|---:|---:|---:|---:|
| `Benign` | 452,801 | 0.9984 | 1.0000 | **1.0000** | +0.0000 |
| `Exploits` | 9,544 | 0.5815 | 0.7742 | **0.7780** | +0.0038 |
| `Fuzzers` | 7,394 | 0.6166 | 0.7802 | **0.7872** | +0.0070 |
| `Reconnaissance` | 3,776 | 0.4951 | 0.7372 | **0.7346** | -0.0026 |
| `Generic` | 1,806 | 0.3777 | 0.7509 | **0.7608** | +0.0099 |
| `DoS` | 1,324 | 0.1035 | 0.4538 | **0.4556** | +0.0018 |
| `Backdoor` | 1,025 | 0.0672 | 0.2976 | **0.3498** | +0.0522 |
| `Shellcode` | 534 | 0.3900 | 0.6848 | **0.6828** | -0.0020 |
| `Analysis` | 274 | 0.3912 | 0.4544 | **0.4490** | -0.0054 |
| `Worms` | 35 | 0.1885 | 0.7097 | **0.7042** | -0.0055 |
