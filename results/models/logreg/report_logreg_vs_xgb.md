# Baseline Đa lớp 10 Lớp: Logistic Regression vs M3 XGBoost (NF-UNSW-NB15-v3 Full-Dedup)

- **Cấu hình tốt nhất (chọn trên Val):** `C=10.0`, `weight_mode=sqrt_balanced`, `StandardScaler` fit trên Train (`n_iter=400`).
- **Held-out Test (`478,513` luồng):**
  - Default argmax: `Macro F1 = 0.4060`, `5-Target F1 = 0.3077`, `Accuracy = 0.9724`, `OvR PR-AUC = 0.3723`, `Benign FPR = 0.2794%` (1265 FP).
  - Val-Tuned Multipliers: `Macro F1 = 0.4210`, `5-Target F1 = 0.3277`, `Accuracy = 0.9708`, `Benign FPR = 0.3010%` (1363 FP).
  - Nhị phân suy ra (`1 - P(Benign)`): `F1(0.50) = 0.9711`, `F1(Val th=0.74) = 0.9741` (`PR-AUC = 0.9501`).
  - Vận hành: `fit_time = 230.9s`, `test_pred = 703.9 ms` (`679,805.9` luồng/s), `size = 5.52 KB`.

## Đối sánh nhanh với M3 XGBoost (đọc từ `results/models/xgboost/`)

| Chỉ số (Held-out Test Tuned) | Logistic Regression | M3 XGBoost 10 lớp | Chênh lệch (XGB − LogReg) |
|---|---:|---:|---:|
| Accuracy (10 lớp) | 0.9708 | 0.9860 | +0.0152 |
| **Macro F1 (10 lớp)** | 0.4210 | **0.6702** | **+0.2492** |
| **5-Target Macro F1** | 0.3277 | **0.5534** | **+0.2257** |
| Weighted F1 | 0.9723 | 0.9857 | +0.0134 |
| Macro OvR PR-AUC | 0.3723 | 0.7019 | +0.3296 |
| Benign FPR (%) | 0.3010% (1363) | 0.0040% (18) | -0.2970% |
| Nhị phân suy ra (Val-tuned F1) | 0.9741 | 0.9995 | +0.0255 |

## Đối chiếu từng lớp (F1 trên Held-out Test Tuned)

| Lớp | Support | LogReg F1 | XGBoost F1 | Δ (XGB − LogReg) |
|---|---:|---:|---:|---:|
| `Benign` | 452,801 | 0.9984 | **1.0000** | **+0.0016** |
| `Exploits` | 9,544 | 0.5815 | **0.7780** | **+0.1965** |
| `Fuzzers` | 7,394 | 0.6166 | **0.7872** | **+0.1706** |
| `Reconnaissance` | 3,776 | 0.4951 | **0.7346** | **+0.2395** |
| `Generic` | 1,806 | 0.3777 | **0.7608** | **+0.3831** |
| `DoS` | 1,324 | 0.1035 | **0.4556** | **+0.3521** |
| `Backdoor` | 1,025 | 0.0672 | **0.3498** | **+0.2826** |
| `Shellcode` | 534 | 0.3900 | **0.6828** | **+0.2928** |
| `Analysis` | 274 | 0.3912 | **0.4490** | **+0.0578** |
| `Worms` | 35 | 0.1885 | **0.7042** | **+0.5157** |
