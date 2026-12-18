# Báo cáo Mô hình Chính — XGBoost Đa lớp (10 lớp) trên Toàn tập NF-UNSW-NB15-v3

- **Dữ liệu:** 100% `data/processed/full_dedup/` (`47` đặc trưng hành vi, `0%` data leakage, `heldout_test` = **478,513 dòng** gồm đủ `Benign` + 9 loại tấn công).
- **Cấu hình thắng CV (`12` tổ hợp × `3` folds):** `max_depth=10`, `min_child_weight=5`, `weight_mode=sqrt_balanced`, `n_estimators=203`, `lr=0.08` (`CV Macro F1 = 0.6491`).
- **Hiệu năng vận hành:** Train = `160.9s` | CV = `1292.2s` | Suy luận `478k` luồng = `2133.3 ms` (`224,307` luồng/giây) | Dung lượng = `9653.4 KB`.

## 1. Tổng quan chỉ số trên Full-478k Held-out Test (10 lớp)

| Chế độ quyết định | Accuracy | **Macro F1 (10 lớp)** | Weighted F1 | Benign FPR | Macro OvR PR-AUC |
|---|---:|---:|---:|---:|---:|
| Default `argmax P(c\|x)` | 0.9859 | **0.6684** | 0.9856 | 0.0040% | 0.7019 |
| Val-Tuned Multipliers | 0.9860 | **0.6702** | 0.9857 | 0.0040% | 0.7019 |

- **Phát hiện xâm nhập nhị phân suy ra (`Benign` vs `Any Attack`, ngưỡng `val=0.880`):** `Precision=0.9994`, `Recall=0.9997`, **`F1=0.9995`**, `PR-AUC=1.0000` (`FP=16`, `FN=8`).

## 2. Kết quả chi tiết từng lớp trên Full-478k Test (Val-Tuned Multipliers)

| Class | Support | Precision | Recall | **F1** | OvR PR-AUC | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Benign` | 452,801 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 452,783 | 5 | 18 |
| `Exploits` | 9,544 | 0.8043 | 0.7534 | **0.7780** | 0.8757 | 7,190 | 1,749 | 2,354 |
| `Fuzzers` | 7,394 | 0.6993 | 0.9003 | **0.7872** | 0.8110 | 6,657 | 2,862 | 737 |
| `Reconnaissance` | 3,776 | 0.7772 | 0.6965 | **0.7346** | 0.8169 | 2,630 | 754 | 1,146 |
| `Generic` | 1,806 | 0.8270 | 0.7043 | **0.7608** | 0.8154 | 1,272 | 266 | 534 |
| `DoS` | 1,324 | 0.6025 | 0.3663 | **0.4556** | 0.4997 | 485 | 320 | 839 |
| `Backdoor` | 1,025 | 0.4861 | 0.2732 | **0.3498** | 0.3436 | 280 | 296 | 745 |
| `Shellcode` | 534 | 0.7775 | 0.6086 | **0.6828** | 0.7439 | 325 | 93 | 209 |
| `Analysis` | 274 | 0.3451 | 0.6423 | **0.4490** | 0.3349 | 176 | 334 | 98 |
| `Worms` | 35 | 0.6944 | 0.7143 | **0.7042** | 0.7776 | 25 | 11 | 10 |

## 3. Đóng góp của 8 đặc trưng IAT mới (NF-UNSW-NB15-v3): tổng `0.93%` Gain

| Rank | Đặc trưng IAT v3 | Gain (%) | Weight |
|---:|---|---:|---:|
| #36 | `DST_TO_SRC_IAT_STDDEV` | 0.15% | 10,833 |
| #38 | `DST_TO_SRC_IAT_MAX` | 0.14% | 11,378 |
| #40 | `SRC_TO_DST_IAT_AVG` | 0.14% | 10,430 |
| #42 | `SRC_TO_DST_IAT_STDDEV` | 0.13% | 11,458 |
| #43 | `DST_TO_SRC_IAT_AVG` | 0.13% | 11,015 |
| #45 | `SRC_TO_DST_IAT_MAX` | 0.13% | 15,572 |
| #46 | `SRC_TO_DST_IAT_MIN` | 0.08% | 81 |
| #47 | `DST_TO_SRC_IAT_MIN` | 0.03% | 1 |
