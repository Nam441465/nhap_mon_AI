# Báo cáo Mô hình 3 — XGBoost Đa lớp (10 lớp) trên Toàn tập NF-UNSW-NB15-v3

- **Dữ liệu:** 100% `data/processed/full_dedup/` (`47` đặc trưng hành vi thuần túy, `0%` data leakage, `heldout_test` = **478,513 dòng** gồm đủ `Benign` + 9 loại tấn công).
- **Cấu hình thắng CV (`12` tổ hợp × `3` folds):** `max_depth=10`, `min_child_weight=5`, `weight_mode=sqrt_balanced`, `n_estimators=203`, `lr=0.08` (`CV Macro F1 = 0.6491`).
- **Hiệu năng vận hành:** Train (refit) = `160.9s` | CV 12 tổ hợp × 3 folds = `13698.9s` (~3.81 giờ, cộng `cv_fit_time_sec` của 12 checkpoint; chạy qua nhiều phiên dừng/tiếp — trường `timing.cv_time_sec = 1292.226` trong `metrics.json` chỉ đo phiên cuối gồm `cand_09..11`) | Suy luận `478k` luồng = `2133.3 ms` (`224,307` luồng/giây) | Dung lượng = `9653.4 KB`.

## 1. Tổng quan chỉ số trên Full-478k Held-out Test (10 lớp)

| Chế độ quyết định | Accuracy | Macro F1 (10 lớp) | **5-Target Macro F1** | Weighted F1 | Benign FPR | Macro OvR PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Default `argmax P(c|x)` | 0.9859 | 0.6684 | **0.5535** | 0.9856 | 0.0040% | 0.7019 |
| Val-Tuned Multipliers | 0.9860 | 0.6702 | **0.5534** | 0.9857 | 0.0040% | 0.7019 |

- **Phát hiện xâm nhập nhị phân suy ra (`Benign` vs `Any Attack`, ngưỡng `val=0.880`):** `Precision=0.9994`, `Recall=0.9997`, **`F1=0.9995`**, `PR-AUC=1.0000` (`FP=16`, `FN=8`).

## 2. Kết quả chi tiết từng lớp trên Full-478k Test (Val-Tuned Multipliers)

| Class | Target Paper | Support | Precision | Recall | **F1** | OvR PR-AUC | TP | FP | FN |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Benign` | - | 452,801 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 452,783 | 5 | 18 |
| `Exploits` | Yes | 9,544 | 0.8043 | 0.7534 | **0.7780** | 0.8757 | 7,190 | 1,749 | 2,354 |
| `Fuzzers` | - | 7,394 | 0.6993 | 0.9003 | **0.7872** | 0.8110 | 6,657 | 2,862 | 737 |
| `Reconnaissance` | Yes | 3,776 | 0.7772 | 0.6965 | **0.7346** | 0.8169 | 2,630 | 754 | 1,146 |
| `Generic` | - | 1,806 | 0.8270 | 0.7043 | **0.7608** | 0.8154 | 1,272 | 266 | 534 |
| `DoS` | Yes | 1,324 | 0.6025 | 0.3663 | **0.4556** | 0.4997 | 485 | 320 | 839 |
| `Backdoor` | Yes | 1,025 | 0.4861 | 0.2732 | **0.3498** | 0.3436 | 280 | 296 | 745 |
| `Shellcode` | - | 534 | 0.7775 | 0.6086 | **0.6828** | 0.7439 | 325 | 93 | 209 |
| `Analysis` | Yes | 274 | 0.3451 | 0.6423 | **0.4490** | 0.3349 | 176 | 334 | 98 |
| `Worms` | - | 35 | 0.6944 | 0.7143 | **0.7042** | 0.7776 | 25 | 11 | 10 |

## 3. Đối chiếu Trước vs Sau trên cùng Tập Test Hỗn hợp 478k (5 lớp Target bài báo)

| Attack | M1: RF Lọc lớp (Mixed F1) | M2: XGB Lọc lớp (Mixed F1) | **M3: XGB 10-Lớp Default** | **M3: XGB 10-Lớp Tuned** | Cải thiện vs M1 |
|---|---:|---:|---:|---:|---:|
| `DoS` | 0.0974 | 0.0973 | **0.4551** | **0.4556** | **+0.3582** |
| `Exploits` | 0.5396 | 0.5433 | **0.7760** | **0.7780** | **+0.2384** |
| `Backdoor` | 0.0769 | 0.0774 | **0.3376** | **0.3498** | **+0.2729** |
| `Analysis` | 0.0257 | 0.0276 | **0.4603** | **0.4490** | **+0.4233** |
| `Reconnaissance` | 0.2610 | 0.2572 | **0.7383** | **0.7346** | **+0.4736** |

## 4. Đóng góp của 8 đặc trưng IAT mới (NF-UNSW-NB15-v3): tổng `0.93%` Gain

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
