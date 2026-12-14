# Báo cáo Kiểm toán & Xử lý Dữ liệu NF-UNSW-NB15-v3 (47 Đặc trưng Hành vi Thuần túy)

## 1. Kiểm toán dữ liệu thô (`data/raw/NF-UNSW-NB15-v3.csv`)
- **Kích thước thô:** `2,365,424` dòng × `55` cột (`47` đặc trưng hành vi thuần túy + `2` cột IP + `2` cột timestamp + `2` cột TTL đường tắt lab + `Label`, `Attack`).
- **Lệch nhãn `Label ↔ Attack`:** `0` | **Giá trị âm:** `0` | **Port sai phạm vi:** `0` | **Cột hằng số:** `0`.
- **Lỗi tràn `uint32` duration (`>= 4,000,000 ms` như ở v2):** **`0` dòng** (đã được v3 khắc phục hoàn toàn; `max = 120,948 ms`).
- **6 cột bắt buộc đã loại bỏ (chống rò rỉ dữ liệu & học vẹt mạng lab):**
  - `IPV4_SRC_ADDR` (`40` IP tổng: `36` Benign vs `4` Attack, giao nhau = **`0`**).
  - `IPV4_DST_ADDR` (`40` IP tổng: `35` Benign vs `10` Attack, giao nhau = `5`).
  - `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` (Unix timestamp năm 2015, phân bố theo các ngày UTC: `{'2015-01-22': 1095574, '2015-01-23': 39778, '2015-02-18': 1230072}`).
  - `MIN_TTL`, `MAX_TTL` (đường tắt cấu trúc mạng lab: `98.54%` Benign có `MIN_TTL=31`, `99.85%` Attack có `MIN_TTL∈{62,254,255}` vs chỉ `6` dòng Benign — xem bằng chứng thực nghiệm đầy đủ tại `results/ttl_leakage_evidence/report_ttl_shortcut_audit.md`).

## 2. Sửa lỗi chia cho 0 trên các luồng `FLOW_DURATION_MILLISECONDS == 0` (Không xóa dòng)
- **Phát hiện trên dữ liệu thô:** `122,493` dòng có `NaN`/`Inf` ở `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES`, khớp **100%** (`122,493/122,493`) với các luồng siêu ngắn có `FLOW_DURATION_MILLISECONDS == 0`.
- **Công thức gốc đo được trên 2,242,931 dòng hữu hạn (sai số `< 1e-12`):** `SRC_TO_DST_SECOND_BYTES = OUT_BYTES / dur_ms`, `DST_TO_SRC_SECOND_BYTES = IN_BYTES / dur_ms`.
- **Cách xử lý an toàn:** Tính lại 2 cột tỷ lệ tại `dur_ms == 0` với mẫu số an toàn `1.0 ms` (giữ nguyên toàn bộ 100% luồng tấn công siêu ngắn; sau sửa: **`NaN = 0`**, **`Inf = 0`**, **số dòng bị xóa do non-finite = `0`**).

## 3. Lọc trùng lặp & Phân chia toàn tập chống rò rỉ (0.00% Overlap)
- **Loại trùng lặp cùng nhãn trên 47 đặc trưng hành vi:** xóa **`225,998` dòng** (9.55%) + loại `2` vector xung đột nhị phân (`4` dòng) → còn **`2,139,422` dòng sạch**.
- **Xung đột nhị phân (`Benign ↔ Attack`) sau làm sạch:** **`0` vector**.
- **Chia phân tầng theo nhóm đặc trưng (Group-Aware Stratified Split):** `641` vector chia sẻ giữa nhiều loại tấn công (`1,384` dòng) được giữ nguyên theo nhóm vào cùng 1 tập, đảm bảo **0 dòng giao nhau** giữa `Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`.
- **Tỷ lệ chia khớp Bảng 1 bài báo Pospíchal et al. (2026) (`random_state=10`):** `Train = 68.05%` / `Val = 9.59%` / `Held-out Test = 22.37%`.

### Bảng lọc trùng theo từng lớp

| Attack | Target Paper | Raw | Sửa dur=0 (%) | Trùng đã xóa | % Trùng | Sạch còn lại |
|---|:---:|---:|---:|---:|---:|---:|
| `Benign` | - | 2,237,731 | 3.87% | 213,273 | 9.53% | 2,024,458 |
| `Exploits` | Yes | 42,748 | 9.20% | 97 | 0.23% | 42,651 |
| `Fuzzers` | - | 33,816 | 24.33% | 772 | 2.28% | 33,044 |
| `Generic` | - | 19,651 | 75.78% | 11,588 | 58.97% | 8,063 |
| `Reconnaissance` | Yes | 17,074 | 33.87% | 196 | 1.15% | 16,878 |
| `DoS` | Yes | 5,980 | 15.55% | 35 | 0.59% | 5,945 |
| `Backdoor` | Yes | 4,659 | 25.93% | 38 | 0.82% | 4,621 |
| `Shellcode` | - | 2,381 | 33.39% | 3 | 0.13% | 2,378 |
| `Analysis` | Yes | 1,226 | 0.00% | 0 | 0.00% | 1,226 |
| `Worms` | - | 158 | 13.92% | 0 | 0.00% | 158 |

## 4. Bộ dữ liệu toàn tập đã đóng băng — `data/processed/full_dedup/` (`2,139,422` dòng sạch)
- `train.parquet`: **1,455,832** | `val.parquet`: **205,077** | `heldout_test.parquet`: **478,513**.

| Attack | Target Paper | Total | Train (68.05%) | Val (9.59%) | Held-out Test (22.37%) | Tỷ lệ (%) |
|---|:---:|---:|---:|---:|---:|---:|
| `Benign` | - | 2,024,458 | 1,377,600 | 194,057 | 452,801 | 94.6264% |
| `Exploits` | Yes | 42,651 | 29,018 | 4,089 | 9,544 | 1.9936% |
| `Fuzzers` | - | 33,044 | 22,486 | 3,164 | 7,394 | 1.5445% |
| `Reconnaissance` | Yes | 16,878 | 11,483 | 1,619 | 3,776 | 0.7889% |
| `Generic` | - | 8,063 | 5,483 | 774 | 1,806 | 0.3769% |
| `DoS` | Yes | 5,945 | 4,049 | 572 | 1,324 | 0.2779% |
| `Backdoor` | Yes | 4,621 | 3,154 | 442 | 1,025 | 0.2160% |
| `Shellcode` | - | 2,378 | 1,617 | 227 | 534 | 0.1112% |
| `Analysis` | Yes | 1,226 | 834 | 118 | 274 | 0.0573% |
| `Worms` | - | 158 | 108 | 15 | 35 | 0.0074% |
