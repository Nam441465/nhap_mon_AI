# Kiểm toán Rò rỉ Đặc trưng Hạ tầng Phòng Lab (`IP`, `Timestamp`, `MIN_TTL`, `MAX_TTL`) trên NF-UNSW-NB15-v3

Tài liệu này tổng hợp kết quả kiểm toán trực tiếp trên tập dữ liệu thô `data/raw/NF-UNSW-NB15-v3.csv` (`2,365,424` dòng = `2,237,731` Benign + `127,693` Attack) để giải thích lý do loại bỏ 6 cột phụ thuộc hạ tầng phòng thí nghiệm trước khi huấn luyện toàn bộ 6 mô hình trên **47 đặc trưng hành vi**.

## 1. Phân bố bất thường của `MIN_TTL` trên toàn tập thô (`2,365,424` dòng)
- **Lưu lượng sạch (`Benign`, `2,237,731` dòng):** **`2,205,019` dòng (98.54%)** có `MIN_TTL == 31` (`0` mẫu tấn công); chỉ có đúng **`6` dòng** rơi vào `MIN_TTL ∈ {62, 254, 255}`.
- **Lưu lượng tấn công (`Attack`, `127,693` dòng):** **`127,497` dòng (99.85%)** có `MIN_TTL ∈ {62, 254, 255}`, trong đó `MIN_TTL=254` chiếm `95,800` dòng và `MIN_TTL=62` chiếm `31,694` dòng (`0` dòng `MIN_TTL == 31`).
- **Nguyên nhân vật lý (Testbed Topology Shortcut):** Trong môi trường mô phỏng UNSW-NB15, máy phát lưu lượng sạch và máy sinh tấn công nằm ở các phân đoạn mạng/HĐH có số bước nhảy router (TTL) cố định khác nhau (`31/32` vs `62/63` và `254/255`). Nếu giữ 2 cột TTL, mô hình học thuộc cấu trúc đường mạng phòng lab thay vì học hành vi lưu lượng mạng thực tế.

## 2. Kiểm toán 4 cột rò rỉ khác (`IPV4_*` và `Timestamp`)
- **`IPV4_SRC_ADDR`:** tổng `40` IP (`36` Benign, `4` Attack, giao nhau = **`0`** — phân tách gần như tuyệt đối danh tính máy nguồn).
- **`IPV4_DST_ADDR`:** tổng `40` IP (`35` Benign, `10` Attack, giao nhau = `5`).
- **`FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`:** dấu thời gian mô phỏng năm 2015 chỉ rơi vào 3 ngày UTC rời rạc (`{'2015-01-22': 1095574, '2015-01-23': 39778, '2015-02-18': 1230072}`).

## 3. Quyết định xử lý dữ liệu
- Loại bỏ đồng bộ cả **6 cột rò rỉ** (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`, `MIN_TTL`, `MAX_TTL`) cho **toàn bộ 6 mô hình** (`4` baseline + `2` mô hình chính `Random Forest` & `XGBoost`), giữ lại **47 đặc trưng hành vi** (chi tiết phân bố từng giá trị TTL nằm trong `ttl_distribution_benign_vs_attack.csv`).
