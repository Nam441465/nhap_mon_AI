# Bằng chứng Kiểm toán Rò rỉ Đặc trưng Mạng Lab (`MIN_TTL`, `MAX_TTL`) trên NF-UNSW-NB15-v3

Tài liệu này lưu trữ toàn bộ bằng chứng định lượng từ lượt chạy thử nghiệm đầu tiên trên **49 đặc trưng** (`results/ttl_leakage_evidence/xgb_49features_with_ttl/`), giải thích lý do khoa học bắt buộc phải loại bỏ thêm 2 cột **`MIN_TTL`** và **`MAX_TTL`** (cùng với 2 cột IP và 2 cột Timestamp → còn **47 đặc trưng hành vi thuần túy**) trước khi tiến hành huấn luyện chính thức 3 mô hình.

## 1. Phân bố bất thường của `MIN_TTL` trên tập Train toàn tập (`1,455,832` dòng)
- **Lưu lượng sạch (`Benign`, `1,377,602` dòng):** **`1,373,115` dòng (99.67%)** có `MIN_TTL == 31` (`0` mẫu tấn công); chỉ có đúng **`5` dòng (0.00036%)** rơi vào `MIN_TTL ∈ {62, 254, 255}`.
- **Lưu lượng tấn công (toàn bộ 9 lớp, `78,230` dòng):** **`78,112` dòng (99.85%)** có `MIN_TTL ∈ {62, 254, 255}`.
- **Nguyên nhân vật lý (Testbed Topology Shortcut):** Trong môi trường mô phỏng UNSW-NB15, nhóm máy phát lưu lượng sạch và bộ sinh tấn công IXIA được đặt ở các nhánh mạng/hệ điều hành có số bước nhảy router (TTL) cố định khác nhau (`31/32` vs `62/63` và `254/255`). Khi phiên bản v3 khắc phục lỗi trích xuất nProbe của v2, 2 cột TTL phơi bày gần như tuyệt đối danh tính máy phát.
- **Hệ quả triển khai thực tế:** Nếu giữ lại `MIN_TTL` & `MAX_TTL`, mô hình không học hành vi tấn công mà học thuộc cấu trúc đường mạng phòng lab — khi triển khai ra mạng thật (TTL thay đổi tùy router/HĐH của người dùng thật), mô hình sẽ suy giảm nghiêm trọng.

## 2. Mức độ thống trị của `MIN_TTL` & `MAX_TTL` trong thực nghiệm XGBoost 49 đặc trưng

| Attack | `MIN_TTL` Gain | `MAX_TTL` Gain | **Tổng TTL Gain** | 8 cột IAT v3 Gain | Paper-Ratio F1 (có TTL) | FP / FN | Full-478k F1 (có TTL) | Top-3 đặc trưng |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `DoS` | 38.28% | 54.16% | **92.45%** | 0.22% | 0.9996 | 0 / 1 | 0.9855 | MAX_TTL (54.2%), MIN_TTL (38.3%), MIN_IP_PKT_LEN (5.8%) |
| `Exploits` | 46.53% | 38.71% | **85.23%** | 0.17% | 0.9999 | 0 / 2 | 0.9994 | MIN_TTL (46.5%), MAX_TTL (38.7%), MIN_IP_PKT_LEN (12.9%) |
| `Backdoor` | 17.74% | 68.36% | **86.09%** | 0.16% | 0.9995 | 0 / 1 | 0.9966 | MAX_TTL (68.4%), MIN_TTL (17.7%), MIN_IP_PKT_LEN (10.9%) |
| `Analysis` | 18.10% | 26.54% | **44.65%** | 0.03% | 0.9982 | 0 / 1 | 0.9596 | SHORTEST_FLOW_PKT (54.6%), MAX_TTL (26.5%), MIN_TTL (18.1%) |
| `Reconnaissance` | 36.03% | 55.45% | **91.49%** | 0.15% | 1.0000 | 0 / 0 | 0.9988 | MAX_TTL (55.5%), MIN_TTL (36.0%), MIN_IP_PKT_LEN (7.1%) |

## 3. Kết luận & Quyết định xử lý dữ liệu
- Khi giữ `MIN_TTL` và `MAX_TTL`, cả 5 bài toán đều chạm trần giả tạo **`F1 = 0.9982 – 1.0000` (`FP = 0`)**, riêng 2 cột TTL đã chiếm **44.6% – 92.4% tổng Gain**, làm lu mờ hoàn toàn các đặc trưng hành vi lưu lượng và khiến **8 đặc trưng IAT mới của NF-v3 gần như không được sử dụng (`0.0% – 0.2%` Gain)**.
- **Quyết định:** Loại bỏ đồng bộ `MIN_TTL` và `MAX_TTL` cho **tất cả các mô hình (RF bài báo & XGBoost)**, giữ lại **47 đặc trưng hành vi thuần túy** để đánh giá công bằng và phản ánh đúng khả năng phát hiện tấn công trong thực tế.
