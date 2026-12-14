# Nhập môn AI — Đặt Bài toán, Nghiên cứu Tương đương, Kiến trúc AI & Công thức Toán học

Tài liệu tổng hợp phục vụ báo cáo, slide thuyết trình và quay video demo cho dự án **Phát hiện Xâm nhập Mạng Đa lớp (10 lớp) trên bộ dữ liệu `NF-UNSW-NB15-v3`**. Mọi công thức và siêu tham số dưới đây khớp 100% với mã nguồn thực thi trong `src/`.

---

## 1. Đặt Bài toán (Problem Formulation)

- **Bối cảnh thực tế:** Hệ thống Phát hiện Xâm nhập Mạng (NIDS — Network Intrusion Detection System) cần phân tích từng luồng lưu lượng NetFlow để phân biệt lưu lượng hợp lệ (`Benign`) với **9 họ tấn công mạng khác nhau** (`Exploits`, `Fuzzers`, `Reconnaissance`, `Generic`, `DoS`, `Backdoor`, `Shellcode`, `Analysis`, `Worms`).
- **Biểu diễn toán học:**
  - Tập đầu vào mỗi luồng là vector đặc trưng hành vi thuần túy $x \in \mathbb{R}^{d}$ với $d = 47$ (sau khi loại bỏ 6 cột rò rỉ/đường tắt hạ tầng phòng lab).
  - Tập nhãn đa lớp $\mathcal{Y} = \{0, 1, \dots, K-1\}$ với $K = 10$ ($0$ là `Benign`, $1 \dots 9$ là 9 họ tấn công).
  - Mục tiêu: học hàm ánh xạ xác suất $f_\theta: \mathbb{R}^{47} \to \Delta^{9}$ ước lượng phân phối hậu nghiệm $P(y = c \mid x)$ cho $c \in \{0,\dots,9\}$.
- **Thách thức cốt lõi:**
  1. **Mất cân bằng lớp cực nặng:** trên `2,139,422` luồng sạch, `Benign` chiếm `94.6264%` (`2,024,458` luồng), trong khi các lớp hiếm như `Analysis` chỉ chiếm `0.0573%` (`1,226`) và `Worms` chỉ `0.0074%` (`158`).
  2. **Ràng buộc báo giả (False Positive Rate):** trong SOC thực tế, chỉ cần FPR trên `Benign` tăng lên `1%` là hàng nghìn cảnh báo giả mỗi ngày sẽ làm tê liệt vận hành.
  3. **Chống rò rỉ dữ liệu & đường tắt lab (Shortcut Learning):** nếu giữ `IPV4_*`, `FLOW_*_MILLISECONDS` hoặc `MIN_TTL`/`MAX_TTL`, mô hình đạt điểm ảo (~0.999) do học vẹt cấu trúc địa chỉ IP/TTL phòng lab thay vì học hành vi lưu lượng.

---

## 2. Nghiên cứu Tương đương (Related Work)

| Hướng nghiên cứu / Công trình | Dữ liệu & Phạm vi | Cách tiếp cận chính | Hạn chế & Điểm cải tiến của nhóm |
|---|---|---|---|
| **Moustafa & Slay (2015)** — Bộ `UNSW-NB15` gốc | PCAP + Argus/Bro-IDS (`49` đặc trưng gói/dòng) | Benchmark cây quyết định, Naive Bayes, ANN, Logistic Regression | Phụ thuộc đặc trưng riêng của Argus/Bro, chưa chuẩn hóa theo lược đồ NetFlow thống nhất. |
| **Sarhan et al. (2021–2023)** — Họ `NF-UNSW-NB15` (v1/v2/v3) | Chuyển đổi sang chuẩn NetFlow v9 (`55` cột ở v3, bổ sung 8 cột IAT) | Chuẩn hóa tập đặc trưng NetFlow giữa nhiều bộ dữ liệu IDS | Trong dữ liệu thô v3 còn `122,493` luồng `dur=0` gây `NaN`/`Inf` ở cột tốc độ byte và còn trùng lặp/rò rỉ TTL lab. |
| **Pospíchal et al. (MDPI Information, 2026)** | `NF-UNSW-NB15` với bài toán tách nhị phân từng loại tấn công | Dùng Random Forest + rút gọn mẫu `Benign` theo tỷ lệ bài báo | Tách từng bài toán nhị phân riêng lẻ dễ gặp sụt giảm khi triển khai trên luồng hỗn hợp 10 lớp ngoài thực tế. |
| **Nghiên cứu của nhóm (Nhập môn AI)** | **100% tập sạch `NF-UNSW-NB15-v3`** (`2,139,422` luồng × `47` features) | **Phân loại đồng thời 10 lớp**; đối sánh **6 mô hình** (`GNB`, `LogReg`, `MLP`, `DT`, `RF`, `XGBoost`) | (1) Chứng minh thực nghiệm & loại bỏ `MIN_TTL`/`MAX_TTL`; (2) Khôi phục `122,493` luồng `dur=0` không xóa dòng; (3) Chia Group-Aware hash `0%` overlap; (4) Đánh giá toàn diện 10 lớp + nhị phân suy ra. |

---

## 3. Phương pháp Tiền xử lý & Xử lý Mất cân bằng

### 3.1. Khôi phục giá trị `NaN`/`Inf` tại `FLOW_DURATION_MILLISECONDS == 0`
Trên $2,242,931$ luồng hữu hạn, hai cột tốc độ byte thỏa mãn chính xác (sai số $< 10^{-12}$):
$$\text{SRC\_TO\_DST\_SECOND\_BYTES} = \frac{\text{OUT\_BYTES}}{\text{dur\_ms}}, \qquad \text{DST\_TO\_SRC\_SECOND\_BYTES} = \frac{\text{IN\_BYTES}}{\text{dur\_ms}}$$

Với $122,493$ luồng siêu ngắn có $\text{dur\_ms} = 0$, phép chia cho 0 tạo ra `NaN` (`0/0`) hoặc `+Inf`. Thay vì xóa bỏ (sẽ làm mất `33.87%` lớp `Reconnaissance`, `25.93%` `Backdoor`), hệ thống khôi phục bằng mẫu số an toàn:
$$\text{dur\_safe} = \max(\text{FLOW\_DURATION\_MILLISECONDS},\; 1.0\text{ ms})$$

### 3.2. Chia tập Group-Aware Stratified Split (`0%` Overlap)
- Loại trùng lặp cùng nhãn trên $47$ đặc trưng và xóa $2$ vector ($4$ dòng) xung đột `Benign ↔ Attack` → còn `2,139,422` dòng.
- Tính mã băm 64-bit trên vector 47 chiều $h(x_i)$; các vector xuất hiện ở nhiều loại tấn công ($641$ vector / $1,384$ dòng) được giữ nguyên theo nhóm vào cùng một phân vùng, chia phân tầng thành **Train (`1,455,832` — `68.05%`) / Val (`205,077` — `9.59%`) / Held-out Test (`478,513` — `22.37%`)**.

### 3.3. Trọng số cân bằng căn bậc hai (`sqrt_balanced`)
Để tăng trọng số cho các họ tấn công hiếm mà không làm bùng nổ báo giả trên `Benign` (như cách nghịch đảo tuyến tính $N/N_c$), hàm `compute_sample_weights()` dùng hệ số căn bậc hai và chuẩn hóa trung bình về $1$:
$$w_c = \sqrt{\frac{N_{\text{train}}}{K \cdot N_c}}, \qquad \tilde{w}_i = \frac{w_{y_i}}{\frac{1}{N_{\text{train}}}\sum_{j=1}^{N_{\text{train}}} w_{y_j}}$$
trong đó $K=10$ và $N_c$ là số mẫu của lớp $c$ trong tập huấn luyện.

---

## 4. Kiến trúc AI & Công thức Toán học của 6 Mô hình

### 4.1. Mô hình chính — XGBoost Đa lớp (`multi:softprob`)
- **Kiến trúc (`src/train_multiclass_xgb.py`):** Học tăng cường độ dốc (Gradient Boosted Decision Trees) gồm $T = 203$ vòng lặp (`max_depth=10`, `min_child_weight=5`, `learning_rate` $\eta = 0.08$, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda` $\lambda = 1.0$, `weight_mode='sqrt_balanced'`, chọn qua 3-fold Stratified CV).
- **Dự đoán xác suất đa lớp (Softmax):** Với mỗi mẫu $x_i$, mô hình duy trì $K=10$ hàm điểm thô $z_{i,c}^{(T)} = \sum_{t=1}^{T} \eta f_{t,c}(x_i)$:
  $$P(y_i = c \mid x_i) = \frac{\exp\big(z_{i,c}^{(T)}\big)}{\sum_{k=0}^{K-1} \exp\big(z_{i,k}^{(T)}\big)}$$
- **Hàm mục tiêu có trọng số & xấp xỉ Taylor bậc 2 tại bước $t$:**
  $$\mathcal{L}^{(t)} = \sum_{i=1}^{N} \sum_{c=0}^{K-1} \tilde{w}_i \left[ g_{i,c} f_{t,c}(x_i) + \frac{1}{2} h_{i,c} f_{t,c}(x_i)^2 \right] + \sum_{c=0}^{K-1} \left( \gamma M_c + \frac{1}{2}\lambda \sum_{j=1}^{M_c} v_{c,j}^2 \right)$$
  trong đó $g_{i,c} = P^{(t-1)}(c \mid x_i) - \mathbb{I}(y_i = c)$ và $h_{i,c} = 2 P^{(t-1)}(c \mid x_i)\big(1 - P^{(t-1)}(c \mid x_i)\big)$ (hoặc dạng Hessian Softmax chuẩn), $M_c$ là số lá của cây lớp $c$, và $v_{c,j}$ là giá trị lá $j$.
- **Trọng số tối ưu tại nút lá $j$ và tiêu chuẩn tách nhánh (Split Gain):**
  $$v_{c,j}^* = -\frac{G_j}{H_j + \lambda}, \qquad \text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$
  với $G_j = \sum_{i \in I_j} \tilde{w}_i g_{i,c}$ và $H_j = \sum_{i \in I_j} \tilde{w}_i h_{i,c}$ (ràng buộc `min_child_weight`: $H_L, H_R \ge 5$).

### 4.2. Bagging Baseline — Random Forest 10 lớp (`src/train_multiclass_rf.py`)
- **Kiến trúc:** Tập hợp $B = 150$ cây quyết định độc lập (`max_depth=20`, `min_samples_leaf=2`, `max_features='sqrt'`, `weight_mode='sqrt_balanced'`).
- **Tách nút bằng độ bất thuần Gini có trọng số:** Tại mỗi nút chỉ xét ngẫu nhiên $m = \lfloor\sqrt{47}\rfloor = 6$ đặc trưng; với tỷ lệ trọng số lớp $p_c = \frac{\sum_{i \in S, y_i = c} \tilde{w}_i}{\sum_{i \in S} \tilde{w}_i}$:
  $$\text{Gini}(S) = 1 - \sum_{c=0}^{K-1} p_c^2$$
- **Tổng hợp dự đoán (Soft Voting):**
  $$\hat{P}(y = c \mid x) = \frac{1}{B} \sum_{b=1}^{B} \hat{P}_b(y = c \mid x)$$

### 4.3. Single-Tree Baseline — Decision Tree (`src/train_additional_baselines.py`)
- Sử dụng một cây CART duy nhất (`max_depth=14`, `min_samples_leaf=3`, `weight_mode='sqrt_balanced'`) tối ưu trực tiếp tiêu chuẩn $\text{Gini}(S)$ nêu trên, suy luận cực nhanh (`56.0 ms` cho `478k` luồng) nhưng phương sai cao hơn ensemble.

### 4.4. Linear Baseline — Multinomial Logistic Regression (`src/train_multiclass_logreg.py`)
- **Chuẩn hóa z-score (chỉ fit trên Train):** $z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$.
- **Mô hình tuyến tính Softmax + Regularization L2 (`C = 10.0`, `solver='lbfgs'`, `sqrt_balanced`):**
  $$P(y_i = c \mid z_i) = \frac{\exp(w_c^\top z_i + b_c)}{\sum_{k=0}^{K-1} \exp(w_k^\top z_i + b_k)}$$
  $$\min_{W, b}\; -\sum_{i=1}^{N} \tilde{w}_i \log P(y_i \mid z_i) + \frac{1}{2C} \|W\|_F^2$$

### 4.5. Neural Tabular Baseline — MLP (`src/train_additional_baselines.py`)
- **Kiến trúc:** Mạng nơ-ron truyền thẳng 2 lớp ẩn `(128, 64)` (`batch_size=2048`, `alpha=1e-4`, Adam `lr=1e-3`, early stopping dừng tại epoch `22`):
  $$h^{(1)} = \text{ReLU}(W^{(1)} z + b^{(1)}), \quad h^{(2)} = \text{ReLU}(W^{(2)} h^{(1)} + b^{(2)}), \quad \hat{P}(y \mid z) = \text{Softmax}(W^{(3)} h^{(2)} + b^{(3)})$$
  với $\text{ReLU}(u) = \max(0, u)$, tối ưu hàm mất mát Cross-Entropy cộng hiệu chuẩn L2: $-\frac{1}{N}\sum_i \log \hat{P}(y_i \mid z_i) + \frac{\alpha}{2}\sum_{\ell=1}^{3}\|W^{(\ell)}\|_F^2$.

### 4.6. Probabilistic Baseline — Gaussian Naive Bayes (`src/train_additional_baselines.py`)
- Giả định độc lập có điều kiện giữa $47$ đặc trưng đã chuẩn hóa:
  $$\hat{P}(y = c \mid z) \propto \pi_c \prod_{j=1}^{47} \frac{1}{\sqrt{2\pi(\sigma_{cj}^2 + \epsilon)}} \exp\left(-\frac{(z_j - \mu_{cj})^2}{2(\sigma_{cj}^2 + \epsilon)}\right)$$
  với `var_smoothing` $\epsilon = 10^{-6} \cdot \max_{c,j} \sigma_{cj}^2$. Do lưu lượng mạng có tương quan phi tuyến mạnh giữa các cột (byte, packet, duration, flags), giả định độc lập bị vi phạm nặng dẫn tới nhiều báo giả.

---

## 5. Hậu xử lý & Thước đo Đánh giá

1. **Tinh chỉnh hệ số nhân lớp trên `val` (`tune_class_multipliers_on_val`):**
   $$\hat{y}(x) = \arg\max_{c \in \{0,\dots,9\}} \big(m_c \cdot \hat{P}(y = c \mid x)\big), \quad m_0 = 1.0,\; m_c \in [0.4, 2.5]$$
   Tìm vector $m = (m_0, \dots, m_9)$ bằng coordinate ascent 3 vòng trên tập `val` để tối đa hóa **Macro F1**, ràng buộc tỷ lệ báo giả `Benign`:
   $$\text{FPR}_{\text{Benign}} = \frac{\text{FP}_{\text{Benign}}}{\text{FP}_{\text{Benign}} + \text{TN}_{\text{Benign}}} \le \max(0.005,\; \text{FPR}_{\text{base}} + 0.0005)$$
2. **Phát hiện xâm nhập nhị phân suy ra (`evaluate_derived_binary`):**
   $$p_{\text{attack}}(x) = 1 - \hat{P}(y = 0 \mid x), \qquad \hat{y}_{\text{bin}}(x) = \mathbb{I}\big(p_{\text{attack}}(x) \ge \theta^*\big)$$
   với $\theta^*$ chọn trên `val` ($\theta^* = 0.880$ cho XGBoost → đạt `F1 = 0.9995`).
3. **Các chỉ số đánh giá chính:**
   - **Macro F1 (10 lớp):** $\text{Macro-F1} = \frac{1}{10}\sum_{c=0}^{9} \frac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c}$ (nhạy với lớp hiếm như `Worms`, `Analysis`, `Backdoor`).
   - **5-Target Macro F1:** trung bình F1 trên 5 lớp mục tiêu chuẩn (`DoS`, `Exploits`, `Backdoor`, `Analysis`, `Reconnaissance`).
   - **Macro OvR PR-AUC:** trung bình diện tích dưới đường cong Precision–Recall One-vs-Rest trên 10 lớp.

---

## 6. Kịch bản Demo Video & Gợi ý Phân công Thành viên

- **Lệnh chạy demo trực tiếp:**
  ```bash
  python src/demo_case_study.py
  ```
- **Gợi ý chia phần cho 4 thành viên khi thuyết trình / quay video:**
  1. **Thành viên 1 — Bài toán & Nghiên cứu tương đương:** Giới thiệu bối cảnh SOC/NIDS, 10 lớp của `NF-UNSW-NB15-v3`, mất cân bằng lớp và so sánh với các nghiên cứu trước.
  2. **Thành viên 2 — Tiền xử lý dữ liệu & Kiểm toán TTL:** Trình bày 47 đặc trưng sạch, sửa `122,493` luồng `dur=0`, chia Group-Aware `0%` overlap và bằng chứng loại bỏ `MIN_TTL`/`MAX_TTL`.
  3. **Thành viên 3 — Kiến trúc AI & Công thức Toán học:** Giải thích trọng số `sqrt_balanced`, công thức hàm mục tiêu + Gain của XGBoost, nguyên lý 4 baseline + Random Forest, và bước `val_multipliers` + `1 - P(Benign)`.
  4. **Thành viên 4 — Thực nghiệm, Phân tích lỗi & Live Demo:** Trình bày bảng so sánh 6 mô hình, giải thích ca chồng lấn (`DoS`/`Backdoor` vs `Exploits`/`Fuzzers`), rồi chạy trực tiếp `src/demo_case_study.py` và `pytest` ngay trên màn hình.
