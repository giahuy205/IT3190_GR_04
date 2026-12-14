# IT3190 – Dự đoán Nhu cầu Thuê Xe đạp Công cộng tại các Trạm

> **Trường:** Đại học Bách khoa Hà Nội – Trường Công nghệ Thông tin và Truyền thông  
> **Học phần:** `IT3190` – Nhập môn Học máy và Khai phá dữ liệu  
> **Mã lớp:** `171145` · **Kì học:** `2026.1`  
> **Giảng viên hướng dẫn:** Nguyễn Kiêm Hiếu  
> **Nhóm thực hiện:** Nhóm 4 (`IT3190_GR_04`)  
> **Phạm vi dữ liệu:** Citi Bike – Phân hệ Jersey City (`10/2025 – 10/2026`) + Open-Meteo Weather API

---

## 👥 Thành viên Nhóm 4 & Phân công nhiệm vụ

| STT | Họ và tên | MSSV | Nhiệm vụ phụ trách | Tỉ lệ đóng góp |
| :---: | :--- | :---: | :--- | :---: |
| 1 | **Lương Hương Giang** | `20236027` | Tìm kiếm nguồn dữ liệu, tổng kết và viết báo cáo | 22% |
| 2 | **Dương Gia Huy** | `20236035` | Xử lý dữ liệu, xây dựng đặc trưng và phát triển giao diện Web (FE) | 22% |
| 3 | **Nguyễn Quang Linh** | `20236041` | Huấn luyện và đánh giá mô hình | 22% |
| 4 | **Đinh Xuân Thanh** | `20236054` | Tích hợp API thời tiết thực tế (Open-Meteo) và tái huấn luyện mô hình | 17% |
| 5 | **Đinh Khắc Hoàng** | `20236031` | Xây dựng phần lịch sử thuê và đối chiếu thực tế với dự báo mô hình | 17% |

---

## 📌 Giới thiệu đề tài

Hệ thống xe đạp chia sẻ công cộng (Bike-sharing System) thường xuyên gặp tình trạng mất cân bằng tại trạm (*Station Imbalance*): các trạm tại đầu mối giao thông hoặc khu dân cư nhanh chóng cạn xe vào giờ cao điểm sáng, trong khi các trạm tại khu văn phòng/tài chính lại bị đầy chỗ trả xe.

Đề tài phát biểu bài toán dưới dạng **Hồi quy có giám sát** trên chuỗi thời gian đa trạm nhằm dự đoán số lượt thuê xe bắt đầu tại từng trạm $s$ trong khung giờ $t$ (`demand ≥ 0`), giúp đơn vị vận hành chủ động điều phối xe (*rebalancing*) và hiển thị trạng thái trực quan qua ứng dụng Web Demo.

---

## 📊 Dữ liệu, Đặc trưng & Kết quả thực nghiệm

### 1. Quy mô dữ liệu & Tiền xử lý (`src/download_data.py`, `src/preprocess.py`, `src/weather_api.py`)
- **Dữ liệu giao dịch thô:** 13 tháng liên tiếp (`10/2025 – 10/2026`) từ Citi Bike AWS S3 (`JC-*.zip`) gồm **1.083.538 chuyến đi**; sau làm sạch nhiễu/ngoại lai còn **1.082.913 chuyến hợp lệ** trên **114 trạm** tại Jersey City (`76,3%` hội viên `member`, `23,7%` khách lẻ `casual`, thời lượng trung vị `6,2 phút`).
- **Lưới không gian – thời gian `[Trạm × Giờ]`:** Sinh lưới đầy đủ theo thời điểm xuất hiện đầu tiên (`first_seen`) thu được **1.023.828 mẫu** (`60,0%` khung giờ có `demand = 0`, trung bình `1,058` lượt/trạm/giờ, cực đại `69`). Sau khi loại các dòng thiếu độ trễ 24 giờ (`dropna()`), tập dữ liệu hoàn chỉnh gồm **1.021.092 bản ghi**, chia nghiêm ngặt theo dòng thời gian (`2026-07-11 09:00:00`):
  - **Tập huấn luyện (Train – 70%):** `714.764` mẫu.
  - **Tập kiểm thử (Test – 30%):** `306.328` mẫu (`11/07/2026 – 31/10/2026`).
- **Dữ liệu thời tiết & Lịch sử đối chiếu:**
  - `jc_weather_hourly.csv`: `9.528` bản ghi khí tượng theo giờ tại Jersey City (`40.722, -74.045`) từ **Open-Meteo Historical Archive API** (múi giờ `America/New_York`).
  - `station_daily_history.csv`: `42.554` bản ghi tổng nhu cầu thực tế theo ngày phục vụ mục *Lịch sử thuê*.
  - `station_daily_pred.csv`: `12.809` bản ghi dự báo trên tập Test phục vụ đối chiếu ngoài mẫu (*out-of-sample*).

### 2. Bộ 23 đặc trưng đầu vào hoàn chỉnh (5 nhóm)
| Nhóm đặc trưng | Số lượng | Các biến sử dụng |
| :--- | :---: | :--- |
| **Thời gian cơ bản & Lịch** | 7 | `hour`, `dayofweek`, `month`, `is_weekend`, `is_holiday`, `season`, `is_rush` |
| **Mã hóa tuần hoàn** | 4 | `hour_sin`, `hour_cos`, `month_sin`, `month_cos` |
| **Không gian & Trạm** | 3 | `lat`, `lon`, `station_mean` *(target encoding chỉ tính trên Train)* |
| **Độ trễ chuỗi thời gian** | 4 | `demand_lag_1h`, `demand_lag_2h`, `demand_lag_24h`, `rolling_mean_3h` |
| **Thời tiết thực tế (Open-Meteo)** | 5 | `temperature`, `precipitation`, `wind_speed`, `humidity`, `weather_code` |

### 3. Bảng đối sánh 5 mô hình trên Test Set (`306.328` bản ghi, 23 đặc trưng)

Số liệu trích xuất từ [`results.json`](results.json) và [`models/model_comparison_results.md`](models/model_comparison_results.md):

| Mô hình | MAE (lượt/giờ) | RMSE (lượt/giờ) | R² Score | Thời gian train (s) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline: TB lịch sử (trạm, giờ, cuối tuần) | 0.9368 | 1.8394 | 0.4256 | 0.00s |
| Linear Regression (One-Hot + 4 biến thời tiết) | 0.9820 | 1.6529 | 0.5362 | 1.82s |
| Decision Tree (`max_depth=12`) | 0.8865 | 1.5715 | 0.5808 | 4.28s |
| Random Forest (`100 cây`) | 0.8663 | 1.5087 | 0.6136 | 45.64s |
| **XGBoost Regressor (Tối ưu — Được chọn)** | **0.8661** | **1.4700** | **0.6331** | **6.92s** |

> [!TIP]
> - **XGBoost Regressor** dẫn đầu đồng thời cả 3 độ đo (`MAE = 0.8661`, `RMSE = 1.4700`, `R² = 0.6331`) và huấn luyện nhanh gấp **6,6 lần** Random Forest (`6.92s` vs `45.64s`).
> - Khi bổ sung 5 biến thời tiết thực tế từ Open-Meteo (`18 → 23` đặc trưng), XGBoost cải thiện rõ rệt (**R²:** `0.6251 → 0.6331`, **RMSE:** `1.4861 → 1.4700`, **MAE:** `0.8726 → 0.8661`) và đạt MAE thấp hơn Random Forest trên toàn bộ **10/10 trạm đông nhất** (tại Grove St PATH: `2.283` vs `2.601`).

---

## 📁 Cấu trúc thư mục

```text
IT3190_GR_04/
├── .streamlit/
│   └── config.toml                    # Cấu hình theme giao diện Streamlit
├── data/
│   ├── raw/                           # Tệp .zip / .csv thô tải từ Citi Bike S3 (gitignored)
│   └── processed/
│       ├── jc_weather_hourly.csv      # Chuỗi khí tượng theo giờ Open-Meteo (9.528 dòng)
│       ├── stations_meta.csv          # Danh mục 114 trạm và tọa độ phục vụ bản đồ
│       ├── station_hourly_profile.csv # Hồ sơ nhu cầu TB (trạm, giờ, cuối tuần)
│       ├── station_daily_history.csv  # Lịch sử nhu cầu thực tế theo ngày (42.554 dòng)
│       ├── station_daily_pred.csv     # Dự báo Test set theo ngày (12.809 dòng) để đối chiếu
│       └── data_stats.json            # Thống kê tổng hợp tập dữ liệu
├── figures/
│   ├── fig1_eda.png                   # Biểu đồ khám phá dữ liệu (EDA)
│   └── fig2_prediction.png            # Chuỗi thực tế vs. dự báo tại Grove St PATH
├── models/
│   ├── best_model.pkl                 # Mô hình XGBoost tối ưu đóng gói kèm 23 đặc trưng
│   ├── model_comparison_results.csv   # Bảng đối sánh định lượng (CSV)
│   └── model_comparison_results.md    # Bảng đối sánh định lượng (Markdown)
├── src/
│   ├── download_data.py               # Script tải tự động 13 tháng JC-*.zip từ Citi Bike S3
│   ├── weather_api.py                 # Tích hợp Open-Meteo Archive & Forecast API + fallback cache
│   ├── preprocess.py                  # Pipeline làm sạch, lưới [Trạm × Giờ], thời tiết & lag
│   ├── train.py                       # Huấn luyện 5 mô hình, đối chứng & xuất bảng/biểu đồ
│   └── generate_charts.py             # Sinh biểu đồ EDA bổ sung
├── app.py                             # Web Demo Streamlit + bản đồ Pydeck
├── results.json                       # Số liệu chi tiết mô hình, feature importance & top trạm
├── Group04_Baocao.pdf                 # Báo cáo Bài tập lớn hoàn chỉnh (21 trang)
├── Group04_Slide.pdf                  # Slide thuyết trình (15 slide)
├── Group04_Slide.pptx                 # Tệp PowerPoint gốc
├── DE_XUAT_DE_TAI.md                  # Đề xuất đề tài
├── BAO_CAO_TIEN_DO.md                 # Báo cáo tiến độ giữa kỳ
└── requirements.txt
```

---

## 🚀 Hướng dẫn cài đặt & Khởi chạy

### 1. Cài đặt thư viện phụ thuộc
```bash
pip install -r requirements.txt
```

### 2. Khởi chạy Ứng dụng Web Demo (Streamlit)
```bash
python -m streamlit run app.py
```
Các chức năng chính trên giao diện [`app.py`](app.py):
- **Bố cục 2 cột kiểu Google Maps (`60%` Bản đồ Pydeck – `40%` Bảng thông tin trạm):** Tô màu 114 trạm theo 3 mức tải (`< 5`, `5–14`, `≥ 15` xe/giờ), hỗ trợ click chọn trực tiếp trên bản đồ hoặc tìm nhanh qua `st.selectbox`.
- **Thời tiết tự động Open-Meteo API & Chế độ Giả lập:** Ở chế độ *Tự động*, tự điều phối **Open-Meteo Forecast API** (16 ngày tới) hoặc **Historical Archive API** (quá khứ), có dự phòng đọc cache `jc_weather_hourly.csv` khi mất mạng; hỗ trợ chuyển sang *Nhập tay giả lập* để kiểm thử kịch bản thời tiết.
- **Dự báo 24 giờ & Gợi ý điều phối:** Hiển thị lượt thuê giờ chọn, tổng cả ngày, khung giờ cao điểm, khuyến nghị điều phối xe cùng biểu đồ đường và bảng số liệu 24 giờ.
- **Lịch sử thuê & Đối chiếu ngoài mẫu (`7 / 30 / 90` ngày):** Hiển thị 3 chỉ số (`TB/ngày`, `Đỉnh cao nhất`, `Cuối tuần vs ngày thường`) và đồ thị đối chiếu đường *Thực tế* với đường *Dự báo model* trên giai đoạn Test.

### 3. Tái lập quy trình xử lý dữ liệu & huấn luyện (Tùy chọn)
```bash
# Bước 1: Tải dữ liệu 13 tháng từ Citi Bike AWS S3
python src/download_data.py --mode all

# Bước 2: Tiền xử lý dữ liệu, đồng bộ Open-Meteo & tạo 23 đặc trưng
python src/preprocess.py

# Bước 3: Huấn luyện 5 mô hình, đóng gói best_model.pkl & xuất kết quả/biểu đồ
python src/train.py
```

---


