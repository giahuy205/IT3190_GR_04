# KẾT QUẢ THỰC NGHIỆM SO SÁNH CÁC MÔ HÌNH MACHINE LEARNING

| model | MAE | RMSE | R2 | train_time_sec |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: TB lịch sử (trạm, giờ, cuối tuần)** | 0.9368 | 1.8394 | 0.4256 | 0.0s |
| **Linear Regression** | 0.982 | 1.6529 | 0.5362 | 1.82s |
| **Decision Tree (max_depth=12)** | 0.8865 | 1.5715 | 0.5808 | 4.28s |
| **Random Forest (100 cây)** | 0.8663 | 1.5087 | 0.6136 | 45.64s |
| **XGBoost Regressor (Tối ưu)** | 0.8661 | 1.47 | 0.6331 | 6.92s |


*Ghi chú: Đánh giá độc lập trên tập kiểm thử (Test Set: 306,328 bản ghi) từ 2026-07-11 09:00:00.*