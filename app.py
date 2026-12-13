import os
import sys
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from weather_api import (
    WEATHER_FEATURE_COLS,
    fetch_weather_for_date,
    manual_inputs_to_weather_features,
    wmo_to_sky_status,
)

# Cấu hình trang Streamlit (ẩn sidebar mặc định để bản đồ chiếm trọn 60% chiều ngang)
st.set_page_config(
    page_title="Citi Bike Jersey City - Bản đồ Dự báo Nhu cầu",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS: Theme Google Maps, ẩn topbar Deploy, khóa cuộn toàn trang
st.markdown(
    """
    <style>
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        .stDeployButton,
        #MainMenu {
            display: none !important;
        }
        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            height: 100vh !important;
            max-height: 100vh !important;
            overflow: hidden !important;
            background-color: #f8f9fa !important;
            color: #202124 !important;
            font-family: 'Segoe UI', Roboto, Arial, sans-serif !important;
        }
        .block-container {
            padding-top: 0.6rem !important;
            padding-bottom: 0.25rem !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
            max-width: 100% !important;
        }
        /* Thẻ giao diện kiểu Google Maps */
        .gm-card {
            background: #ffffff;
            border: 1px solid #dadce0;
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 10px;
            box-shadow: 0 1px 3px rgba(60, 64, 67, 0.08);
        }
        .gm-title {
            font-size: 17px;
            font-weight: 600;
            color: #202124;
            margin: 0 0 4px 0;
            line-height: 1.3;
        }
        .gm-sub {
            font-size: 12.5px;
            color: #5f6368;
            line-height: 1.5;
            margin: 0;
        }
        .gm-section-title {
            font-size: 13px;
            font-weight: 600;
            color: #5f6368;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin: 0 0 10px 0;
        }
        .gm-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px 14px;
            margin-bottom: 10px;
        }
        .gm-stat-label {
            font-size: 12px;
            color: #5f6368;
            margin-bottom: 2px;
        }
        .gm-stat-val {
            font-size: 16px;
            font-weight: 600;
            color: #202124;
        }
        .gm-pill {
            display: block;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 500;
            margin-top: 4px;
        }
        .gm-pill-low { background: #e6f4ea; color: #137333; border: 1px solid #ceead6; }
        .gm-pill-med { background: #fef7e0; color: #b06000; border: 1px solid #feefc3; }
        .gm-pill-high { background: #fce8e6; color: #c5221f; border: 1px solid #fad2cf; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(__file__)
META_PATH = os.path.join(BASE_DIR, "data", "processed", "stations_meta.csv")
PROFILE_PATH = os.path.join(BASE_DIR, "data", "processed", "station_hourly_profile.csv")
HISTORY_PATH = os.path.join(BASE_DIR, "data", "processed", "station_daily_history.csv")
DAILY_PRED_PATH = os.path.join(BASE_DIR, "data", "processed", "station_daily_pred.csv")
WEATHER_CACHE_PATH = os.path.join(BASE_DIR, "data", "processed", "jc_weather_hourly.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")

US_HOLIDAYS = pd.to_datetime([
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
    "2025-10-13", "2025-11-11", "2025-11-27", "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19", "2026-07-03", "2026-07-04",
    "2026-09-07", "2026-10-12", "2026-11-11", "2026-11-26", "2026-12-25"
])

SKY_OPTIONS = ["Nắng", "Nhiều mây", "Mưa nhỏ", "Mưa to"]
SKY_ICONS = {"Nắng": "☀️", "Nhiều mây": "☁️", "Mưa nhỏ": "🌦️", "Mưa to": "🌧️"}


@st.cache_data
def load_station_meta():
    if os.path.exists(META_PATH):
        df = pd.read_csv(META_PATH)
        if "lng" in df.columns and "lon" not in df.columns:
            df["lon"] = df["lng"]
        if "station_name" in df.columns and "name" not in df.columns:
            df["name"] = df["station_name"]
        return df.sort_values("total_trips", ascending=False).reset_index(drop=True)
    return pd.DataFrame([
        {"station_id": "JC115", "name": "Grove St PATH", "lat": 40.7195, "lon": -74.0431, "total_trips": 50000},
        {"station_id": "JC012", "name": "Newport Pkwy", "lat": 40.7287, "lon": -74.0321, "total_trips": 42000},
        {"station_id": "JC001", "name": "Exchange Place", "lat": 40.7163, "lon": -74.0334, "total_trips": 38000},
    ])


@st.cache_data
def load_hourly_profile():
    """Tải bảng tra cứu nhu cầu trung bình lịch sử theo (station_id, hour, is_weekend)."""
    if os.path.exists(PROFILE_PATH):
        df = pd.read_csv(PROFILE_PATH)
        return {
            (str(r.station_id), int(r.hour), int(r.is_weekend)): float(r.demand)
            for r in df.itertuples(index=False)
        }
    return {}


@st.cache_data
def load_daily_history():
    """Tải lịch sử nhu cầu theo ngày của từng trạm (mục 'Lịch sử thuê')."""
    if os.path.exists(HISTORY_PATH):
        df = pd.read_csv(HISTORY_PATH, parse_dates=["date"])
        if "is_weekend" not in df.columns:
            df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)
        return df
    return pd.DataFrame()


@st.cache_data
def load_daily_predictions():
    """Tải tổng dự báo theo ngày của mô hình trên giai đoạn Test (để đè lên lịch sử)."""
    if os.path.exists(DAILY_PRED_PATH):
        return pd.read_csv(DAILY_PRED_PATH, parse_dates=["date"])
    return pd.DataFrame()


@st.cache_resource
def load_trained_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_data(ttl=1800, show_spinner=False)
def load_weather_for_date(date_iso):
    """Lấy thời tiết 24h từ Open-Meteo API; fallback sang cache lịch sử nếu offline."""
    df, source, err = fetch_weather_for_date(date_iso)
    if df is not None:
        return df, source, None

    if os.path.exists(WEATHER_CACHE_PATH):
        cache_df = pd.read_csv(WEATHER_CACHE_PATH, parse_dates=["hour_ts"])
        target_d = pd.to_datetime(date_iso).date()
        day_df = cache_df[cache_df["hour_ts"].dt.date == target_d].copy()
        if not day_df.empty:
            day_df["hour"] = day_df["hour_ts"].dt.hour
            full = pd.DataFrame({"hour": list(range(24))}).merge(day_df, on="hour", how="left").ffill().bfill()
            return full, "Cache lịch sử nội bộ (jc_weather_hourly.csv)", None

    return None, source, err


def model_uses_weather(model_pkg):
    if not model_pkg:
        return False
    fcols = set(model_pkg.get("feature_cols", []))
    return all(col in fcols for col in WEATHER_FEATURE_COLS)


def calculate_weather_factor(temp, sky_status, rain_prob, wind_speed):
    """Hệ số ảnh hưởng tổng hợp từ thời tiết nhập tay."""
    factor = 1.0
    if temp < 5:
        factor *= 0.65
    elif temp < 15:
        factor *= 0.85
    elif temp > 35:
        factor *= 0.80

    sky_multipliers = {
        "Nắng": 1.0,
        "Nhiều mây": 0.92,
        "Mưa nhỏ": 0.65,
        "Mưa to": 0.30,
    }
    factor *= sky_multipliers.get(sky_status, 1.0)
    factor *= max(0.35, 1.0 - 0.55 * (rain_prob / 100.0))

    if wind_speed > 30:
        factor *= 0.75
    elif wind_speed > 20:
        factor *= 0.90

    return factor


def build_feature_rows(stations_df, profile_map, model_pkg, date_val, hour_val, weather_feats=None):
    """Tạo ma trận đặc trưng cho danh sách trạm tại một khung giờ cụ thể."""
    st_mean_map = model_pkg.get("station_mean_map", {}) if model_pkg else {}
    gmean = model_pkg.get("global_mean", 1.0) if model_pkg else 1.0
    w_feats = weather_feats or {
        "temperature": 24.0,
        "precipitation": 0.0,
        "wind_speed": 10.0,
        "humidity": 55.0,
        "weather_code": 0,
    }

    dayofweek = date_val.weekday()
    month = date_val.month
    is_weekend = 1 if dayofweek >= 5 else 0
    is_holiday = 1 if pd.Timestamp(date_val).normalize() in US_HOLIDAYS else 0
    season = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}[month]
    is_rush = 1 if (hour_val in [7, 8, 9, 17, 18, 19] and is_weekend == 0) else 0

    hour_sin = np.sin(2 * np.pi * hour_val / 24)
    hour_cos = np.cos(2 * np.pi * hour_val / 24)
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    h_lag1 = (hour_val - 1) % 24
    h_lag2 = (hour_val - 2) % 24
    h_lag3 = (hour_val - 3) % 24

    rows = []
    for r in stations_df.itertuples(index=False):
        sid = str(r.station_id)
        s_mean = st_mean_map.get(sid, gmean)
        fallback = s_mean * (1.8 if is_rush else 0.8)

        lag_1h = profile_map.get((sid, h_lag1, is_weekend), fallback)
        lag_2h = profile_map.get((sid, h_lag2, is_weekend), fallback)
        lag_3h = profile_map.get((sid, h_lag3, is_weekend), fallback)
        lag_24h = profile_map.get((sid, hour_val, is_weekend), fallback)
        rolling_3h = (lag_1h + lag_2h + lag_3h) / 3.0

        row_dict = {
            "hour": hour_val,
            "dayofweek": dayofweek,
            "month": month,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "season": season,
            "is_rush": is_rush,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "lat": r.lat,
            "lon": r.lon,
            "station_mean": s_mean,
            "demand_lag_1h": lag_1h,
            "demand_lag_2h": lag_2h,
            "demand_lag_24h": lag_24h,
            "rolling_mean_3h": rolling_3h,
            "temperature": w_feats["temperature"],
            "precipitation": w_feats["precipitation"],
            "wind_speed": w_feats["wind_speed"],
            "humidity": w_feats["humidity"],
            "weather_code": w_feats["weather_code"],
        }
        rows.append(row_dict)

    df_rows = pd.DataFrame(rows)
    if model_pkg and "feature_cols" in model_pkg:
        return df_rows[model_pkg["feature_cols"]]
    return df_rows


def predict_all_stations(stations_df, profile_map, model_pkg, date_val, hour_val, temp, sky_status, rain_prob, wind, weather_feats=None):
    """Dự đoán đồng thời cho toàn bộ 114 trạm tại khung giờ đang chọn."""
    if model_pkg is None:
        w_factor = calculate_weather_factor(temp, sky_status, rain_prob, wind)
        base = 12 if (7 <= hour_val <= 9 or 17 <= hour_val <= 19) else 4
        return np.full(len(stations_df), int(round(base * w_factor)))

    uses_weather = model_uses_weather(model_pkg)
    w_feats = weather_feats or manual_inputs_to_weather_features(sky_status, temp, rain_prob, wind)
    features = build_feature_rows(stations_df, profile_map, model_pkg, date_val, hour_val, w_feats)
    preds = np.clip(model_pkg["model"].predict(features), 0, None)
    if not uses_weather:
        preds = preds * calculate_weather_factor(temp, sky_status, rain_prob, wind)
    return np.round(preds).astype(int)


def predict_station_24h(station_row, profile_map, model_pkg, date_val, temp, sky_status, rain_prob, wind, weather_24h_list=None):
    """Dự đoán chuỗi 24 giờ cho riêng trạm đang chọn."""
    single_df = pd.DataFrame([station_row])
    if model_pkg is None:
        w_factor = calculate_weather_factor(temp, sky_status, rain_prob, wind)
        return [
            int(round((15 if (7 <= h <= 9 or 17 <= h <= 19) else 5) * w_factor))
            for h in range(24)
        ]

    uses_weather = model_uses_weather(model_pkg)
    fallback_feats = manual_inputs_to_weather_features(sky_status, temp, rain_prob, wind)
    all_hours_features = pd.concat(
        [
            build_feature_rows(
                single_df,
                profile_map,
                model_pkg,
                date_val,
                h,
                weather_24h_list[h] if weather_24h_list and h < len(weather_24h_list) else fallback_feats,
            )
            for h in range(24)
        ],
        ignore_index=True,
    )
    preds = np.clip(model_pkg["model"].predict(all_hours_features), 0, None)
    if not uses_weather:
        preds = preds * calculate_weather_factor(temp, sky_status, rain_prob, wind)
    return np.round(preds).astype(int).tolist()


def classify_load(demand_val):
    if demand_val >= 15:
        return "Cao điểm", "🔴 Cao điểm", "🚚 Cần điều phối thêm xe", "gm-pill-high"
    if demand_val >= 5:
        return "Trung bình", "🟡 Trung bình", "👀 Theo dõi thêm nguồn xe", "gm-pill-med"
    return "Thấp", "🟢 Ổn định", "✅ Đủ nguồn cung xe", "gm-pill-low"


def render_history_section(history_df, pred_df, station_id, station_name):
    """Mục 'Lịch sử thuê': chuỗi nhu cầu thực tế theo ngày + đường dự báo Test đè lên."""
    st.markdown(
        f'<div class="gm-section-title">📅 Lịch sử thuê — {station_name}</div>',
        unsafe_allow_html=True,
    )
    if history_df.empty or station_id not in set(history_df["station_id"]):
        st.caption("Chưa có dữ liệu lịch sử. Hãy chạy `python src/preprocess.py` để sinh station_daily_history.csv.")
        return

    h = history_df[history_df["station_id"] == station_id].sort_values("date")
    n_days = st.radio(
        "Khoảng thời gian",
        options=[7, 30, 90],
        index=1,
        format_func=lambda d: f"{d} ngày",
        horizontal=True,
        label_visibility="collapsed",
    )
    h_win = h.tail(n_days).set_index("date")

    # 3 ô thống kê nhanh trong khoảng đang chọn
    mean_daily = h_win["demand"].mean()
    peak_val = h_win["demand"].max()
    peak_date = h_win["demand"].idxmax()
    wk = h_win.loc[h_win["is_weekend"] == 1, "demand"]
    wd = h_win.loc[h_win["is_weekend"] == 0, "demand"]
    weekend_delta = (wk.mean() / wd.mean() - 1.0) * 100.0 if len(wk) and len(wd) and wd.mean() > 0 else 0.0
    st.markdown(
        f"""
        <div class="gm-grid" style="grid-template-columns: 1fr 1fr 1fr;">
            <div>
                <div class="gm-stat-label">TB / ngày</div>
                <div class="gm-stat-val">{mean_daily:.1f} lượt</div>
            </div>
            <div>
                <div class="gm-stat-label">Đỉnh cao nhất</div>
                <div class="gm-stat-val">{peak_val:.0f} · {peak_date.strftime('%d/%m')}</div>
            </div>
            <div>
                <div class="gm-stat-label">Cuối tuần vs ngày thường</div>
                <div class="gm-stat-val">{weekend_delta:+.0f}%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Biểu đồ: thực tế (xám) + dự báo model (xanh) đè lên phần giai đoạn Test
    chart_df = h_win[["demand"]].rename(columns={"demand": "Thực tế"})
    if not pred_df.empty and station_id in set(pred_df["station_id"]):
        p = pred_df[pred_df["station_id"] == station_id].sort_values("date")
        p = p[p["date"].isin(h_win.index)]
        if len(p):
            chart_df = chart_df.join(p.set_index("date")["pred"].rename("Dự báo model"))
    colors = ["#5f6368", "#1a73e8"] if "Dự báo model" in chart_df.columns else "#5f6368"
    st.line_chart(chart_df, color=colors, height=210)

    if "Dự báo model" in chart_df.columns:
        st.caption(
            "Đường xanh 'Dự báo model' chỉ phủ giai đoạn Test (từ 11/07/2026) — "
            "phản ánh năng lực dự đoán ngoài mẫu (out-of-sample), không phải học vẹt trên tập Train."
        )


def init_session_state(stations_df):
    if "selected_station_id" not in st.session_state:
        st.session_state.selected_station_id = str(stations_df.iloc[0]["station_id"])
    if "w_mode" not in st.session_state:
        st.session_state.w_mode = "Tự động (Open-Meteo API)"
    if "w_sky" not in st.session_state:
        st.session_state.w_sky = "Nắng"
    if "w_temp" not in st.session_state:
        st.session_state.w_temp = 24
    if "w_rain_prob" not in st.session_state:
        st.session_state.w_rain_prob = 0
    if "w_wind" not in st.session_state:
        st.session_state.w_wind = 10


def main():
    stations_df = load_station_meta()
    profile_map = load_hourly_profile()
    model_pkg = load_trained_model()
    history_df = load_daily_history()
    daily_pred_df = load_daily_predictions()
    init_session_state(stations_df)

    # THANH ĐIỀU KHIỂN GỌN PHÍA TRÊN (Tìm trạm, Ngày, Giờ)
    top_title, top_search, top_date, top_hour = st.columns([0.34, 0.30, 0.16, 0.20], gap="small")

    with top_title:
        st.markdown(
            f"""
            <div style="padding-top: 2px;">
                <div style="font-size: 19px; font-weight: 700; color: #202124;">🚲 Citi Bike Jersey City</div>
                <div style="font-size: 12px; color: #5f6368;">Mô hình: <b>{model_pkg['model_name'] if model_pkg else 'Baseline'}</b> · {len(stations_df)} trạm</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    station_ids = stations_df["station_id"].astype(str).tolist()
    station_names_map = dict(zip(station_ids, stations_df["name"].tolist()))
    current_idx = (
        station_ids.index(st.session_state.selected_station_id)
        if st.session_state.selected_station_id in station_ids
        else 0
    )

    def on_search_change():
        st.session_state.selected_station_id = st.session_state.top_station_select

    with top_search:
        st.selectbox(
            "🔍 Tìm nhanh trạm",
            options=station_ids,
            index=current_idx,
            format_func=lambda sid: f"{station_names_map.get(sid, sid)} ({sid})",
            key="top_station_select",
            on_change=on_search_change,
        )

    with top_date:
        selected_date = st.date_input("📅 Ngày dự báo")

    with top_hour:
        selected_hour = st.slider("⏰ Khung giờ", 0, 23, 8)

    # Xác định dữ liệu thời tiết: Tự động từ Open-Meteo API hoặc Nhập tay giả lập
    weather_df_24h = None
    weather_source = "Nhập tay giả lập"
    weather_error = None
    weather_24h_list = None
    precip_mm = 0.0
    humidity_pct = 55

    if st.session_state.w_mode == "Tự động (Open-Meteo API)":
        weather_df_24h, api_source, weather_error = load_weather_for_date(selected_date.isoformat())
        if weather_df_24h is not None and not weather_df_24h.empty:
            weather_source = api_source
            weather_24h_list = [
                {
                    "temperature": float(r.temperature),
                    "precipitation": float(r.precipitation),
                    "wind_speed": float(r.wind_speed),
                    "humidity": float(r.humidity),
                    "weather_code": int(r.weather_code),
                }
                for r in weather_df_24h.sort_values("hour").itertuples(index=False)
            ]
            w_row = weather_df_24h[weather_df_24h["hour"] == selected_hour].iloc[0]
            temp = round(float(w_row["temperature"]), 1)
            precip_mm = round(float(w_row["precipitation"]), 2)
            rain_prob = int(w_row.get("rain_prob", 0))
            wind = round(float(w_row["wind_speed"]), 1)
            humidity_pct = int(round(float(w_row["humidity"])))
            sky_status = wmo_to_sky_status(w_row["weather_code"], precip_mm)
            current_weather_feats = weather_24h_list[selected_hour]
        else:
            temp = st.session_state.w_temp
            sky_status = st.session_state.w_sky
            rain_prob = st.session_state.w_rain_prob
            wind = st.session_state.w_wind
            current_weather_feats = manual_inputs_to_weather_features(sky_status, temp, rain_prob, wind)
            precip_mm = current_weather_feats["precipitation"]
            humidity_pct = int(current_weather_feats["humidity"])
    else:
        temp = st.session_state.w_temp
        sky_status = st.session_state.w_sky
        rain_prob = st.session_state.w_rain_prob
        wind = st.session_state.w_wind
        current_weather_feats = manual_inputs_to_weather_features(sky_status, temp, rain_prob, wind)
        precip_mm = current_weather_feats["precipitation"]
        humidity_pct = int(current_weather_feats["humidity"])

    # Dự đoán đồng thời toàn bộ 114 trạm
    map_df = stations_df.copy()
    map_df["station_id"] = map_df["station_id"].astype(str)
    map_df["pred_demand"] = predict_all_stations(
        map_df,
        profile_map,
        model_pkg,
        selected_date,
        selected_hour,
        temp,
        sky_status,
        rain_prob,
        wind,
        weather_feats=current_weather_feats,
    )
    map_df["load_label"] = map_df["pred_demand"].apply(lambda x: classify_load(x)[0])
    map_df["total_trips_fmt"] = map_df["total_trips"].apply(lambda x: f"{int(x):,}")

    # Bảng màu Google Maps: Green (#34A853), Yellow (#FBBC04), Red (#EA4335)
    map_df["color_r"] = np.where(map_df["pred_demand"] >= 15, 234, np.where(map_df["pred_demand"] >= 5, 251, 52))
    map_df["color_g"] = np.where(map_df["pred_demand"] >= 15, 67, np.where(map_df["pred_demand"] >= 5, 188, 168))
    map_df["color_b"] = np.where(map_df["pred_demand"] >= 15, 53, np.where(map_df["pred_demand"] >= 5, 4, 83))
    # Kích thước nhỏ gọn theo pixel (4.5px - 7.5px)
    map_df["radius"] = np.where(map_df["pred_demand"] >= 15, 7.5, np.where(map_df["pred_demand"] >= 5, 6.0, 4.5))

    # BỐ CỤC CHÍNH 60% TRÁI (BẢN ĐỒ CỐ ĐỊNH) - 40% PHẢI (CUỘN ĐỘC LẬP)
    col_map, col_detail = st.columns([0.60, 0.40], gap="medium")

    with col_map:
        selected_row_df = map_df[map_df["station_id"] == st.session_state.selected_station_id]
        if selected_row_df.empty:
            selected_row_df = map_df.iloc[[0]]

        # Vòng tròn viền Google Blue cho trạm đang chọn (radius_units dùng pdk.types.String)
        highlight_layer = pdk.Layer(
            "ScatterplotLayer",
            id="selected-highlight",
            data=selected_row_df,
            get_position=["lon", "lat"],
            get_fill_color=[26, 115, 232, 50],
            get_line_color=[26, 115, 232, 255],
            stroked=True,
            line_width_min_pixels=2.5,
            radius_units=pdk.types.String("pixels"),
            get_radius=12,
            pickable=False,
        )

        # Lớp chính 114 trạm với chấm nhỏ gọn đúng tỷ lệ màn hình
        stations_layer = pdk.Layer(
            "ScatterplotLayer",
            id="stations-layer",
            data=map_df,
            get_position=["lon", "lat"],
            get_fill_color=["color_r", "color_g", "color_b", 235],
            get_line_color=[255, 255, 255, 240],
            stroked=True,
            line_width_min_pixels=1.2,
            radius_units=pdk.types.String("pixels"),
            get_radius="radius",
            pickable=True,
            auto_highlight=True,
            highlight_color=[26, 115, 232, 180],
        )

        view_state = pdk.ViewState(
            latitude=40.722,
            longitude=-74.045,
            zoom=13.0,
            pitch=0,
        )

        deck = pdk.Deck(
            layers=[highlight_layer, stations_layer],
            initial_view_state=view_state,
            map_provider="carto",
            map_style="road",
            tooltip={
                "html": (
                    "<div style='font-family:Segoe UI,sans-serif; padding:4px 6px;'>"
                    "<b style='font-size:13px;'>{name}</b><br/>"
                    "<span style='color:#cbd5e1; font-size:11.5px;'>Mã trạm: {station_id}</span><br/>"
                    "<span style='font-size:12.5px;'>Dự báo " + f"{selected_hour:02d}:00" + ": <b>{pred_demand} lượt/giờ</b> ({load_label})</span>"
                    "</div>"
                ),
                "style": {"backgroundColor": "#202124", "color": "#ffffff", "borderRadius": "8px"},
            },
        )

        event = st.pydeck_chart(
            deck,
            height=540,
            on_select="rerun",
            selection_mode="single-object",
            key="jc_google_map",
        )

        # Chú thích nổi ở góc dưới-trái bản đồ, mặc định mở, click để thu gọn
        st.markdown(
            """
            <div style="position: relative; height: 0; width: 100%; z-index: 999;">
                <details open style="
                    position: absolute;
                    bottom: 36px;
                    left: 12px;
                    background: rgba(255, 255, 255, 0.96);
                    backdrop-filter: blur(6px);
                    border: 1px solid #dadce0;
                    border-radius: 10px;
                    padding: 8px 12px;
                    box-shadow: 0 2px 8px rgba(60, 64, 67, 0.18);
                    font-size: 12px;
                    color: #202124;
                    min-width: 195px;
                ">
                    <summary style="cursor: pointer; font-weight: 600; color: #202124; outline: none; user-select: none;">
                        🗺️ Chú thích mức tải
                    </summary>
                    <div style="margin-top: 6px; line-height: 1.6;">
                        🟢 <b>Thấp:</b> &lt; 5 xe/giờ<br/>
                        🟡 <b>Trung bình:</b> 5 – 14 xe/giờ<br/>
                        🔴 <b>Cao điểm:</b> ≥ 15 xe/giờ<br/>
                        <span style="color: #5f6368; font-size: 11px;">Di chuột xem nhanh · Click chọn trạm</span>
                    </div>
                </details>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if event and hasattr(event, "selection") and event.selection:
            selected_objs = event.selection.get("objects", {}).get("stations-layer", [])
            if selected_objs:
                clicked_id = str(selected_objs[0].get("station_id", ""))
                if clicked_id and clicked_id != st.session_state.selected_station_id:
                    st.session_state.selected_station_id = clicked_id
                    st.rerun()

    # Dữ liệu chi tiết trạm đang chọn
    st_row = map_df[map_df["station_id"] == st.session_state.selected_station_id].iloc[0]
    pred_val = int(st_row["pred_demand"])
    _, load_badge, rebalance_msg, pill_cls = classify_load(pred_val)
    demands_24h = predict_station_24h(
        st_row,
        profile_map,
        model_pkg,
        selected_date,
        temp,
        sky_status,
        rain_prob,
        wind,
        weather_24h_list=weather_24h_list,
    )
    total_24h = sum(demands_24h)
    peak_val = max(demands_24h)
    peak_hour = demands_24h.index(peak_val)

    # CỘT PHẢI 40%: Cuộn độc lập, thẻ đồng bộ kích thước chữ Google Maps
    with col_detail:
        with st.container(height=540, border=False):
            # 1. KHỐI THỜI TIẾT (TỰ ĐỘNG API THẬT / NHẬP TAY GIẢ LẬP)
            sky_icon = SKY_ICONS.get(sky_status, "☀️")
            mode_tag = "API thật" if weather_df_24h is not None else "Giả lập"
            weather_summary = (
                f"{sky_icon} Thời tiết ({mode_tag}): {temp}°C · {sky_status} · "
                f"Mưa {precip_mm} mm ({rain_prob}%) · Gió {wind} km/h"
            )
            with st.expander(weather_summary, expanded=False):
                st.radio(
                    "Nguồn dữ liệu thời tiết",
                    options=["Tự động (Open-Meteo API)", "Nhập tay giả lập"],
                    key="w_mode",
                    horizontal=True,
                )
                if st.session_state.w_mode == "Tự động (Open-Meteo API)":
                    if weather_df_24h is not None:
                        st.caption(f"📡 Nguồn: **{weather_source}** · Tọa độ Jersey City (40.722, -74.045)")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Nhiệt độ", f"{temp}°C")
                        m2.metric("Mưa", f"{precip_mm} mm", f"{rain_prob}%")
                        m3.metric("Độ ẩm", f"{humidity_pct}%")
                        m4.metric("Gió", f"{wind} km/h")
                    else:
                        st.warning(
                            f"Không lấy được dữ liệu Open-Meteo cho ngày này ({weather_error}). "
                            "Đang dùng tạm thông số mặc định/giả lập."
                        )
                else:
                    w_c1, w_c2 = st.columns(2)
                    with w_c1:
                        st.selectbox("Trạng thái trời", SKY_OPTIONS, key="w_sky")
                        st.slider("Tỷ lệ mưa (%)", 0, 100, key="w_rain_prob")
                    with w_c2:
                        st.slider("Nhiệt độ (°C)", -5, 40, key="w_temp")
                        st.slider("Tốc độ gió (km/h)", 0, 50, key="w_wind")
                    st.caption("🎛️ Giá trị giả lập được đưa trực tiếp vào mô hình ML (không nhân hệ số cứng).")

            # 2. THÔNG TIN TRẠM (HTML Card thống nhất font)
            st.markdown(
                f"""
                <div class="gm-card">
                    <div class="gm-title">📍 {st_row['name']}</div>
                    <div class="gm-sub">
                        Mã trạm: <b>{st_row['station_id']}</b> &nbsp;·&nbsp; Tọa độ: ({st_row['lat']:.4f}, {st_row['lon']:.4f})<br/>
                        Tổng lượt thuê lịch sử (13 tháng): <b>{st_row['total_trips_fmt']} chuyến</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 3. DỰ BÁO CHI TIẾT (Thống nhất font chữ 12px/16px)
            st.markdown(
                f"""
                <div class="gm-card">
                    <div class="gm-section-title">Dự báo chi tiết · {selected_date.strftime('%d/%m/%Y')} lúc {selected_hour:02d}:00</div>
                    <div class="gm-grid">
                        <div>
                            <div class="gm-stat-label">Lượt thuê giờ chọn</div>
                            <div class="gm-stat-val">{pred_val} xe/giờ</div>
                        </div>
                        <div>
                            <div class="gm-stat-label">Mức độ tải</div>
                            <div class="gm-stat-val">{load_badge}</div>
                        </div>
                        <div>
                            <div class="gm-stat-label">Tổng dự kiến cả ngày</div>
                            <div class="gm-stat-val">{total_24h} lượt</div>
                        </div>
                        <div>
                            <div class="gm-stat-label">Giờ cao điểm nhất</div>
                            <div class="gm-stat-val">{peak_hour:02d}:00 ({peak_val} xe)</div>
                        </div>
                    </div>
                    <div class="gm-pill {pill_cls}">Khuyến nghị: {rebalance_msg}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 3.5. LỊCH SỬ THUÊ THEO NGÀY (thực tế + dự báo model đè lên)
            with st.container(border=True):
                render_history_section(history_df, daily_pred_df, str(st_row["station_id"]), st_row["name"])

            # 4. BIỂU ĐỒ & BẢNG CHI TIẾT 24 GIỜ
            with st.container(border=True):
                st.markdown('<div class="gm-section-title">Biểu đồ dự báo 24 giờ</div>', unsafe_allow_html=True)
                chart_df = pd.DataFrame({
                    "Giờ": [f"{h:02d}h" for h in range(24)],
                    "Lượt thuê dự kiến": demands_24h,
                }).set_index("Giờ")
                st.line_chart(chart_df, color="#1a73e8", height=185)

                with st.expander("📋 Xem bảng số liệu từng khung giờ", expanded=False):
                    table_df = pd.DataFrame({
                        "Khung giờ": [f"{h:02d}:00" for h in range(24)],
                        "Dự báo (xe/giờ)": demands_24h,
                        "Mức tải": [classify_load(v)[0] for v in demands_24h],
                    })
                    st.dataframe(table_df, use_container_width=True, hide_index=True, height=230)


if __name__ == "__main__":
    main()
