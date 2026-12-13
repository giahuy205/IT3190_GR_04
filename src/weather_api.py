import json
import os
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

JC_LAT = 40.722
JC_LON = -74.045
JC_TIMEZONE = "America/New_York"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

BASE_HOURLY_VARS = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "relative_humidity_2m",
    "weather_code",
]

WEATHER_FEATURE_COLS = [
    "temperature",
    "precipitation",
    "wind_speed",
    "humidity",
    "weather_code",
]


def wmo_to_sky_status(code, precip=0.0):
    """Quy đổi WMO weather code + lượng mưa (mm/h) sang nhãn tiếng Việt."""
    try:
        c = int(code)
    except (TypeError, ValueError):
        c = 0
    p = float(precip or 0.0)

    if c in (65, 67, 75, 82, 86, 95, 96, 99) or p >= 4.0:
        return "Mưa to"
    if c in (51, 53, 55, 56, 57, 61, 63, 66, 71, 73, 77, 80, 81, 85) or p >= 0.1:
        return "Mưa nhỏ"
    if c in (2, 3, 45, 48):
        return "Nhiều mây"
    return "Nắng"


def manual_inputs_to_weather_features(sky_status, temp, rain_prob, wind_speed):
    """Quy đổi các widget nhập tay trên Web Demo thành bộ đặc trưng thời tiết cho model."""
    precip_base = {
        "Nắng": 0.0,
        "Nhiều mây": 0.0,
        "Mưa nhỏ": max(0.5, round(2.5 * (rain_prob / 100.0), 2)),
        "Mưa to": max(4.5, round(12.0 * (rain_prob / 100.0), 2)),
    }
    code_map = {
        "Nắng": 0,
        "Nhiều mây": 3,
        "Mưa nhỏ": 61,
        "Mưa to": 65,
    }
    humidity_map = {
        "Nắng": 55.0,
        "Nhiều mây": 72.0,
        "Mưa nhỏ": 85.0,
        "Mưa to": 92.0,
    }
    return {
        "temperature": float(temp),
        "precipitation": float(precip_base.get(sky_status, 0.0)),
        "wind_speed": float(wind_speed),
        "humidity": float(humidity_map.get(sky_status, 65.0)),
        "weather_code": int(code_map.get(sky_status, 0)),
    }


def _request_open_meteo(base_url, params, timeout=20):
    query = urllib.parse.urlencode(params)
    url = f"{base_url}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "IT3190-BikeDemand/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_hourly_payload(payload):
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame()

    df = pd.DataFrame({
        "hour_ts": pd.to_datetime(times),
        "temperature": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
        "precipitation": pd.to_numeric(hourly.get("precipitation"), errors="coerce"),
        "wind_speed": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
        "humidity": pd.to_numeric(hourly.get("relative_humidity_2m"), errors="coerce"),
        "weather_code": pd.to_numeric(hourly.get("weather_code"), errors="coerce"),
    })

    if "precipitation_probability" in hourly:
        df["rain_prob"] = pd.to_numeric(hourly.get("precipitation_probability"), errors="coerce")
    else:
        # Với dữ liệu Archive không có precipitation_probability, ước lượng từ lượng mưa thực tế
        df["rain_prob"] = df["precipitation"].apply(
            lambda p: 100 if pd.notna(p) and p >= 2.0 else (70 if pd.notna(p) and p >= 0.1 else 0)
        )

    # Xử lý giờ trùng lặp do chuyển đổi DST tại America/New_York
    df = (
        df.sort_values("hour_ts")
        .drop_duplicates(subset=["hour_ts"], keep="first")
        .ffill()
        .bfill()
        .reset_index(drop=True)
    )
    df["weather_code"] = df["weather_code"].fillna(0).round().astype(int)
    df["rain_prob"] = df["rain_prob"].fillna(0).clip(0, 100).round().astype(int)
    return df


def fetch_historical_weather(start_date, end_date, cache_path=None, timeout=30):
    """Tải dữ liệu thời tiết lịch sử theo giờ từ Open-Meteo Archive API (có hỗ trợ cache CSV)."""
    if cache_path and os.path.exists(cache_path):
        cached = pd.read_csv(cache_path, parse_dates=["hour_ts"])
        if not cached.empty:
            min_d = cached["hour_ts"].min().date()
            max_d = cached["hour_ts"].max().date()
            s_d = pd.to_datetime(start_date).date()
            e_d = pd.to_datetime(end_date).date()
            if min_d <= s_d and max_d >= e_d:
                return cached

    params = {
        "latitude": JC_LAT,
        "longitude": JC_LON,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "hourly": ",".join(BASE_HOURLY_VARS),
        "timezone": JC_TIMEZONE,
    }
    payload = _request_open_meteo(ARCHIVE_URL, params, timeout=timeout)
    df = _parse_hourly_payload(payload)
    if df.empty:
        raise RuntimeError("Open-Meteo Archive API trả về dữ liệu rỗng.")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        df.to_csv(cache_path, index=False, encoding="utf-8-sig")
    return df


def fetch_weather_for_date(target_date, timeout=10):
    """Lấy thời tiết thực tế (quá khứ hoặc dự báo 16 ngày) cho 24 giờ của một ngày tại Jersey City.

    Trả về tuple (df_24h, source_label, error_msg).
    """
    if isinstance(target_date, datetime):
        d = target_date.date()
    elif isinstance(target_date, date):
        d = target_date
    else:
        d = pd.to_datetime(target_date).date()

    today_ny = datetime.now(ZoneInfo(JC_TIMEZONE)).date()
    date_str = d.isoformat()

    try:
        if d > today_ny + timedelta(days=15):
            return None, "out_of_range", f"Ngày {d.strftime('%d/%m/%Y')} vượt quá tầm dự báo 16 ngày của Open-Meteo."

        if d >= today_ny - timedelta(days=5):
            params = {
                "latitude": JC_LAT,
                "longitude": JC_LON,
                "start_date": date_str,
                "end_date": date_str,
                "hourly": ",".join(BASE_HOURLY_VARS + ["precipitation_probability"]),
                "timezone": JC_TIMEZONE,
            }
            payload = _request_open_meteo(FORECAST_URL, params, timeout=timeout)
            source = "Open-Meteo Forecast API (Thời gian thực)"
        else:
            params = {
                "latitude": JC_LAT,
                "longitude": JC_LON,
                "start_date": date_str,
                "end_date": date_str,
                "hourly": ",".join(BASE_HOURLY_VARS),
                "timezone": JC_TIMEZONE,
            }
            payload = _request_open_meteo(ARCHIVE_URL, params, timeout=timeout)
            source = "Open-Meteo Historical Archive API (Lịch sử thật)"

        df = _parse_hourly_payload(payload)
        if df.empty:
            return None, "empty", "Open-Meteo trả về dữ liệu rỗng."

        df["hour"] = df["hour_ts"].dt.hour
        # Đảm bảo đủ 24 giờ (0..23) ngay cả trong ngày chuyển DST mùa xuân
        full_hours = pd.DataFrame({"hour": list(range(24))})
        df = full_hours.merge(df, on="hour", how="left").ffill().bfill()
        df["weather_code"] = df["weather_code"].fillna(0).round().astype(int)
        df["rain_prob"] = df["rain_prob"].fillna(0).round().astype(int)
        return df, source, None
    except Exception as exc:
        return None, "error", str(exc)
