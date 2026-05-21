import os
import glob
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

# Đọc thông tin kết nối từ file .env
load_dotenv()

# Thư mục chứa CSV
RAW_DIR = "data/raw"

REQUIRED_COLUMNS = [
    "date",
    "country",
    "province",
    "lat",
    "lon",
    "year",
    "month",
    "day",
    "ndvi",
    "ndwi"
]


def get_connection():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "webgis_ndvi_ndwi"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "a")
    )


def init_db(conn):
    sql = """
    CREATE TABLE IF NOT EXISTS ndvi_ndwi_daily (
        id BIGSERIAL PRIMARY KEY,
        date DATE NOT NULL,
        country VARCHAR(150) NOT NULL,
        province VARCHAR(150) NOT NULL,
        lat DOUBLE PRECISION,
        lon DOUBLE PRECISION,
        year INTEGER,
        month INTEGER,
        day INTEGER,
        ndvi DOUBLE PRECISION,
        ndwi DOUBLE PRECISION,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(date, country, province)
    );

    CREATE INDEX IF NOT EXISTS idx_ndvi_region_date
    ON ndvi_ndwi_daily(country, province, date);

    CREATE INDEX IF NOT EXISTS idx_ndvi_country
    ON ndvi_ndwi_daily(country);

    CREATE INDEX IF NOT EXISTS idx_ndvi_province
    ON ndvi_ndwi_daily(province);

    CREATE INDEX IF NOT EXISTS idx_ndvi_year_month
    ON ndvi_ndwi_daily(year, month);

    CREATE INDEX IF NOT EXISTS idx_ndvi_date
    ON ndvi_ndwi_daily(date);
    """

    with conn.cursor() as cur:
        cur.execute(sql)

    conn.commit()


def clean_chunk(df):
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if missing_cols:
        raise ValueError(f"File CSV thiếu cột: {missing_cols}")

    df = df[REQUIRED_COLUMNS].copy()

    # Chuẩn hóa ngày
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Chuẩn hóa text
    df["country"] = df["country"].astype(str).str.strip()
    df["province"] = df["province"].astype(str).str.strip()

    # Chuẩn hóa số
    for col in ["lat", "lon", "year", "month", "day", "ndvi", "ndwi"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Thay mã thiếu dữ liệu
    df = df.replace(-9999, np.nan)

    # Loại dòng thiếu dữ liệu định danh
    df = df.dropna(subset=["date"])
    df = df[
        (df["country"] != "") &
        (df["province"] != "")
    ].copy()

    # NDVI/NDWI hợp lệ trong khoảng [-1, 1]
    df.loc[(df["ndvi"] < -1) | (df["ndvi"] > 1), "ndvi"] = np.nan
    df.loc[(df["ndwi"] < -1) | (df["ndwi"] > 1), "ndwi"] = np.nan

    # Lấy lại year/month/day từ date cho chắc
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

    # PostgreSQL nhận date object tốt hơn
    df["date"] = df["date"].dt.date

    # Nếu trùng date + country + province thì gộp trung bình
    df = (
        df
        .groupby(["date", "country", "province"], as_index=False)
        .agg({
            "lat": "mean",
            "lon": "mean",
            "year": "first",
            "month": "first",
            "day": "first",
            "ndvi": "mean",
            "ndwi": "mean"
        })
    )

    return df


def insert_dataframe(conn, df):
    if df.empty:
        return 0

    rows = []

    for _, r in df.iterrows():
        rows.append((
            r["date"],
            r["country"],
            r["province"],
            None if pd.isna(r["lat"]) else float(r["lat"]),
            None if pd.isna(r["lon"]) else float(r["lon"]),
            None if pd.isna(r["year"]) else int(r["year"]),
            None if pd.isna(r["month"]) else int(r["month"]),
            None if pd.isna(r["day"]) else int(r["day"]),
            None if pd.isna(r["ndvi"]) else float(r["ndvi"]),
            None if pd.isna(r["ndwi"]) else float(r["ndwi"])
        ))

    sql = """
        INSERT INTO ndvi_ndwi_daily
        (
            date, country, province, lat, lon,
            year, month, day, ndvi, ndwi
        )
        VALUES %s
        ON CONFLICT (date, country, province)
        DO UPDATE SET
            lat = EXCLUDED.lat,
            lon = EXCLUDED.lon,
            year = EXCLUDED.year,
            month = EXCLUDED.month,
            day = EXCLUDED.day,
            ndvi = EXCLUDED.ndvi,
            ndwi = EXCLUDED.ndwi
    """

    with conn.cursor() as cur:
        execute_values(cur, sql, rows, page_size=5000)

    conn.commit()
    return len(rows)


def main():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))

    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy file CSV trong {RAW_DIR}. "
            f"Hãy bỏ file CSV vào thư mục data/raw."
        )

    print("======================================")
    print("KẾT NỐI POSTGRESQL")
    print("======================================")
    print("Host:", os.getenv("DB_HOST", "localhost"))
    print("Port:", os.getenv("DB_PORT", "5432"))
    print("Database:", os.getenv("DB_NAME", "webgis_ndvi_ndwi"))
    print("User:", os.getenv("DB_USER", "postgres"))

    conn = get_connection()
    init_db(conn)

    print("\n======================================")
    print("IMPORT CSV TO POSTGRESQL")
    print("======================================")
    print("Thư mục CSV:", RAW_DIR)
    print("Số file CSV tìm thấy:", len(files))

    total_inserted = 0

    for file in files:
        print("\nĐang xử lý:", file)

        for chunk in pd.read_csv(file, chunksize=100000):
            clean = clean_chunk(chunk)
            inserted = insert_dataframe(conn, clean)
            total_inserted += inserted

            print("  + Insert/Update:", inserted, "dòng")

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM ndvi_ndwi_daily")
        total_rows = cur.fetchone()[0]

        cur.execute("SELECT MIN(date), MAX(date) FROM ndvi_ndwi_daily")
        min_date, max_date = cur.fetchone()

        cur.execute("SELECT COUNT(DISTINCT country) FROM ndvi_ndwi_daily")
        country_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(DISTINCT country || '|' || province) FROM ndvi_ndwi_daily")
        province_count = cur.fetchone()[0]

    conn.close()

    print("\n======================================")
    print("HOÀN TẤT IMPORT")
    print("======================================")
    print("Tổng dòng xử lý:", total_inserted)
    print("Tổng dòng trong PostgreSQL:", total_rows)
    print("Khoảng ngày:", min_date, "→", max_date)
    print("Số quốc gia:", country_count)
    print("Số province:", province_count)


if __name__ == "__main__":
    main()