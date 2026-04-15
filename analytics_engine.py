"""
=============================================================
  Water Consumption Pattern Analytic Tool (Desktop Engine)
  Architecture: CSV -> MySQL -> ML Engine -> Power BI Output
=============================================================

DATA NOTES (discovered from actual files):
  - Trainset / Validationset / Testset are MINUTE-LEVEL sensor logs
    (1,440 rows per day = 540 + 270 + 270 = 1,080 days total)
  - Values are in GALLONS; converted to Litres (* 3.78541) after daily aggregation
  - household_water_consumption.csv is a separate 100-row daily summary
    with different column names -- mapped and appended to the main pipeline
"""

import os
import warnings
import numpy as np
import pandas as pd
import mysql.connector
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
#  CONFIGURATION & PATHS
# ============================================================
BASE_DIR = r"C:\Users\hema\OneDrive\Desktop\water_analytics_engine"

CSV_FILENAMES = [
    "Trainset.csv",
    "Validationset.csv",
    "Testset.csv",
]

HOUSEHOLD_CSV = "household_water_consumption.csv"

DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "7419",
    "port":     3306,
}

DATASET_START_DATE = datetime(2022, 1, 1)
DB_NAME        = "water_analytics_db"
OUTPUT_DIR     = os.path.join(BASE_DIR, "water_output")
FILES          = [os.path.join(BASE_DIR, n) for n in CSV_FILENAMES]
HOUSEHOLD_FILE = os.path.join(BASE_DIR, HOUSEHOLD_CSV)

GALLONS_TO_LITRES = 3.78541
MINUTES_PER_DAY   = 1440

os.makedirs(OUTPUT_DIR, exist_ok=True)

FIXTURE_COLS = [
    "Class_StToilet",
    "Class_StShower",
    "Class_StFaucet",
    "Class_HEClothesWasher",
    "Class_StDishWasher",
]

# ============================================================
#  DATABASE SETUP
# ============================================================
def connect_db(use_db=False):
    cfg = dict(DB_CONFIG)
    if use_db:
        cfg["database"] = DB_NAME
    return mysql.connector.connect(**cfg, allow_local_infile=True)


def init_db():
    print("[1/5] Initializing MySQL Database...")
    conn   = connect_db(use_db=False)
    cursor = conn.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}")
    cursor.execute(f"USE {DB_NAME}")
    cursor.execute("DROP TABLE IF EXISTS historical_logs")
    cursor.execute("""
        CREATE TABLE historical_logs (
            id              INT AUTO_INCREMENT PRIMARY KEY,
            log_date        DATE,
            consumption_L   FLOAT,
            toilet_L        FLOAT,
            shower_L        FLOAT,
            faucet_L        FLOAT,
            clotheswasher_L FLOAT,
            dishwasher_L    FLOAT,
            is_weekend      INT,
            anomaly_flag    INT,
            data_source     VARCHAR(64)
        )
    """)
    conn.commit()
    cursor.close()
    conn.close()


# ============================================================
#  DATA LOADING & PREPARATION
# ============================================================
def load_and_aggregate_sensor_csv(filepath, source_label):
    """
    Reads a minute-level sensor CSV (1,440 rows = 1 day).
    Aggregates to daily totals and converts gallons -> litres.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CSV not found: {filepath}")

    df = pd.read_csv(filepath)
    df.columns = [c.strip() for c in df.columns]

    required = ["TOTAL"] + FIXTURE_COLS
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {os.path.basename(filepath)}: {missing}")

    df = df[required].copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Group every 1,440 rows into one day
    df["day_index"] = df.index // MINUTES_PER_DAY
    daily = df.groupby("day_index")[required].sum().reset_index(drop=True)

    # Gallons -> Litres
    for col in required:
        daily[col] = daily[col] * GALLONS_TO_LITRES

    daily["source"] = source_label
    return daily


def load_household_csv(filepath):
    """
    Reads household_water_consumption.csv and maps its columns
    to the standard fixture schema (values already in Litres).
    Bathroom split: 40% toilet / 60% shower (standard fixture ratio).
    """
    if not os.path.exists(filepath):
        print(f"  [INFO] Household CSV not found, skipping: {filepath}")
        return None

    hh = pd.read_csv(filepath)
    hh.columns = [c.strip() for c in hh.columns]

    required = ["Date", "Bathroom_Liters", "Kitchen_Liters",
                "Laundry_Liters", "Gardening_Liters", "Total_Liters"]
    missing = [c for c in required if c not in hh.columns]
    if missing:
        raise ValueError(f"Missing columns in household CSV: {missing}")

    daily = pd.DataFrame({
        "TOTAL":                 pd.to_numeric(hh["Total_Liters"],     errors="coerce"),
        "Class_StToilet":        pd.to_numeric(hh["Bathroom_Liters"],  errors="coerce") * 0.40,
        "Class_StShower":        pd.to_numeric(hh["Bathroom_Liters"],  errors="coerce") * 0.60,
        "Class_StFaucet":        pd.to_numeric(hh["Kitchen_Liters"],   errors="coerce"),
        "Class_HEClothesWasher": pd.to_numeric(hh["Laundry_Liters"],   errors="coerce"),
        "Class_StDishWasher":    pd.to_numeric(hh["Gardening_Liters"], errors="coerce"),
        "source":                "household_csv",
    })
    return daily.dropna().reset_index(drop=True)


def load_to_mysql():
    print("[2/5] Processing CSVs and executing Bulk Upload to MySQL...")

    # Sensor CSVs: minute-level -> daily aggregation
    sensor_parts = []
    for fname in CSV_FILENAMES:
        fpath = os.path.join(BASE_DIR, fname)
        label = fname.replace(".csv", "")
        part  = load_and_aggregate_sensor_csv(fpath, label)
        sensor_parts.append(part)
        print(f"  Loaded {label}: {len(part)} days")

    sensor_df = pd.concat(sensor_parts, ignore_index=True)

    # Household supplementary CSV
    hh_df = load_household_csv(HOUSEHOLD_FILE)
    if hh_df is not None:
        print(f"  Loaded household CSV: {len(hh_df)} days")
        all_df = pd.concat([sensor_df, hh_df], ignore_index=True)
    else:
        all_df = sensor_df

    all_df = all_df.reset_index(drop=True)

    # Assign sequential calendar dates
    all_df["log_date"] = pd.to_datetime(
        [DATASET_START_DATE + timedelta(days=i) for i in range(len(all_df))]
    )
    all_df["is_weekend"] = all_df["log_date"].apply(lambda d: int(d.weekday() >= 5))

    # Anomaly detection: flag days beyond mean +/- 3 std
    mean_c = all_df["TOTAL"].mean()
    std_c  = all_df["TOTAL"].std()
    all_df["anomaly_flag"] = (
        (all_df["TOTAL"] > mean_c + 3 * std_c) |
        (all_df["TOTAL"] < mean_c - 3 * std_c)
    ).astype(int)

    print(f"  Total days to upload: {len(all_df)}")
    print(f"  Anomalies detected:   {all_df['anomaly_flag'].sum()}")

    df_final = pd.DataFrame({
        "log_date":        all_df["log_date"].dt.strftime("%Y-%m-%d"),
        "consumption_L":   all_df["TOTAL"].round(4),
        "toilet_L":        all_df["Class_StToilet"].round(4),
        "shower_L":        all_df["Class_StShower"].round(4),
        "faucet_L":        all_df["Class_StFaucet"].round(4),
        "clotheswasher_L": all_df["Class_HEClothesWasher"].round(4),
        "dishwasher_L":    all_df["Class_StDishWasher"].round(4),
        "is_weekend":      all_df["is_weekend"],
        "anomaly_flag":    all_df["anomaly_flag"],
        "data_source":     all_df["source"],
    })

    temp_csv = os.path.join(BASE_DIR, "temp_bulk_upload.csv")
    df_final.to_csv(temp_csv, index=False, header=False, lineterminator="\n")

    conn   = connect_db(use_db=True)
    cursor = conn.cursor()
    cursor.execute("SET GLOBAL local_infile = 1")

    path  = temp_csv.replace("\\", "/")
    query = f"""
    LOAD DATA LOCAL INFILE "{path}"
    INTO TABLE historical_logs
    FIELDS TERMINATED BY ','
    OPTIONALLY ENCLOSED BY '"'
    LINES TERMINATED BY '\\n'
    (log_date, consumption_L, toilet_L, shower_L, faucet_L,
     clotheswasher_L, dishwasher_L, is_weekend, anomaly_flag, data_source)
    """
    cursor.execute(query)
    conn.commit()
    cursor.close()
    conn.close()

    if os.path.exists(temp_csv):
        os.remove(temp_csv)

    print("  Bulk upload complete.")


# ============================================================
#  DATA EXTRACTION & FEATURE ENGINEERING
# ============================================================
def fetch_data():
    print("[3/5] Extracting Data from MySQL...")
    conn = connect_db(use_db=True)
    df   = pd.read_sql("SELECT * FROM historical_logs ORDER BY log_date", conn)
    conn.close()

    df["log_date"]        = pd.to_datetime(df["log_date"])
    df["day_index"]       = (df["log_date"] - df["log_date"].min()).dt.days
    df["rolling_7d_avg"]  = df["consumption_L"].rolling(7,  min_periods=1).mean()
    df["rolling_30d_avg"] = df["consumption_L"].rolling(30, min_periods=1).mean()
    df["month"]           = df["log_date"].dt.month
    df["month_sin"]       = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]       = np.cos(2 * np.pi * df["month"] / 12)
    df["day_of_week"]     = df["log_date"].dt.dayofweek
    df["dow_sin"]         = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]         = np.cos(2 * np.pi * df["day_of_week"] / 7)

    df.to_csv(os.path.join(OUTPUT_DIR, "processed_mysql_data.csv"), index=False)
    print(f"  Fetched {len(df)} rows from MySQL.")
    return df


# ============================================================
#  ML ENGINE
# ============================================================
def run_ml(df):
    print("[4/5] Training Linear Regression Model & Forecasting...")

    features = [
        "day_index", "is_weekend",
        "month_sin", "month_cos",
        "dow_sin", "dow_cos",
        "rolling_7d_avg", "rolling_30d_avg",
        "toilet_L", "shower_L",
        "faucet_L", "clotheswasher_L", "dishwasher_L",
    ]

    train = df[df["anomaly_flag"] == 0].copy()
    if train.empty:
        raise ValueError("All rows flagged as anomalies -- no training data available.")

    print(f"  Training on {len(train)} non-anomaly days...")

    scaler  = StandardScaler()
    model   = LinearRegression()
    X_train = scaler.fit_transform(train[features])
    model.fit(X_train, train["consumption_L"])

    r2 = model.score(X_train, train["consumption_L"])
    print(f"  Model R2 (train): {r2:.4f}")

    # 7-day rolling forecast
    last    = df.iloc[-1]
    roll_7  = list(df["consumption_L"].tail(7))
    roll_30 = list(df["consumption_L"].tail(30))

    future = []
    for i in range(1, 8):
        d = last["log_date"] + timedelta(days=i)
        row = {
            "day_index":       int(last["day_index"]) + i,
            "is_weekend":      int(d.weekday() >= 5),
            "month_sin":       np.sin(2 * np.pi * d.month / 12),
            "month_cos":       np.cos(2 * np.pi * d.month / 12),
            "dow_sin":         np.sin(2 * np.pi * d.weekday() / 7),
            "dow_cos":         np.cos(2 * np.pi * d.weekday() / 7),
            "rolling_7d_avg":  float(np.mean(roll_7[-7:])),
            "rolling_30d_avg": float(np.mean(roll_30[-30:])),
            "toilet_L":        float(last["toilet_L"]),
            "shower_L":        float(last["shower_L"]),
            "faucet_L":        float(last["faucet_L"]),
            "clotheswasher_L": float(last["clotheswasher_L"]),
            "dishwasher_L":    float(last["dishwasher_L"]),
        }
        row_df = pd.DataFrame([row])[features]
        pred   = max(model.predict(scaler.transform(row_df))[0], 0.0)
        roll_7.append(pred)
        roll_30.append(pred)
        future.append({
            "date":        d.strftime("%Y-%m-%d"),
            "day_name":    d.strftime("%A"),
            "predicted_L": round(pred, 2),
        })

    fut_df = pd.DataFrame(future)
    fut_df.to_csv(os.path.join(OUTPUT_DIR, "forecast_7day.csv"), index=False)
    df[df["anomaly_flag"] == 1].to_csv(os.path.join(OUTPUT_DIR, "anomaly_log.csv"), index=False)

    print(f"  Forecast avg: {fut_df['predicted_L'].mean():.2f} L/day")
    return fut_df, r2


# ============================================================
#  SUMMARY REPORT
# ============================================================
def summary(df, fut, r2):
    print("[5/5] Generating Summary Reports...")

    peak_row = df.loc[df["consumption_L"].idxmax()]
    s = {
        "total_days":              len(df),
        "anomalies_detected":      int(df["anomaly_flag"].sum()),
        "avg_daily_consumption_L": round(df["consumption_L"].mean(), 2),
        "std_daily_consumption_L": round(df["consumption_L"].std(), 2),
        "peak_consumption_L":      round(float(peak_row["consumption_L"]), 2),
        "peak_date":               str(peak_row["log_date"])[:10],
        "weekend_avg_L":           round(df[df["is_weekend"]==1]["consumption_L"].mean(), 2),
        "weekday_avg_L":           round(df[df["is_weekend"]==0]["consumption_L"].mean(), 2),
        "model_r2":                round(r2, 4),
        "forecast_7day_avg_L":     round(fut["predicted_L"].mean(), 2),
        "forecast_7day_min_L":     round(fut["predicted_L"].min(), 2),
        "forecast_7day_max_L":     round(fut["predicted_L"].max(), 2),
        "avg_toilet_L":            round(df["toilet_L"].mean(), 2),
        "avg_shower_L":            round(df["shower_L"].mean(), 2),
        "avg_faucet_L":            round(df["faucet_L"].mean(), 2),
        "avg_clotheswasher_L":     round(df["clotheswasher_L"].mean(), 2),
        "avg_dishwasher_L":        round(df["dishwasher_L"].mean(), 2),
    }

    pd.DataFrame([s]).to_csv(os.path.join(OUTPUT_DIR, "summary_report.csv"), index=False)

    # Fixture breakdown for Power BI pie chart
    pd.DataFrame({
        "fixture":     ["Toilet", "Shower", "Faucet", "Clothes Washer", "Dishwasher"],
        "avg_daily_L": [s["avg_toilet_L"], s["avg_shower_L"], s["avg_faucet_L"],
                        s["avg_clotheswasher_L"], s["avg_dishwasher_L"]],
    }).to_csv(os.path.join(OUTPUT_DIR, "fixture_breakdown.csv"), index=False)

    print("\n--- SUMMARY ---")
    for k, v in s.items():
        print(f"  {k:<35} {v}")


# ============================================================
#  MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("=" * 55)
    print("  WATER CONSUMPTION PATTERN DESKTOP ANALYTICS ENGINE")
    print("=" * 55 + "\n")

    try:
        init_db()
        load_to_mysql()
        df      = fetch_data()
        fut, r2 = run_ml(df)
        summary(df, fut, r2)

        print("\n" + "=" * 55)
        print("  EXECUTION COMPLETED SUCCESSFULLY.")
        print(f"  Outputs saved to: {OUTPUT_DIR}")
        print("=" * 55)

    except FileNotFoundError as e:
        print(f"\n[ERROR] File not found:\n  {e}")
    except ValueError as e:
        print(f"\n[ERROR] Data problem:\n  {e}")
    except mysql.connector.Error as e:
        print(f"\n[ERROR] MySQL error (code {e.errno}):\n  {e.msg}")
        if e.errno == 1045:
            print("  >> Check your DB_CONFIG username / password.")
        elif e.errno == 2003:
            print("  >> MySQL server not reachable. Is it running on port 3306?")
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()
