import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

# === CONFIG ===
ticker = "AAPL"             # Change to your stock symbol
csv_file = "AAPL_5m_2y.csv" # Existing file path
interval = "5m"             # Fixed at 5-minute interval

# === STEP 1: READ EXISTING DATA ===
df = pd.read_csv(csv_file)
df.columns = [col.strip() for col in df.columns]  # clean extra spaces

# Assume first column is datetime
datetime_col = df.columns[0]
df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
df = df.dropna(subset=[datetime_col])
df.set_index(datetime_col, inplace=True)
df = df.sort_index()

# === STEP 2: GET LAST TIMESTAMP ===
last_time = df.index[-1]
print(f"Last timestamp in file: {last_time}")

# === STEP 3: FETCH NEW DATA FROM YAHOO ===
start_time = last_time - timedelta(minutes=5)  # small buffer
now = datetime.now()

print(f"Fetching new 5m data from {start_time} to {now} for {ticker}...")
new_data = yf.download(
    ticker,
    start=start_time,
    end=now,
    interval=interval,
    progress=False
)

# === STEP 4: MERGE AND SAVE (in place) ===
if not new_data.empty:
    combined = pd.concat([df, new_data])
    combined = combined[~combined.index.duplicated(keep="last")]
    combined.to_csv(csv_file)
    print(f"✅ Updated data saved to: {csv_file}")
else:
    print("⚠️ No new data found (market might be closed or ticker invalid).")
