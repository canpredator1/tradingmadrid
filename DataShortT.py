import yfinance as yf
import pandas as pd
from pathlib import Path
from datetime import time

# ----------------- SETTINGS -----------------
symbol = "NAK"
period = "1d"      # shorter window shows extended hours more clearly
interval = "5m"   # extended hours are most reliable at <=30m
AUTO_ADJUST = False
PRICE_DECIMALS = 4

# ----------------- FETCH -----------------
print(f"Fetching {symbol} data ({period}, {interval}) incl. pre/post...")
df = yf.Ticker(symbol).history(
    period=period,
    interval=interval,
    auto_adjust=AUTO_ADJUST,
    prepost=True,          # <<<<<< crucial
)

if df.empty:
    raise SystemExit("No data returned — try a shorter period or a different interval/period combination.")

# ----------------- CLEANUP -----------------
df = df[['Open','High','Low','Close','Volume']].dropna()
for col in ['Open','High','Low','Close']:
    df[col] = df[col].round(PRICE_DECIMALS)
df['Volume'] = df['Volume'].astype('int64')
df.index.name = "Time"

# ----------------- (Optional) Tag session type -----------------
# Convert to New York time to label sessions correctly
df = df.tz_convert("America/New_York")
def session_label(ts):
    t = ts.timetz()
    if t < time(9,30):
        return "Pre"
    elif t <= time(16,0):
        return "RTH"
    else:
        return "Post"
df["Session"] = [session_label(ts) for ts in df.index]

# ----------------- SAVE CSV -----------------
csv_file = f"{symbol}_{interval}_{period}_prepost.csv"
df.to_csv(csv_file)
print(f"✅ Saved CSV file: {Path(csv_file).resolve()}")

# ----------------- ARRAYS -----------------
times  = df.index.astype(str).tolist()
opens  = df['Open'].tolist()
highs  = df['High'].tolist()
lows   = df['Low'].tolist()
closes = df['Close'].tolist()
vols   = df['Volume'].tolist()

# ----------------- OUTPUT SUMMARY -----------------
print(f"\nFetched {len(df)} data points.")
print(df.head())
print("\nSession counts:", df['Session'].value_counts().to_dict())
