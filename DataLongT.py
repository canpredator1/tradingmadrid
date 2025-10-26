import yfinance as yf
import pandas as pd
from pathlib import Path

# ----------------- SETTINGS -----------------
symbol = "AMC"  # e.g. "AAPL", "SPY", "BTC-USD"
period = "1y"   # e.g. "1d","5d","1mo","3mo","6mo","1y","2y","5y","10y","ytd","max"
interval = "1d" # e.g. "1m","2m","5m","15m","30m","60m","90m","1h","1d","1wk","1mo","3mo"

# If you want adjusted prices (splits/dividends), set to True
AUTO_ADJUST = False

# Decimal places for prices in output
PRICE_DECIMALS = 4

# ----------------- FETCH -----------------
print(f"Fetching {symbol} data ({period}, {interval})...")

df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=AUTO_ADJUST)

if df.empty:
    raise SystemExit("No data returned — try a shorter period or a different interval/period combination.")

# ----------------- CLEANUP -----------------
# Ensure standard OHLCV columns and drop any missing data
df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()

# Round price columns and make Volume full integers
for col in ['Open', 'High', 'Low', 'Close']:
    df[col] = df[col].round(PRICE_DECIMALS)
df['Volume'] = df['Volume'].astype('int64')

# ----------------- SAVE CSV -----------------
csv_file = f"{symbol}_{interval}_{period}.csv"
df.index.name = "Time"  # label timestamp column
df.to_csv(csv_file)

print(f"✅ Saved CSV file: {Path(csv_file).resolve()}")

# ----------------- ARRAYS (per interval) -----------------
times = df.index.astype(str).tolist()
opens = df['Open'].tolist()
highs = df['High'].tolist()
lows = df['Low'].tolist()
closes = df['Close'].tolist()
vols = df['Volume'].tolist()

# ----------------- OUTPUT SUMMARY -----------------
print(f"\nFetched {len(df)} data points.")
print(df.head())
