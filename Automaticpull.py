import yfinance as yf
import pandas as pd
from datetime import datetime
import time
import os

# ----------------- SETTINGS (edit these) -----------------
symbol = "NAK"          # e.g. "AAPL", "SPY", "BTC-USD"
csv_file = "price_volume.csv"
every_seconds = 1       # how often to log (seconds)
minutes_to_run = 5      # total duration (minutes)
# ---------------------------------------------------------

def snapshot(symbol):
    """Return a dict with Time, Price (last), and Volume (today cumulative)."""
    t = yf.Ticker(symbol)
    price = None
    vol_last = None
    volume = None

    # Try fast_info (may be None for some tickers/market states)
    try:
        fi = t.fast_info
        price = fi.get("last_price") or fi.get("regular_market_price")
        vol_last = fi.get("last_volume") or fi.get("volume")
    except Exception:
        pass

    # Use 1m intraday history for a reliable fallback and cumulative volume
    try:
        h = t.history(period="1d", interval="1m", auto_adjust=False)
        if not h.empty:
            if price is None:
                price = float(h["Close"].iloc[-1])
            volume = int(h["Volume"].sum())  # cumulative volume for today
    except Exception:
        pass

    # Final fallback for volume if history failed
    if volume is None and vol_last is not None:
        volume = int(vol_last)

    return {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Price": price,
        "Volume": volume
    }

def write_row(filename, row):
    df = pd.DataFrame([row])
    if os.path.exists(filename):
        df.to_csv(filename, mode='a', index=False, header=False)
    else:
        df.to_csv(filename, index=False)

print(f"Logging {symbol} Price+Volume every {every_seconds}s for {minutes_to_run} minutes.")
print(f"Saving to: {csv_file}\n")

end_time = time.time() + minutes_to_run * 60

# Instant first read
row = snapshot(symbol)
write_row(csv_file, row)
print(f"[{row['Time']}] {symbol}: Price={row['Price']}  Volume={row['Volume']}")

# Continue at your interval
try:
    while time.time() < end_time:
        time.sleep(every_seconds)
        row = snapshot(symbol)
        write_row(csv_file, row)
        print(f"[{row['Time']}] {symbol}: Price={row['Price']}  Volume={row['Volume']}")
except KeyboardInterrupt:
    print("\nStopped by user.")
finally:
    print(f"\nDone. Data saved to {csv_file}")
