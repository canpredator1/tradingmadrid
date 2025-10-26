import requests
import pandas as pd
from datetime import datetime, timedelta
import time

symbol = "TSLA"
api_key = "eb5ee3f9b54a42cb95a8f55ee01f379a"   # <-- replace with your real key
interval = "5min"

# define date range
end_date = datetime.now()
start_date = end_date - timedelta(days=1460)  # last ~2 years
step = timedelta(days=30)  # each request fetches ~15 days of data

all_data = []

print(f"Fetching {symbol} 5-min data from {start_date.date()} to {end_date.date()}...\n")

while start_date < end_date:
    next_date = min(start_date + step, end_date)

    url = (
        f"https://api.twelvedata.com/time_series?"
        f"symbol={symbol}&interval={interval}"
        f"&start_date={start_date.strftime('%Y-%m-%d')}"
        f"&end_date={next_date.strftime('%Y-%m-%d')}"
        f"&apikey={api_key}&format=JSON"
    )

    response = requests.get(url)
    data = response.json()

    # if success, add data to list
    if "values" in data:
        df = pd.DataFrame(data["values"])
        all_data.append(df)
        print(f"✅ {start_date.date()} → {next_date.date()} ({len(df)} rows)")
    else:
        print(f"⚠️  No data for {start_date.date()} → {next_date.date()}:",
              data.get("message", "Unknown error"))

    # wait 10 seconds between requests to avoid credit limit
    time.sleep(10)
    start_date = next_date

# combine and save
if all_data:
    df_all = pd.concat(all_data, ignore_index=True)
    # rename and reorder columns
    df_all.rename(columns={
        "datetime": "Time",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume"
    }, inplace=True)
    df_all = df_all[["Time", "Open", "High", "Low", "Close", "Volume"]]

    # convert and sort by datetime ascending
    df_all["Time"] = pd.to_datetime(df_all["Time"])
    df_all = df_all.sort_values("Time", ascending=True)

    # save to CSV
    filename = f"{symbol}_5m_4y.csv"
    df_all.to_csv(filename, index=False)
    print(f"\n✅ Saved {len(df_all)} rows to {filename}")
else:
    print("❌ No data fetched.")
