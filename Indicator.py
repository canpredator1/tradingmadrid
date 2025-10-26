#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_features_scores_raw.py

Compute classic technical scores + raw indicators for ONE CSV.
Saves under: data/<SYMBOL>/<TIMEFRAME>/ with CLEAN filenames by default.

Outputs (default):
  data/<SYMBOL>/<TIMEFRAME>/<SYMBOL>_<TIMEFRAME>_Tech_Scores.csv
  data/<SYMBOL>/<TIMEFRAME>/<SYMBOL>_<TIMEFRAME>_Tech_Raw.csv

If --append-dates is passed, filenames become:
  .../<SYMBOL>_<TIMEFRAME>_<START>-<END>_Tech_Scores.csv
  .../<SYMBOL>_<TIMEFRAME>_<START>-<END>_Tech_Raw.csv
"""

import argparse
import os
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


# --------------------------
# filename helpers
# --------------------------
def infer_symbol_timeframe(path: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Try to infer SYMBOL and TIMEFRAME from common patterns:
      AAPL_1y_1d_*.csv     -> ("AAPL", "1y_1d")
      AAPL-...-1y_1d.csv   -> ("AAPL", "1y_1d")
      AAPL_*.csv           -> ("AAPL", None)
    """
    name = os.path.basename(path)
    m = re.match(r"^([A-Za-z0-9.\-]+)_([A-Za-z0-9]+_[A-Za-z0-9]+)_", name)
    if m:
        return m.group(1), m.group(2)
    m2 = re.match(r"^([A-Za-z0-9.\-]+).*_([0-9]+[a-zA-Z]?_[0-9]+[a-zA-Z]?)\.csv$", name)
    if m2:
        return m2.group(1), m2.group(2)
    m3 = re.match(r"^([A-Za-z0-9.\-]+)_", name)
    sym = m3.group(1) if m3 else None
    return sym, None


# --------------------------
# CLI
# --------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Build technical scores + raw indicators for one CSV.")
    p.add_argument("--csv", required=True, help="Input CSV with columns: Time, Open, High, Low, Close")
    p.add_argument("--symbol", default=None, help="Ticker (e.g., AAPL). If omitted, inferred from filename.")
    p.add_argument("--timeframe", default=None, help="Label (e.g., 1y_1d). If omitted, inferred or 'unknown'.")
    p.add_argument("--out-root", default="data", help="Base output folder (default: data)")
    p.add_argument("--append-dates", action="store_true",
                   help="Append <START>-<END> to filenames (off by default)")

    # Indicator params
    p.add_argument("--atr-period", type=int, default=14)
    p.add_argument("--bb-period", type=int, default=20)
    p.add_argument("--rsi-period", type=int, default=14)
    p.add_argument("--sma-period", type=int, default=20)
    p.add_argument("--ema-period", type=int, default=20)

    # Optional weights for a quick composite in Tech_Scores.csv
    p.add_argument("--w-rsi", type=float, default=0.25)
    p.add_argument("--w-macd", type=float, default=0.30)
    p.add_argument("--w-bb", type=float, default=0.30)
    p.add_argument("--w-bias", type=float, default=0.15)
    return p.parse_args()


# --------------------------
# indicators
# --------------------------
def rsi_tradingview(close_series: pd.Series, length: int = 14) -> pd.Series:
    c = close_series.to_numpy(dtype=float)
    n = c.size
    rsi = np.full(n, np.nan)
    if n < length + 1:
        return pd.Series(rsi, index=close_series.index)

    delta = np.diff(c)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = gains[:length].mean()
    avg_loss = losses[:length].mean()
    rs = np.inf if avg_loss == 0 else (avg_gain / avg_loss)
    rsi[length] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(length + 1, n):
        gain, loss = gains[i - 1], losses[i - 1]
        avg_gain = (avg_gain * (length - 1) + gain) / length
        avg_loss = (avg_loss * (length - 1) + loss) / length
        rs = np.inf if avg_loss == 0 else (avg_gain / avg_loss)
        rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    return pd.Series(np.clip(rsi, 0.0, 100.0), index=close_series.index)


# --------------------------
# main
# --------------------------
def main():
    args = parse_args()

    # Symbol / timeframe
    sym_guess, tf_guess = infer_symbol_timeframe(args.csv)
    symbol = args.symbol or sym_guess or "UNKNOWN"
    timeframe = args.timeframe or tf_guess or "unknown"

    # Read data
    df = pd.read_csv(args.csv, parse_dates=["Time"]).sort_values("Time").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
        df[col] = df[col].astype(float)

    open_ = df["Open"]; high = df["High"]; low = df["Low"]; close = df["Close"]

    # ===== RSI =====
    df["RSI14"] = rsi_tradingview(close, args.rsi_period)
    # 1..5 score from RSI zones
    df["RSI_Score"] = np.select(
        [
            df["RSI14"] < 30,
            (df["RSI14"] >= 30) & (df["RSI14"] < 45),
            (df["RSI14"] >= 45) & (df["RSI14"] <= 55),
            (df["RSI14"] > 55) & (df["RSI14"] <= 70),
            df["RSI14"] > 70,
        ],
        [1, 2, 3, 4, 5],
        default=3
    ).astype(int)

    # ===== MACD =====
    df["EMA12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA26"] = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = df["EMA12"] - df["EMA26"]
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Hist"] = df["MACD"] - df["Signal"]

    macd_cross = np.sign(df["MACD"] - df["Signal"])  # -1,0,+1
    hist_mom = np.sign(df["Hist"] - df["Hist"].shift(1))
    df["MACD_Score"] = np.select(
        [
            (macd_cross > 0) & (hist_mom > 0),   # strong bull
            (macd_cross > 0) & (hist_mom <= 0),  # mild bull
            (macd_cross < 0) & (hist_mom < 0),   # strong bear
            (macd_cross < 0) & (hist_mom >= 0),  # mild bear
        ],
        [5, 4, 1, 2],
        default=3
    ).astype(int)

    # ===== Bollinger Bands =====
    df["SMA20"] = close.rolling(args.bb_period, min_periods=args.bb_period).mean()
    std20 = close.rolling(args.bb_period, min_periods=args.bb_period).std(ddof=0).replace(0.0, np.nan)
    df["STD20"] = std20
    df["BB_Upper"] = df["SMA20"] + 2 * df["STD20"]
    df["BB_Lower"] = df["SMA20"] - 2 * df["STD20"]
    df["BB_Z"] = (close - df["SMA20"]) / df["STD20"]
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["SMA20"]

    # Mean-reversion / breakout style BB score
    prev_out_upper = close.shift(1) > df["BB_Upper"].shift(1)
    back_inside = close <= df["BB_Upper"]
    mr_short = (prev_out_upper & back_inside)  # re-entry
    ema20 = close.ewm(span=args.ema_period, adjust=False, min_periods=args.ema_period).mean()
    ema_rising = ema20 > ema20.shift(1)
    trend_long = (close > df["BB_Upper"]) & ema_rising

    df["BB_Score"] = np.select(
        [
            (close < df["BB_Lower"]),  # potential MR long
            mr_short,                  # MR short setup
            trend_long,                # trend breakout
            (close > df["BB_Upper"]),  # stretched
        ],
        [4, 2, 5, 1],
        default=3
    ).astype(int)

    # ===== Bias (EMA/SMA stack) =====
    df[f"SMA{args.sma_period}"] = close.rolling(args.sma_period, min_periods=args.sma_period).mean()
    df[f"EMA{args.ema_period}"] = close.ewm(span=args.ema_period, adjust=False, min_periods=args.ema_period).mean()
    ema = df[f"EMA{args.ema_period}"]; sma = df[f"SMA{args.sma_period}"]
    bear_stack   = (close < ema) & (ema < sma)
    bull_stack   = (close > ema) & (ema > sma)
    between_mas  = ((close >= sma) & (close <= ema)) | ((close >= ema) & (close <= sma))
    ema_slope_up = ema > ema.shift(1)

    df["Bias_Score"] = np.select(
        [
            bear_stack,
            between_mas & ~ema_slope_up,  # transition down
            between_mas & ema_slope_up,   # transition up
            bull_stack,
        ],
        [1, 2, 4, 5],
        default=3
    ).astype(int)

    # ===== ATR Vol regimes =====
    df["PrevClose"] = close.shift(1)
    tr1 = high - low
    tr2 = (high - df["PrevClose"]).abs()
    tr3 = (low - df["PrevClose"]).abs()
    df["TR"] = np.nanmax(np.vstack([tr1, tr2, tr3]), axis=0)
    df["ATR14"] = df["TR"].ewm(span=args.atr_period, adjust=False, min_periods=args.atr_period).mean()
    df["ATR_Pct"] = df["ATR14"] / close
    if df["ATR_Pct"].notna().sum() >= 3:
        atr_q = df["ATR_Pct"].quantile([0.33, 0.66]).to_list()
    else:
        atr_q = [df["ATR_Pct"].median(), df["ATR_Pct"].median()]
    df["Vol_Regime"] = np.digitize(df["ATR_Pct"], bins=atr_q, right=False).astype(int)  # 0,1,2
    df["Volatile"] = np.where(df["Vol_Regime"] == 2, "Volatile", "Not Volatile")

    # ===== Build Tech_Scores (concise) =====
    scores_out = pd.DataFrame({
        "Symbol": symbol,
        "Time": df["Time"],
        "Close": df["Close"],
        "RSI_Score": df["RSI_Score"],
        "MACD_Score": df["MACD_Score"],
        "BB_Score": df["BB_Score"],
        "Bias_Score": df["Bias_Score"],
        "Vol_Regime": df["Vol_Regime"],
        "Volatile": df["Volatile"],
    })
    scores_out["Total_Score_Unweighted"] = (
        scores_out["RSI_Score"] + scores_out["MACD_Score"] + scores_out["BB_Score"] + scores_out["Bias_Score"]
    )
    scores_out["Total_Score_Weighted"] = (
        args.w_rsi  * scores_out["RSI_Score"] +
        args.w_macd * scores_out["MACD_Score"] +
        args.w_bb   * scores_out["BB_Score"] +
        args.w_bias * scores_out["Bias_Score"]
    )

    # ===== Build Tech_Raw (full indicators) =====
    raw_out = df[[
        "Time", "Open", "High", "Low", "Close",
        "RSI14",
        "EMA12", "EMA26", "MACD", "Signal", "Hist",
        "SMA20", "STD20", "BB_Upper", "BB_Lower", "BB_Z", "BB_Width",
        f"SMA{args.sma_period}", f"EMA{args.ema_period}",
        "ATR14", "ATR_Pct"
    ]].copy()
    raw_out.insert(0, "Symbol", symbol)

    # ===== Save (clean names by default) =====
    start_str = pd.to_datetime(df["Time"].min()).strftime("%Y%m%d")
    end_str   = pd.to_datetime(df["Time"].max()).strftime("%Y%m%d")

    out_dir = Path(args.out_root) / symbol / timeframe
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.append_dates:
        prefix = f"{symbol}_{timeframe}_{start_str}-{end_str}"
    else:
        prefix = f"{symbol}_{timeframe}"

    scores_path = out_dir / f"{prefix}_Tech_Scores.csv"
    raw_path    = out_dir / f"{prefix}_Tech_Raw.csv"

    scores_out.to_csv(scores_path, index=False)
    raw_out.to_csv(raw_path, index=False)

    print("✅ Saved:")
    print("  ", scores_path)
    print("  ", raw_path)


if __name__ == "__main__":
    main()
