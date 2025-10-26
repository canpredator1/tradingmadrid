#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import pandas as pd
import numpy as np
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="Summarize win/loss % per BUY STATE from pooled Markov CSV.")
    p.add_argument("--input", required=True,
                   help="Path to pooled combined CSV (e.g., results/_combined/markov_pooled_with_backtest.csv)")
    p.add_argument("--side", choices=["LONG", "SHORT"], default="LONG",
                   help="Which side to analyze (default: LONG)")
    p.add_argument("--min-trades", type=int, default=10,
                   help="Minimum total trades per buy state to include (default: 10)")
    p.add_argument("--output", default=None,
                   help="Optional output CSV path. If omitted, writes next to input.")
    return p.parse_args()

def main():
    args = parse_args()
    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(f"Input CSV not found: {inp}")

    df = pd.read_csv(inp)

    # Filter side
    if "Side" not in df.columns:
        raise ValueError("CSV must contain a 'Side' column (LONG/SHORT).")
    df = df[df["Side"] == args.side].copy()
    if df.empty:
        raise RuntimeError(f"No rows found for side={args.side}.")

    # Choose the right buy-state columns
    if args.side == "LONG":
        buy_cols = [c for c in df.columns if c.startswith("Buy_")]
    else:  # SHORT
        buy_cols = [c for c in df.columns if c.startswith("Short_from_")]

    if not buy_cols:
        raise RuntimeError(f"No buy-state columns found for side={args.side}.")

    # Trades & wins per row
    if "BT_Trades" not in df.columns or "BT_WinRate" not in df.columns:
        raise ValueError("CSV must include BT_Trades and BT_WinRate columns.")
    df["Trades"] = pd.to_numeric(df["BT_Trades"], errors="coerce").fillna(0).astype(int)
    df["Wins"]   = pd.to_numeric(df["BT_WinRate"], errors="coerce").fillna(0.0) * df["Trades"]

    # Aggregate per buy state
    grp = df.groupby(buy_cols, dropna=False).agg(
        TotalTrades=("Trades", "sum"),
        TotalWins=("Wins", "sum"),
    ).reset_index()

    # Compute win% & lose%
    grp = grp[grp["TotalTrades"] > 0].copy()
    grp["WinPct"]  = grp["TotalWins"] / grp["TotalTrades"]
    grp["LosePct"] = 1.0 - grp["WinPct"]

    # Filter by min trades
    grp = grp[grp["TotalTrades"] >= int(args.min_trades)].copy()

    # Sort
    grp.sort_values(["WinPct", "TotalTrades"], ascending=[False, False], inplace=True)

    # Nice ordering: state cols first, then metrics
    metric_cols = ["TotalTrades", "WinPct", "LosePct"]
    ordered_cols = buy_cols + metric_cols
    grp = grp[ordered_cols]

    # Output path
    if args.output:
        out_path = Path(args.output)
    else:
        out_dir = inp.parent
        side_tag = args.side.lower()
        out_path = out_dir / f"buy_state_winloss_{side_tag}.csv"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    grp.to_csv(out_path, index=False)

    # Console preview
    print(f"[OK] Wrote: {out_path}")
    preview = grp.head(20).copy()
    # Format percents for readability in console only
    preview["WinPct"]  = (preview["WinPct"]*100).round(2)
    preview["LosePct"] = (preview["LosePct"]*100).round(2)
    print("\nTop states by Win%:")
    print(preview.to_string(index=False))

if __name__ == "__main__":
    main()
