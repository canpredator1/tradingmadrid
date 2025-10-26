#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rank.py

Read your Tech_Scores / States CSV, take the *latest* state, and report:
  - next-candle WinRate from this (or a relaxed) state
  - sample size used
  - the top K most-likely next states (for the matched condition)

It progressively relaxes the matching condition if there are no exact
historical occurrences, e.g. drop Vol_Regime first, then Bias, etc.

Usage:
  python rank.py --csv "data/AAPL/1d_1y/AAPL_1d_1y_Tech_Scores.csv"
Options:
  --use-scores                 force Scores schema (RSI_Score,...)
  --include-width-regime       include BB_Width_Regime when present (states schema)
  --top-k 3                    how many next states to list (default 3)
"""

import argparse
import os
from typing import List, Tuple, Optional, Dict
import numpy as np
import pandas as pd
from collections import Counter

SCORES_SET = ["RSI_Score", "MACD_Score", "BB_Score", "Bias_Score"]  # + Vol_Regime or Volatile
STATES_SET = ["RSI_State", "MACD_State", "BB_State", "Bias_State"]  # + BB_Width_Regime, Vol_Regime/Volatile

def detect_schema(cols: List[str]) -> str:
    has_scores = all(c in cols for c in SCORES_SET)
    has_states = all(c in cols for c in STATES_SET)
    if has_states: return "states"
    if has_scores: return "scores"
    if any(c.endswith("_State") for c in cols): return "states"
    raise ValueError("CSV must provide either a Scores or a States schema.")

def parse_args():
    p = argparse.ArgumentParser(description="Show next-candle win rate from the latest state (with back-off).")
    p.add_argument("--csv", required=True)
    p.add_argument("--use-scores", action="store_true")
    p.add_argument("--include-width-regime", action="store_true")
    p.add_argument("--top-k", type=int, default=3)
    return p.parse_args()

def load_df(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        if os.path.isfile(path + ".csv"):
            path += ".csv"
        else:
            raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "Time" not in df.columns or "Close" not in df.columns:
        raise ValueError("CSV must include 'Time' and 'Close'.")
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce", utc=True).dt.tz_convert(None)
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Time", "Close"]).sort_values("Time").reset_index(drop=True)
    return df

def choose_state_cols(df: pd.DataFrame, use_scores: bool, include_width: bool) -> List[str]:
    cols = df.columns.tolist()
    schema = "scores" if use_scores else detect_schema(cols)
    if schema == "scores":
        for c in SCORES_SET:
            if c not in cols: raise ValueError(f"Missing column: {c}")
        state_cols = SCORES_SET[:]
        if "Vol_Regime" in cols:
            state_cols.append("Vol_Regime")
        elif "Volatile" in cols:
            state_cols.append("Volatile")
        return state_cols
    # states schema
    for c in STATES_SET:
        if c not in cols: raise ValueError(f"Missing column: {c}")
    state_cols = STATES_SET[:]
    if include_width and "BB_Width_Regime" in cols:
        state_cols.append("BB_Width_Regime")
    if "Vol_Regime" in cols:
        state_cols.append("Vol_Regime")
    elif "Volatile" in cols:
        state_cols.append("Volatile")
    return state_cols

def normalize_state_columns(df: pd.DataFrame, state_cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in state_cols:
        if c == "Volatile":
            # map to bool (robust to strings/ints)
            df[c] = (
                df[c].astype(str).str.strip().str.lower()
                .map({"volatile": True, "not volatile": False, "true": True, "false": False, "1": True, "0": False})
                .fillna(df[c])
            )
            df[c] = df[c].replace({"True": True, "False": False})
        else:
            # try numeric coercion; leave as-is if already int
            if not pd.api.types.is_integer_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
                tmp = pd.to_numeric(df[c], errors="coerce")
                if tmp.notna().any():
                    df[c] = tmp.astype(int, errors="ignore")
    return df

def row_to_tuple(row, cols: List[str]) -> tuple:
    out = []
    for c in cols:
        v = getattr(row, c)
        if isinstance(v, (np.bool_, bool)):
            out.append(bool(v))
        else:
            try:
                out.append(int(v))
            except Exception:
                out.append(v)
    return tuple(out)

def compute_next_lr(close: np.ndarray) -> np.ndarray:
    return np.log(close[1:] / close[:-1])

def mask_equals(df: pd.DataFrame, cols: List[str], values: tuple) -> np.ndarray:
    m = np.ones(len(df), dtype=bool)
    for c, v in zip(cols, values):
        if isinstance(v, (np.bool_, bool)):
            m &= (df[c].astype(bool).values == bool(v))
        else:
            m &= (df[c].values == v)
    return m

def backoff_plans(state_cols: List[str]) -> List[List[str]]:
    """
    Create a sequence of match plans from strict -> loose.
    We drop Vol/Width first, then soften BB/Bias, then MACD/RSI.
    """
    cols = state_cols[:]
    loose = []

    # Identify optional dims
    vol_like = [c for c in cols if c in ("Vol_Regime", "Volatile")]
    width = [c for c in cols if c == "BB_Width_Regime"]

    base = [c for c in cols if c not in vol_like + width]

    # 1) strict: all dims
    loose.append(cols)
    # 2) drop vol first
    if vol_like:
        loose.append([c for c in cols if c not in vol_like])
    # 3) drop width next
    if width:
        loose.append([c for c in cols if c not in width + vol_like])

    # 4) progressively drop lower-signal dims: Bias, BB, MACD, RSI
    prio = ["Bias_Score","Bias_State","BB_Score","BB_State","MACD_Score","MACD_State","RSI_Score","RSI_State"]
    remain = [c for c in base if c not in width + vol_like]
    for p in prio:
        if p in remain and len(remain) > 1:
            remain = [c for c in remain if c != p]
            loose.append(remain + width + vol_like)  # keep order less important here

    # Ensure unique & keep original order precedence
    uniq = []
    seen = set()
    for plan in loose:
        key = tuple(plan)
        if key not in seen:
            seen.add(key)
            uniq.append(plan)
    return uniq

def main():
    args = parse_args()
    df = load_df(args.csv)
    state_cols = choose_state_cols(df, use_scores=args.use_scores, include_width=args.include_width_regime)
    df = normalize_state_columns(df, state_cols)

    # Build state tuples
    rows = list(df.itertuples(index=False))
    states_seq = [row_to_tuple(r, state_cols) for r in rows]
    if len(states_seq) < 2:
        raise RuntimeError("Not enough rows to compute next-candle transitions.")
    close = df["Close"].to_numpy(float)
    next_lr = compute_next_lr(close)

    # Latest row & strict tuple
    latest = rows[-1]
    strict_tuple = row_to_tuple(latest, state_cols)

    # Try match plans from strict to loose
    plans = backoff_plans(state_cols)

    used_cols: Optional[List[str]] = None
    used_tuple: Optional[tuple] = None
    idxs: Optional[List[int]] = None

    for plan in plans:
        # build the tuple for this plan (subset of state_cols)
        sub_tuple = tuple(getattr(latest, c) for c in plan)
        # find indices (exclude last row because no next candle)
        mask = mask_equals(df.iloc[:-1], plan, sub_tuple)
        indices = np.flatnonzero(mask).tolist()
        if len(indices) > 0:
            used_cols = plan
            used_tuple = sub_tuple
            idxs = indices
            break

    # Report
    print("\n=== Latest indicators ===")
    print({c: getattr(latest, c) for c in state_cols})

    if idxs is None or len(idxs) == 0:
        print("\nNo historical matches even after back-off.")
        return

    wr = float((next_lr[idxs] > 0).mean())
    print("\nMatched condition (possibly relaxed):")
    print("Columns used:", used_cols)
    print("Tuple:       ", dict(zip(used_cols, used_tuple)))
    print(f"Samples: {len(idxs)} | Next-bar WinRate: {wr:.2%}")

    # Top-K next states under the matched condition
    # Map each matched index i to its next state's FULL tuple (using full state_cols)
    next_states = [states_seq[i + 1] for i in idxs]
    counts = Counter(next_states)
    total = sum(counts.values())
    items = sorted(((s, counts[s] / total) for s in counts), key=lambda kv: kv[1], reverse=True)

    print(f"\nTop {min(args.top_k, len(items))} most likely next states:")
    for s_next, p in items[: args.top_k]:
        # conditional WR for transitions that ended in s_next
        idx_tr = [i for i in idxs if states_seq[i + 1] == s_next]
        wr_next = float((next_lr[idx_tr] > 0).mean()) if idx_tr else np.nan
        print(f"- P(next)={p:.2%} | Next-bar WR={wr_next:.2%} | {dict(zip(state_cols, s_next))}")

if __name__ == "__main__":
    main()
