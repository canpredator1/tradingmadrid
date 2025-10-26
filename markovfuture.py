#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
markovfuture.py

Q-learning (per-symbol or pooled) with LONG+SHORT, organized outputs, and bounds-safe backtest.

Schemas supported (scores schema recommended):
  Symbol, Time, Close, RSI_Score, MACD_Score, BB_Score, Bias_Score, [Vol_Regime], [Volatile]
  or
  Symbol, Time, Close, RSI_State, MACD_State, BB_State, Bias_State, [BB_Width_Regime], [Vol_Regime|Volatile]

Outputs (no dates in names by default):
  results/<SYMBOL>/<TIMEFRAME>/qlearn/<SYM>_<TF>[_SUFFIX]_q_policy.csv
  results/<SYMBOL>/<TIMEFRAME>/qlearn/<SYM>_<TF>[_SUFFIX]_q_metrics.json
  results/checkpoints/<SYMBOL>/<TIMEFRAME>/<SYM>_<TF>_q.npz
  results/checkpoints/<SYMBOL>/<TIMEFRAME>/<SYM>_<TF>_map.json

Use --append-dates to add <START>-<END> to report filenames (checkpoints stay date-free).

Action legend (also saved in metrics):
  0 = FLAT, 1 = LONG, 2 = SHORT
"""

import argparse
import json
import os
import re
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd

# ---------- Schema helpers ----------
SCORES_SET = ["RSI_Score", "MACD_Score", "BB_Score", "Bias_Score"]
STATES_SET = ["RSI_State", "MACD_State", "BB_State", "Bias_State"]

def detect_schema(cols: List[str]) -> str:
    has_scores = all(c in cols for c in SCORES_SET)
    has_states = all(c in cols for c in STATES_SET)
    if has_states: return "states"
    if has_scores: return "scores"
    if any(c.endswith("_State") for c in cols): return "states"
    raise ValueError("CSV must provide either Scores or States columns.")

# ---------- Filename inference ----------
def infer_symbol_timeframe(path: str) -> Tuple[Optional[str], Optional[str]]:
    name = os.path.basename(path)
    m = re.match(r"^([A-Za-z0-9.\-]+)_([A-Za-z0-9]+_[A-Za-z0-9]+)_", name)
    if m: return m.group(1), m.group(2)
    m2 = re.match(r"^([A-Za-z0-9.\-]+).*_([0-9]+[a-zA-Z]?_[0-9]+[a-zA-Z]?)\.csv$", name)
    if m2: return m2.group(1), m2.group(2)
    m3 = re.match(r"^([A-Za-z0-9.\-]+)_", name)
    return (m3.group(1) if m3 else None), None

# ---------- Data loading / prep ----------
def load_and_prepare(path: str, include_width: bool, drop_rare: int,
                     symbol: Optional[str], symbol_col: str):
    if not os.path.isfile(path):
        if os.path.isfile(path + ".csv"):
            path += ".csv"
        else:
            raise FileNotFoundError(path)

    df = pd.read_csv(path)

    # Normalize time/price
    if "Time" not in df.columns or "Close" not in df.columns:
        raise ValueError("CSV needs 'Time' and 'Close' columns.")
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce", utc=True).dt.tz_convert(None)
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Time", "Close"]).sort_values("Time").reset_index(drop=True)

    # Optional per-symbol filter
    if symbol:
        if symbol_col not in df.columns:
            raise ValueError(f"--symbol was provided but '{symbol_col}' column is missing in CSV.")
        df = df[df[symbol_col].astype(str) == str(symbol)].copy().sort_values("Time").reset_index(drop=True)
        if df.empty:
            raise RuntimeError(f"No rows for symbol '{symbol}' in {path}.")

    schema = detect_schema(list(df.columns))

    # Build state columns (STATE_ID built over **all rows** before splitting)
    state_cols: List[str] = []
    if schema == "scores":
        # Clamp/clean scores
        for c, lo, hi in [("RSI_Score",1,5), ("MACD_Score",1,5), ("BB_Score",1,5), ("Bias_Score",1,6)]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df[df[c].between(lo, hi, inclusive="both")]
            df[c] = df[c].astype(int)
        state_cols = SCORES_SET[:]
        # Prefer Vol_Regime; else Volatile
        if "Vol_Regime" in df.columns:
            df["Vol_Regime"] = pd.to_numeric(df["Vol_Regime"], errors="coerce").fillna(0).astype(int)
            state_cols.append("Vol_Regime")
        elif "Volatile" in df.columns:
            df["Volatile"] = (
                df["Volatile"].astype(str).str.strip().str.lower()
                .map({"volatile": True, "not volatile": False, "true": True, "false": False, "1": True, "0": False})
            ).fillna(False).astype(bool)
            state_cols.append("Volatile")
    else:
        # States schema
        for c in STATES_SET:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(pd.Int64Dtype())
        df = df.dropna(subset=STATES_SET).copy()
        for c in STATES_SET: df[c] = df[c].astype(int)
        state_cols = STATES_SET[:]
        if include_width and "BB_Width_Regime" in df.columns:
            df["BB_Width_Regime"] = pd.to_numeric(df["BB_Width_Regime"], errors="coerce").fillna(0).astype(int)
            state_cols.append("BB_Width_Regime")
        if "Vol_Regime" in df.columns:
            df["Vol_Regime"] = pd.to_numeric(df["Vol_Regime"], errors="coerce").fillna(0).astype(int)
            state_cols.append("Vol_Regime")
        elif "Volatile" in df.columns:
            df["Volatile"] = (
                df["Volatile"].astype(str).str.strip().str.lower()
                .map({"volatile": True, "not volatile": False, "true": True, "false": False, "1": True, "0": False})
            ).fillna(False).astype(bool)
            state_cols.append("Volatile")

    # Drop ultra-rare states if requested
    if drop_rare and drop_rare > 1 and state_cols:
        counts = df.groupby(state_cols).size()
        rare_idx = set(counts[counts < drop_rare].index)
        if rare_idx:
            mask = ~df.set_index(state_cols).index.isin(rare_idx)
            df = df[mask].reset_index(drop=True)

    # Build STATE_ID over the full (filtered) dataset
    tuples = [tuple(getattr(r, c) for c in state_cols) for r in df.itertuples(index=False)]
    uniq = sorted(set(tuples))
    sid_map: Dict[Tuple, int] = {t: i for i, t in enumerate(uniq)}
    df["STATE_ID"] = [sid_map[t] for t in tuples]
    S_total = len(uniq)
    return df, state_cols, sid_map, S_total

# ---------- Train / evaluate ----------
def compute_forward_log_return(close: np.ndarray, k: int) -> np.ndarray:
    if k < 1:
        raise ValueError("horizon k must be >=1")
    lr = np.full(len(close), np.nan, dtype=float)
    valid = np.arange(0, len(close) - k, dtype=int)
    lr[valid] = np.log(close[valid + k] / close[valid])
    return lr

def run_q_learning(train_sid: np.ndarray,
                   train_close: np.ndarray,
                   horizon: int,
                   gamma: float,
                   alpha: float,
                   eps0: float,
                   eps1: float,
                   epochs: int,
                   cost_bps: float,
                   Q_init: Optional[np.ndarray],
                   S_total: int,
                   seed: int = 42):
    """
    3 actions: 0=FLAT, 1=LONG, 2=SHORT
    Reward uses k-step forward log-return:
      a=1 → +lr, a=2 → -lr, a=0 → 0
    Transaction cost (bps) charged whenever action changes from previous bar.
    """
    rng = np.random.default_rng(seed)
    A = 3  # FLAT, LONG, SHORT
    Q = np.zeros((S_total, A), dtype=float) if Q_init is None else Q_init.copy()
    if Q.shape[0] < S_total:
        Q = np.vstack([Q, np.zeros((S_total - Q.shape[0], A), dtype=float)])
    elif Q.shape[0] > S_total:
        Q = Q[:S_total, :]

    fwd_lr = compute_forward_log_return(train_close, horizon)  # per state step reward baseline
    cost = cost_bps / 10000.0

    for ep in range(epochs):
        eps = eps0 + (eps1 - eps0) * (ep / max(1, epochs - 1))
        prev_a = 0
        for t in range(len(train_sid) - horizon):
            s = int(train_sid[t])
            # epsilon-greedy
            if rng.random() < eps:
                a = int(rng.integers(0, A))
            else:
                a = int(np.argmax(Q[s, :]))

            base = float(fwd_lr[t])
            r = (a == 1) * base + (a == 2) * (-base)  # long vs short
            if a != prev_a:
                r -= cost

            sp = int(train_sid[t + 1])
            ap_best = int(np.argmax(Q[sp, :]))
            Q[s, a] = (1 - alpha) * Q[s, a] + alpha * (r + gamma * Q[sp, ap_best])

            prev_a = a
    return Q

def backtest_with_policy(sid: np.ndarray, close: np.ndarray, policy: np.ndarray, cost_bps: float):
    """
    Bounds-safe backtest with 3 actions: 0=FLAT,1=LONG,2=SHORT.
    - Unknown state indices map to FLAT (0).
    - Transaction cost charged when action changes between bars.
    - Per-bar reward uses single-step log-return (k=1):
        long:  +log(C[t+1]/C[t])
        short: -log(C[t+1]/C[t])
    """
    pos = 0
    cost = cost_bps / 10000.0
    rets = []
    P = int(len(policy))
    for t in range(len(sid) - 1):
        s = int(sid[t])
        a = int(policy[s]) if 0 <= s < P else 0
        toggle_cost = cost if a != pos else 0.0
        step = float(np.log(close[t + 1] / close[t]))
        r = (a == 1) * step + (a == 2) * (-step) - toggle_cost
        rets.append(r)
        pos = a
    rets = np.array(rets, float)
    if len(rets) == 0:
        return {"total_return": 0.0, "max_drawdown": 0.0, "n_bars": 0}
    eq = np.exp(np.cumsum(rets))
    total = float(eq[-1] - 1.0)
    maxdd = float((eq / np.maximum.accumulate(eq) - 1.0).min())
    return {"total_return": total, "max_drawdown": maxdd, "n_bars": int(len(rets))}

# ---------- Checkpoint I/O ----------
def save_checkpoint(path_prefix: str, Q: np.ndarray, state_cols: List[str], sid_map: Dict[Tuple, int]):
    os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
    np.savez(path_prefix + "_q.npz", Q=Q)
    mapping = {"state_cols": state_cols, "sid_tuples": [list(t) for t, _ in sorted(sid_map.items(), key=lambda kv: kv[1])]}
    with open(path_prefix + "_map.json", "w") as f:
        json.dump(mapping, f, indent=2)

def load_checkpoint(path_prefix: str):
    q_path = path_prefix + "_q.npz"; m_path = path_prefix + "_map.json"
    if not (os.path.isfile(q_path) and os.path.isfile(m_path)):
        return None, None
    Q = np.load(q_path)["Q"]
    with open(m_path, "r") as f:
        mapping = json.load(f)
    old_state_cols = mapping.get("state_cols", [])
    old_tuples = [tuple(x) for x in mapping.get("sid_tuples", [])]
    old_sid_map = {t: i for i, t in enumerate(old_tuples)}
    return Q, (old_state_cols, old_sid_map)

# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser(description="Q-learning with LONG+SHORT, organized outputs & checkpoints (bounds-safe).")
    p.add_argument("--csv", required=True, help="Input CSV (scores or states schema).")
    p.add_argument("--symbol", default=None, help="Train on this symbol only (otherwise pooled).")
    p.add_argument("--symbol-col", default="Symbol")
    p.add_argument("--timeframe", default=None, help="Label, e.g., 1y_1d. If omitted, inferred or 'unknown'.")
    p.add_argument("--suffix", default="", help="Optional suffix for filenames, e.g., v2")
    p.add_argument("--append-dates", action="store_true", help="Append <START>-<END> to report filenames")

    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--epsilon-start", type=float, default=0.2)
    p.add_argument("--epsilon-end", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--train-split", type=float, default=0.8)
    p.add_argument("--transaction-cost-bps", type=float, default=10.0)
    p.add_argument("--include-width-regime", action="store_true")
    p.add_argument("--drop-rare-states", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--out-root", default="results", help="Root for reports")
    p.add_argument("--ckpt-root", default="results/checkpoints", help="Root for checkpoints")
    return p.parse_args()

# ---------- Main ----------
def main():
    args = parse_args()

    # Symbol/timeframe for organized output
    sym_guess, tf_guess = infer_symbol_timeframe(args.csv)
    symbol = args.symbol or sym_guess or "POOLED"
    timeframe = args.timeframe or tf_guess or "unknown"
    suffix = f"_{args.suffix}" if args.suffix else ""

    # Load/prep (STATE_ID built over full dataset)
    df, state_cols, sid_map, S_total = load_and_prepare(
        args.csv,
        include_width=args.include_width_regime,
        drop_rare=args.drop_rare_states,
        symbol=(None if symbol == "POOLED" else symbol),
        symbol_col=args.symbol_col,
    )

    # Train/test split
    n = len(df)
    if n < 20:
        print(f"⚠️ Only {n} rows after filtering; results may be unstable.")
    cut = max(5, int(n * args.train_split))
    df_train, df_test = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)

    # Output dirs
    report_dir = os.path.join(args.out_root, symbol, timeframe, "qlearn")
    ckpt_dir = os.path.join(args.ckpt_root, symbol, timeframe)
    os.makedirs(report_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Clean filenames by default (no dates); optional append
    start_str = pd.to_datetime(df["Time"].min()).strftime("%Y%m%d")
    end_str   = pd.to_datetime(df["Time"].max()).strftime("%Y%m%d")
    base = f"{symbol}_{timeframe}{suffix}"
    base_with_dates = f"{symbol}_{timeframe}_{start_str}-{end_str}{suffix}"
    file_prefix = base_with_dates if args.append_dates else base

    # Checkpoints never include dates
    ckpt_prefix = os.path.join(ckpt_dir, f"{symbol}_{timeframe}")

    # Load checkpoint (only if state schema matches, resize if actions changed)
    Q_prev, meta = load_checkpoint(ckpt_prefix)
    if meta is not None:
        old_state_cols, _ = meta
        if old_state_cols != state_cols:
            print("⚠️ State columns changed; starting fresh Q (old checkpoint ignored).")
            Q_prev = None
        else:
            # If an old checkpoint had 2 actions, expand to 3 (SHORT)
            if Q_prev is not None and Q_prev.shape[1] == 2:
                pad = np.zeros((Q_prev.shape[0], 1), dtype=float)
                Q_prev = np.hstack([Q_prev, pad])

    # Train Q-learning (3 actions)
    Q = run_q_learning(
        train_sid=df_train["STATE_ID"].values,
        train_close=df_train["Close"].values,
        horizon=args.horizon,
        gamma=args.gamma,
        alpha=args.alpha,
        eps0=args.epsilon_start,
        eps1=args.epsilon_end,
        epochs=args.epochs,
        cost_bps=args.transaction_cost_bps,
        Q_init=Q_prev,
        S_total=S_total,
        seed=args.seed,
    )

    policy = np.argmax(Q, axis=1)  # 0=FLAT, 1=LONG, 2=SHORT

    # Bounds-safe backtests
    res_train = backtest_with_policy(df_train["STATE_ID"].values, df_train["Close"].values, policy, args.transaction_cost_bps)
    res_test  = backtest_with_policy(df_test["STATE_ID"].values,  df_test["Close"].values,  policy, args.transaction_cost_bps)

    # Save policy CSV
    inv_map = {v: k for k, v in sid_map.items()}
    rows = []
    for sid in range(len(policy)):
        t = inv_map.get(sid)
        if t is None: continue
        row = {"STATE_ID": sid, "Action": int(policy[sid])}  # 0=FLAT, 1=LONG, 2=SHORT
        for i, c in enumerate(state_cols):
            row[c] = t[i]
        rows.append(row)
    policy_path = os.path.join(report_dir, f"{file_prefix}_q_policy.csv")
    pd.DataFrame(rows).to_csv(policy_path, index=False)

    # Save metrics JSON (include action legend)
    metrics_path = os.path.join(report_dir, f"{file_prefix}_q_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "symbol": (None if symbol == "POOLED" else symbol),
            "timeframe": timeframe,
            "state_cols": state_cols,
            "action_legend": { "0": "FLAT", "1": "LONG", "2": "SHORT" },
            "train": res_train,
            "test": res_test,
            "params": {
                "horizon": args.horizon, "gamma": args.gamma, "alpha": args.alpha,
                "epsilon_start": args.epsilon_start, "epsilon_end": args.epsilon_end,
                "epochs": args.epochs, "train_split": args.train_split,
                "transaction_cost_bps": args.transaction_cost_bps,
                "include_width_regime": args.include_width_regime,
                "drop_rare_states": args.drop_rare_states, "seed": args.seed
            }
        }, f, indent=2)

    # Save/update checkpoint
    save_checkpoint(ckpt_prefix, Q, state_cols, sid_map)

    print(f"✅ Saved policy     → {policy_path}")
    print(f"✅ Saved metrics    → {metrics_path}")
    print(f"✅ Saved checkpoint → {ckpt_prefix}_q.npz / _map.json")
    print("[Train] total:", round(res_train["total_return"], 6), "maxDD:", round(res_train["max_drawdown"], 6))
    print("[Test ] total:",  round(res_test["total_return"], 6),  "maxDD:", round(res_test["max_drawdown"], 6))

if __name__ == "__main__":
    main()
