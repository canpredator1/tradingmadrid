#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
markov_ranker_pooled.py — build ONE pooled Markov model from many CSVs
and output ONE combined strategy table (LONG + SHORT) with pooled backtest
metrics across all tickers.

Inputs:
  - One or many CSVs (files or directories via recursive glob)
  - All CSVs must share the same schema (Scores or States)

Output:
  results/_combined/markov_pooled_with_backtest.csv
  Columns:
    Side (LONG/SHORT)
    BuyFreq, BuyOccurrenceCount
    Markov_u_hit, Markov_V_log, Markov_Eret_until_exit, MarkovComposite
    BT_Trades, BT_WinRate, BT_AvgTradeRet, BT_TotalRet_Comp, BT_MaxDrawdown
    [state columns: Buy_*, Sell_* or Short_from_*, Cover_at_*]
    SpanStart, SpanEnd (min/max time across ALL files)
    SourceCount (how many files contributed)

Notes:
  - Pooled Markov transitions are counted within each file (no cross-file jumps).
  - Pooled backtests aggregate trades from all files for each (buy,sell,side).
"""

import argparse, glob, json, os, re, sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCORES_SET = ["RSI_Score", "MACD_Score", "BB_Score", "Bias_Score"]
STATES_SET = ["RSI_State", "MACD_State", "BB_State", "Bias_State"]

# ---------- helpers ----------
def infer_symbol_timeframe(path: str) -> Tuple[Optional[str], Optional[str]]:
    name = os.path.basename(path)
    m = re.match(r"^([A-Za-z0-9.\-]+)_([A-Za-z0-9]+_[A-Za-z0-9]+)_", name)
    if m: return m.group(1), m.group(2)
    m2 = re.match(r"^([A-Za-z0-9.\-]+).*_([0-9]+[a-zA-Z]?_[0-9]+[a-zA-Z]?)\.csv$", name)
    if m2: return m2.group(1), m2.group(2)
    m3 = re.match(r"^([A-Za-z0-9.\-]+)_", name)
    return (m3.group(1) if m3 else None), None

def _detect_schema(cols: List[str]) -> str:
    if all(c in cols for c in STATES_SET): return "states"
    if all(c in cols for c in SCORES_SET): return "scores"
    if any(c.endswith("_State") for c in cols): return "states"
    raise ValueError("Need Scores {RSI_Score,MACD_Score,BB_Score,Bias_Score} or "
                     "States {RSI_State,MACD_State,BB_State,Bias_State}.")

def load_and_clean(path: str,
                   drop_rare_states: int,
                   include_width_regime: bool) -> Tuple[pd.DataFrame, dict]:
    p = Path(path)
    if p.suffix.lower() != ".csv":
        p = p.with_suffix(".csv")
    p = p.resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Could not find CSV: {p}")
    df = pd.read_csv(p)

    if "Time" not in df.columns or "Close" not in df.columns:
        raise ValueError("CSV must include at least 'Time' and 'Close'.")

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce", utc=True)
    df["Time"] = df["Time"].dt.tz_convert(None)
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Time","Close"]).sort_values("Time").reset_index(drop=True)

    schema = _detect_schema(list(df.columns))
    cfg = {"schema": schema, "state_cols": [], "sell_cols": [], "vol_col": None, "width_col": None}

    if schema == "scores":
        for c, lo, hi in [("RSI_Score",1,5), ("MACD_Score",1,5), ("BB_Score",1,5), ("Bias_Score",1,6)]:
            if c not in df.columns: raise ValueError(f"Missing {c}")
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df[df[c].between(lo, hi, inclusive="both")]
            df[c] = df[c].astype(int)
        vol_col=None
        if "Vol_Regime" in df.columns:
            df["Vol_Regime"] = pd.to_numeric(df["Vol_Regime"], errors="coerce").fillna(0).astype(int)
            vol_col="Vol_Regime"
        elif "Volatile" in df.columns:
            df["Volatile"] = (
                df["Volatile"].astype(str).str.strip().str.lower()
                .map({"volatile": True, "not volatile": False, "true": True, "false": False, "1": True, "0": False})
            ).fillna(False).astype(bool)
            vol_col="Volatile"
        state_cols = SCORES_SET[:] + ([vol_col] if vol_col else [])
        cfg["state_cols"]=state_cols
        cfg["sell_cols"]=SCORES_SET[:]
        cfg["vol_col"]=vol_col

    else:
        for c in STATES_SET:
            if c not in df.columns: raise ValueError(f"Missing {c}")
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(pd.Int64Dtype())
        df = df.dropna(subset=STATES_SET).copy()
        for c in STATES_SET: df[c]=df[c].astype(int)

        width_col=None
        if include_width_regime and "BB_Width_Regime" in df.columns:
            df["BB_Width_Regime"]=pd.to_numeric(df["BB_Width_Regime"], errors="coerce").fillna(0).astype(int)
            width_col="BB_Width_Regime"
        vol_col=None
        if "Vol_Regime" in df.columns:
            df["Vol_Regime"]=pd.to_numeric(df["Vol_Regime"], errors="coerce").fillna(0).astype(int)
            vol_col="Vol_Regime"
        elif "Volatile" in df.columns:
            df["Volatile"]=(
                df["Volatile"].astype(str).str.strip().str.lower()
                .map({"volatile": True, "not volatile": False, "true": True, "false": False, "1": True, "0": False})
            ).fillna(False).astype(bool)
            vol_col="Volatile"

        state_cols = STATES_SET[:]
        if width_col: state_cols.append(width_col)
        if vol_col:   state_cols.append(vol_col)

        cfg["state_cols"]=state_cols
        sell_cols = state_cols[:]
        if vol_col and vol_col in sell_cols: sell_cols.remove(vol_col)
        cfg["sell_cols"]=sell_cols
        cfg["vol_col"]=vol_col
        cfg["width_col"]=width_col

    if drop_rare_states and drop_rare_states>1 and len(cfg["state_cols"])>0:
        counts = df.groupby(cfg["state_cols"]).size()
        rare = set(counts[counts < drop_rare_states].index)
        if rare:
            mask = ~df.set_index(cfg["state_cols"]).index.isin(rare)
            df = df[mask].reset_index(drop=True)

    if len(df) < 3:
        raise RuntimeError("Not enough rows after cleaning.")

    return df, cfg

def _row_to_tuple(row, cols: List[str]) -> tuple:
    t=[]
    for c in cols:
        v = getattr(row, c)
        if isinstance(v, (np.bool_, bool)): t.append(bool(v))
        elif pd.isna(v): t.append(None)
        else:
            try: t.append(int(v))
            except Exception: t.append(v)
    return tuple(t)

# ---------- pooled Markov over many dataframes ----------
def build_markov_pooled(dfs: List[pd.DataFrame], state_cols: List[str]):
    # collect all unique states
    all_states=[]
    for df in dfs:
        rows=list(df.itertuples(index=False))
        all_states.extend([_row_to_tuple(r, state_cols) for r in rows])
    states=sorted(list(set(all_states)))
    idx={s:i for i,s in enumerate(states)}
    S=len(states)

    counts=np.zeros((S,S), float)
    sum_lr=np.zeros(S,float)
    n_lr=np.zeros(S,float)

    for df in dfs:
        close = df["Close"].values
        lr = np.zeros(len(df), float)
        if len(df)>=2:
            lr[:-1] = np.log(close[1:] / close[:-1])
        seq=[_row_to_tuple(r, state_cols) for r in df.itertuples(index=False)]
        for t in range(len(seq)-1):
            s=idx[seq[t]]; sp=idx[seq[t+1]]
            counts[s,sp]+=1.0
            sum_lr[s]+=lr[t]; n_lr[s]+=1.0

    P=counts.copy()
    rs=P.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P=np.divide(P, rs, where=(rs!=0.0))
    zero=np.where(rs.squeeze()==0.0)[0]
    for r in zero: P[r,r]=1.0

    mu=np.zeros(S,float)
    nz=n_lr>0
    mu[nz]=sum_lr[nz]/n_lr[nz]
    return states, idx, P, mu

# ---------- backtest helpers ----------
def mask_eq_all(df: pd.DataFrame, key_cols: List[str], key_tuple: tuple) -> np.ndarray:
    m = np.ones(len(df), dtype=bool)
    for c, v in zip(key_cols, key_tuple):
        if isinstance(v,(np.bool_,bool)):
            m &= (df[c].astype(bool).values == bool(v))
        else:
            m &= (df[c].values == v)
    return m

def simulate_returns(closes: np.ndarray, buy_mask: np.ndarray, sell_mask: np.ndarray, side: int, bps: float = 0.0):
    """Return list of per-trade log returns (net of cost)."""
    in_pos=False; entry_px=None
    rets=[]
    for i in range(len(closes)):
        if not in_pos:
            if buy_mask[i]:
                in_pos=True; entry_px=closes[i]
        else:
            if sell_mask[i]:
                if closes[i] == 0 or entry_px == 0: 
                    in_pos=False; entry_px=None; continue
                step=np.log(closes[i]/entry_px)
                gross = step if side==+1 else -step
                net = gross - (bps/10000.0)
                rets.append(net)
                in_pos=False; entry_px=None
    return rets

def summarize_returns(returns: List[float]):
    if not returns:
        return dict(n=0, win=0.0, avg=0.0, total=0.0, maxdd=0.0)
    r=np.array(returns, float)
    n=len(r)
    win=float((r>0).mean())
    avg=float(r.mean())
    eq=np.exp(np.cumsum(r))
    total=float(eq[-1]-1.0)
    maxdd=float((eq/np.maximum.accumulate(eq)-1.0).min())
    return dict(n=n, win=win, avg=avg, total=total, maxdd=maxdd)

# ---------- absorbing solution ----------
def sell_targets_ids(states: List[tuple], idx: Dict[tuple,int], sell_key: tuple,
                     sell_include_vol_dim: bool, sell_cols: List[str],
                     state_cols: List[str], vol_col: Optional[str]) -> List[int]:
    if sell_include_vol_dim or (vol_col is None):
        cand=[s for s in states if s[:len(sell_key)]==sell_key]
    else:
        dim=len(sell_cols)
        cand=[s for s in states if s[:dim]==sell_key]
    return [idx[s] for s in cand]

def absorbing_solution(P: np.ndarray, mu: np.ndarray, targets: List[int]):
    S=len(mu)
    A=np.zeros(S,bool); A[targets]=True
    Pm=P.copy()
    for a in targets:
        Pm[a,:]=0.0; Pm[a,a]=1.0
    T=np.where(~A)[0]; Aidx=np.where(A)[0]
    P_TT=Pm[np.ix_(T,T)]; P_TA=Pm[np.ix_(T,Aidx)]
    I=np.eye(P_TT.shape[0])
    try: N=np.linalg.inv(I-P_TT)
    except np.linalg.LinAlgError: N=np.linalg.pinv(I-P_TT)
    R=P_TA.sum(axis=1, keepdims=True)
    u_T=(N@R).reshape(-1)
    r_T=mu[T]; V_T=N@r_T
    u=np.zeros(S); V=np.zeros(S)
    u[T]=u_T; V[T]=V_T
    u[A]=1.0; V[A]=0.0
    return u,V

# ---------- CLI ----------
def parse_args():
    p=argparse.ArgumentParser(description="Pooled Markov ranker/backtester (one combined output).")
    p.add_argument("--csv", nargs="+", required=True,
                   help="One or more CSV paths or directories. Directories expanded using --glob.")
    p.add_argument("--glob", default="**/*_Tech_Scores.csv",
                   help="Glob used when a directory is provided (supports recursive).")
    p.add_argument("--drop-rare-states", type=int, default=1)
    p.add_argument("--sell-include-vol-dim", action="store_true")
    p.add_argument("--include-width-regime", action="store_true")
    p.add_argument("--transaction-cost-bps", type=float, default=0.0)
    p.add_argument("--combined-root", default="results/_combined")
    p.add_argument("--top-n", type=int, default=25)
    return p.parse_args()

# ---------- main ----------
def main():
    args=parse_args()

    # Expand inputs
    expanded=[]
    for p in args.csv:
        if os.path.isdir(p):
            pattern=os.path.join(p, args.glob)
            expanded += [m for m in glob.glob(pattern, recursive=True) if m.lower().endswith(".csv")]
        else:
            expanded.append(p)
    expanded=[e for e in expanded if e.lower().endswith(".csv")]
    if not expanded:
        print("No CSV inputs found.", file=sys.stderr); sys.exit(1)
    print(f"Matched {len(expanded)} CSV file(s).")

    # Load all, ensure same schema/state cols
    loaded=[]
    schemas=set()
    state_cols_ref=None; sell_cols_ref=None; vol_col_ref=None
    all_min=None; all_max=None
    for fp in expanded:
        df,cfg = load_and_clean(fp, args.drop_rare_states, args.include_width_regime)
        schemas.add(cfg["schema"])
        if state_cols_ref is None:
            state_cols_ref=cfg["state_cols"]; sell_cols_ref=cfg["sell_cols"]; vol_col_ref=cfg["vol_col"]
        else:
            if cfg["state_cols"]!=state_cols_ref:
                raise RuntimeError(f"State columns mismatch between files. Got {cfg['state_cols']} vs {state_cols_ref}")
            if cfg["sell_cols"]!=sell_cols_ref:
                raise RuntimeError(f"Sell columns mismatch between files.")
        loaded.append((fp, df))
        mi=df["Time"].min(); ma=df["Time"].max()
        all_min = mi if all_min is None else min(all_min, mi)
        all_max = ma if all_max is None else max(all_max, ma)

    if len(schemas)!=1:
        raise RuntimeError(f"Mixed schemas found: {schemas}. Make all 'scores' or all 'states'.")

    # Build pooled Markov
    dfs=[df for _,df in loaded]
    states, idx, P, mu = build_markov_pooled(dfs, state_cols_ref)

    # Frequencies across all rows
    df_all = pd.concat(dfs, axis=0, ignore_index=True)
    N=len(df_all)
    occ = df_all.groupby(state_cols_ref).size()
    buy_keys = sorted(list(set(occ.index)))
    buy_occ  = {s: int(occ.get(s,0)) for s in buy_keys}
    buy_freq = {s: (buy_occ[s]/N) for s in buy_keys}
    # All sell keys seen
    sell_keys_unique = sorted(list(set([tuple(getattr(r, c) for c in sell_cols_ref)
                                        for r in df_all.itertuples(index=False)])))

    # Absorbing cache for exits
    absorbing_cache={}
    def get_uV(sk: tuple):
        targs = sell_targets_ids(states, idx, sk, args.sell_include_vol_dim,
                                 sell_cols_ref, state_cols_ref, vol_col_ref)
        if not targs: return None
        key=tuple(sorted(targs))
        if key not in absorbing_cache:
            absorbing_cache[key]=absorbing_solution(P, mu, targs)
        return absorbing_cache[key]

    # ----- pooled backtests: aggregate returns across all files -----
    # Precompute masks per file to avoid recomputation
    per_file_masks = []
    for _, df in loaded:
        masks_buy = {bk: mask_eq_all(df, state_cols_ref, bk) for bk in buy_keys}
        masks_sell = {sk: mask_eq_all(df, sell_cols_ref, sk) for sk in sell_keys_unique}
        per_file_masks.append((df, masks_buy, masks_sell))

    def pooled_returns_for_pair(bk, sk, side):
        all_rets=[]
        for (df, mb, ms) in per_file_masks:
            closes=df["Close"].values
            rts = simulate_returns(closes, mb[bk], ms[sk], side=side, bps=args.transaction_cost_bps)
            if rts: all_rets.extend(rts)
        return all_rets

    # ----- build pooled rows (LONG & SHORT) -----
    rows=[]
    for bk in buy_keys:
        b_idx = idx[bk]
        for sk in sell_keys_unique:
            uv = get_uV(sk)
            if uv is None: 
                continue
            u, V = uv
            u_b = float(u[b_idx]); V_b = float(V[b_idx])

            # LONG
            rets_long = pooled_returns_for_pair(bk, sk, side=+1)
            btL = summarize_returns(rets_long)
            E_long = float(np.exp(V_b) - 1.0)
            comp_long = E_long * u_b * buy_freq[bk]
            rowL={"Side":"LONG",
                  "BuyFreq": round(buy_freq[bk], 6),
                  "BuyOccurrenceCount": buy_occ[bk],
                  "Markov_u_hit": round(u_b,6),
                  "Markov_V_log": round(V_b,6),
                  "Markov_Eret_until_exit": round(E_long,6),
                  "MarkovComposite": round(comp_long,8),
                  "BT_Trades": btL["n"],
                  "BT_WinRate": round(btL["win"],6),
                  "BT_AvgTradeRet": round(btL["avg"],8),
                  "BT_TotalRet_Comp": round(btL["total"],8),
                  "BT_MaxDrawdown": round(btL["maxdd"],8),
                  "SpanStart": pd.Timestamp(all_min).isoformat(),
                  "SpanEnd": pd.Timestamp(all_max).isoformat(),
                  "SourceCount": len(loaded)}
            for c,v in zip([f"Buy_{c}" for c in state_cols_ref], bk): rowL[c]=v
            for c,v in zip([f"Sell_{c}" for c in sell_cols_ref], sk): rowL[c]=v
            rows.append(rowL)

            # SHORT
            rets_short = pooled_returns_for_pair(bk, sk, side=-1)
            btS = summarize_returns(rets_short)
            E_short = float(np.exp(-V_b) - 1.0)
            comp_short = E_short * u_b * buy_freq[bk]
            rowS={"Side":"SHORT",
                  "BuyFreq": round(buy_freq[bk], 6),
                  "BuyOccurrenceCount": buy_occ[bk],
                  "Markov_u_hit": round(u_b,6),
                  "Markov_V_log": round(-V_b,6),
                  "Markov_Eret_until_exit": round(E_short,6),
                  "MarkovComposite": round(comp_short,8),
                  "BT_Trades": btS["n"],
                  "BT_WinRate": round(btS["win"],6),
                  "BT_AvgTradeRet": round(btS["avg"],8),
                  "BT_TotalRet_Comp": round(btS["total"],8),
                  "BT_MaxDrawdown": round(btS["maxdd"],8),
                  "SpanStart": pd.Timestamp(all_min).isoformat(),
                  "SpanEnd": pd.Timestamp(all_max).isoformat(),
                  "SourceCount": len(loaded)}
            for c,v in zip([f"Short_from_{c}" for c in state_cols_ref], bk): rowS[c]=v
            for c,v in zip([f"Cover_at_{c}" for c in sell_cols_ref], sk): rowS[c]=v
            rows.append(rowS)

    if not rows:
        print("No rows produced — check inputs.", file=sys.stderr); sys.exit(2)

    # Sort and save one combined CSV
    rows.sort(key=lambda d: (d["MarkovComposite"], d["Markov_u_hit"], d["Markov_V_log"]), reverse=True)
    df_out=pd.DataFrame(rows)
    out_dir=Path(args.combined_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path=out_dir/"markov_pooled_with_backtest.csv"
    df_out.to_csv(out_path, index=False)
    print(f"[OK] Wrote pooled table → {out_path}")
    # Console peek
    print(df_out.head(min(len(df_out), args.top_n)).to_string(index=False))

if __name__=="__main__":
    main()
