#!/usr/bin/env python3
# AR(1)–ARCH(1) forecast with per-stock parameter estimation (no external libs)
import math
import os
import numpy as np
import pandas as pd

# ========= USER SETTINGS =========
CSV_FILE   = "AAPL_1d_1y.csv"   # put your file name here
DATE_COL   = "Time"            # change if your date col differs
PRICE_COL  = "Close"           # which column to use for price
YEARS      = 5                 # how many years of most-recent data to use
MODE       = "fixed"        # "estimate" (per-stock) or "fixed"
# If MODE == "fixed", we’ll use these:
MU_FIXED   = 0.0
PHI_FIXED  = 0.20
OMEGA_FIXED= 1e-4
ALPHA_FIXED= 0.70
BAND_SIGMA = 1.0               # 1.0 ≈ 68%, 1.96 ≈ 95%
# =================================
 
def compute_log_returns(close: pd.Series) -> pd.Series:
    r = np.log(close / close.shift(1)).dropna()
    r.name = "log_return"
    return r

def filter_last_years(df: pd.DataFrame, date_col: str, years: float) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    if years and years > 0:
        last_dt = df[date_col].iloc[-1]
        cutoff  = last_dt - pd.DateOffset(years=float(years))
        df = df[df[date_col] > cutoff]
    return df

def fit_ar1_ols(r: pd.Series):
    """
    Fit r_t = mu + phi * r_{t-1} + eps_t via OLS.
    Returns (mu_hat, phi_hat), residual series eps aligned to r_t indices with lag available.
    """
    r_lag = r.shift(1).dropna()
    y = r.loc[r_lag.index].values
    X = np.column_stack([np.ones(len(r_lag)), r_lag.values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    mu_hat, phi_hat = float(beta[0]), float(beta[1])
    eps = y - (mu_hat + phi_hat * r_lag.values)
    # eps aligns with indices r_lag.index (same as y)
    eps_series = pd.Series(eps, index=r_lag.index, name="eps")
    return mu_hat, phi_hat, eps_series

def arch1_loglik(eps: np.ndarray, omega: float, alpha: float):
    """
    Gaussian log-likelihood for ARCH(1):
    sigma_t^2 = omega + alpha * eps_{t-1}^2
    We start sigma_0^2 at unconditional omega/(1-alpha) if feasible, else eps^2 mean.
    Returns total log-likelihood.
    """
    if omega <= 0 or alpha < 0 or alpha >= 1:
        return -np.inf
    n = len(eps)
    if n < 2:
        return -np.inf
    # initialize variance
    try:
        s2 = omega / (1.0 - alpha)
        if not np.isfinite(s2) or s2 <= 0:
            raise ValueError
    except Exception:
        s2 = max(1e-10, float(np.mean(eps**2)))
    sigma2 = np.empty(n)
    sigma2[0] = s2
    for t in range(1, n):
        sigma2[t] = omega + alpha * (eps[t-1]**2)
        if sigma2[t] <= 0 or not np.isfinite(sigma2[t]):
            return -np.inf
    # Gaussian log-likelihood: sum -0.5*(log(sigma2) + eps^2/sigma2)
    ll = -0.5 * np.sum(np.log(sigma2) + (eps**2)/sigma2)
    return float(ll)

def fit_arch1_mle(eps_series: pd.Series):
    """
    Coarse-to-fine bounded search to maximize ARCH(1) Gaussian log-likelihood.
    Returns (omega_hat, alpha_hat).
    """
    eps = eps_series.values
    # Coarse grid over alpha in [0, 0.98], omega on log10 grid around eps^2 scale
    e2mean = max(1e-10, float(np.mean(eps**2)))
    omega_grid = np.logspace(np.log10(e2mean*1e-4), np.log10(e2mean*10), num=25)
    alpha_grid = np.linspace(0.0, 0.98, num=25)

    best = (-np.inf, None, None)
    for a in alpha_grid:
        for w in omega_grid:
            ll = arch1_loglik(eps, w, a)
            if ll > best[0]:
                best = (ll, w, a)
    best_ll, best_w, best_a = best

    # Local refine: small neighborhoods around best
    def refine(w0, a0, steps=3):
        w = w0; a = a0; ll = arch1_loglik(eps, w, a)
        for _ in range(steps):
            # propose neighbors (bounded)
            wcand = w * np.array([0.6, 0.8, 1.0, 1.25, 1.5])
            acand = np.clip(a + np.array([-0.10, -0.05, 0.0, 0.05, 0.10]), 0.0, 0.98)
            improved = False
            for ww in wcand:
                for aa in acand:
                    llc = arch1_loglik(eps, ww, aa)
                    if llc > ll:
                        w, a, ll = ww, aa, llc
                        improved = True
            if not improved:
                break
        return w, a, ll

    w_hat, a_hat, _ = refine(best_w, best_a, steps=5)
    # Basic constraints
    w_hat = max(1e-12, float(w_hat))
    a_hat = float(np.clip(a_hat, 0.0, 0.98))
    return w_hat, a_hat

def forecast_one_step_price(last_price: float, last_return: float, mu: float, phi: float):
    r_next = mu + phi * last_return
    p_next = last_price * math.exp(r_next)
    return r_next, p_next

def forecast_one_step_var_arch1(last_eps: float, omega: float, alpha: float):
    return omega + alpha * (last_eps ** 2)

def main():
    if not os.path.exists(CSV_FILE):
        raise SystemExit(f"CSV file '{CSV_FILE}' not found in {os.getcwd()}")

    df = pd.read_csv(CSV_FILE)
    if DATE_COL not in df.columns or PRICE_COL not in df.columns:
        raise SystemExit(f"CSV must contain '{DATE_COL}' and '{PRICE_COL}' columns.")

    df = filter_last_years(df, DATE_COL, YEARS)
    close = df[PRICE_COL].astype(float)
    if len(close) < 3:
        raise SystemExit("Not enough rows after filtering (need at least 3 prices).")

    r = compute_log_returns(close)
    if len(r) < 2:
        raise SystemExit("Need at least 3 prices (2 returns).")

    last_price  = float(close.iloc[-1])   # P_t
    last_return = float(r.iloc[-1])       # r_t
    prev_return = float(r.iloc[-2])       # r_{t-1}

    if MODE == "fixed":
        mu, phi = MU_FIXED, PHI_FIXED
        omega, alpha = OMEGA_FIXED, ALPHA_FIXED
        # residual for last day
        eps_t = last_return - (mu + phi * prev_return)
    else:
        # Estimate AR(1)
        mu, phi, eps_series = fit_ar1_ols(r)
        # Estimate ARCH(1) by (grid-refined) MLE
        omega, alpha = fit_arch1_mle(eps_series)
        # residual for last day
        eps_t = float(eps_series.iloc[-1])

    # Forecast mean & price
    r_next, p_next = forecast_one_step_price(last_price, last_return, mu, phi)
    # Forecast variance via ARCH(1)
    sigma2_next = forecast_one_step_var_arch1(eps_t, omega, alpha)
    sigma_next  = math.sqrt(max(1e-18, sigma2_next))

    # Confidence band
    k = BAND_SIGMA
    r_low, r_high = r_next - k * sigma_next, r_next + k * sigma_next
    p_low, p_high = last_price * math.exp(r_low), last_price * math.exp(r_high)

    # Output
    print("=== AR(1)–ARCH(1) Forecast (per-stock estimation) ===" if MODE=="estimate" else "=== AR(1)–ARCH(1) Forecast (fixed params) ===")
    print(f"File: {CSV_FILE}")
    print(f"Date range used: {df[DATE_COL].iloc[0]} → {df[DATE_COL].iloc[-1]}")
    print(f"Rows used: prices={len(close)}, returns={len(r)}")
    print("")
    print(f"μ = {mu:.8f}   φ = {phi:.8f}")
    print(f"ω = {omega:.8f}   α = {alpha:.8f}")
    print(f"ε_t (last residual) = {eps_t:.8f}")
    print("")
    print(f"Expected next-day log-return r_(t+1): {r_next:.8f}")
    print(f"Expected next-day price     P_(t+1):  {p_next:.6f}")
    print(f"Volatility σ_(t+1) (daily):          {sigma_next:.8f}  (~{100*sigma_next:.2f}%/day)")
    print(f"{k}σ price band: [{p_low:.6f}, {p_high:.6f}]")
    print("=====================================================")

if __name__ == "__main__":
    main()
