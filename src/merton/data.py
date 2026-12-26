"""Input loading and validation layer (KMV default point & market data).

Milestone 4: Keeps all external API calls (yfinance) and balance-sheet
conventions separate from pure math (math_core.py) and solving (solver.py).
"""

from dataclasses import dataclass
from datetime import date
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FirmInputs:
    """Validated market and balance-sheet inputs with audit metadata."""

    ticker: str
    as_of_date: str
    equity_value: float
    equity_volatility: float
    short_term_debt: float
    long_term_debt: float
    default_point: float
    risk_free_rate: float
    horizon_years: float
    currency: str
    source: str


def compute_default_point(short_term_debt: float, long_term_debt: float) -> float:
    """Return the KMV default point: ST_debt + 0.5 * LT_debt.

    Raise ValueError if either input is negative or if the resulting
    default point is <= 0.
    """
    if short_term_debt < 0 or long_term_debt < 0:
        raise ValueError("Short-term and long-term debt must be non-negative.")
    else:
        default_point = short_term_debt + 0.5 * long_term_debt
        if default_point <= 0:
            raise ValueError("Default point must be strictly positive (> 0).")
        return default_point


def compute_annualized_log_vol(
    prices: pd.Series, trading_days: int = 252
) -> float:
    """Return annualized sample volatility of daily log returns.

    Parameters
    ----------
    prices : pd.Series
        Closing prices ordered chronologically (> 0).
    trading_days : int, optional
        Trading days per year for annualization (default 252).
    """
    # 1. Drop NaNs, check len(prices) >= 2 and all prices > 0.
    if prices.isnull().any():
        raise ValueError("Prices series contains NaN values.")
    if len(prices) < 3:
        raise ValueError("Prices series must contain at least three values.")
    if (prices <= 0).any():
        raise ValueError("Prices series must contain strictly positive values (> 0).")
    # 2. Compute log returns: np.log(clean / clean.shift(1)).dropna()
    log_returns = np.log(prices / prices.shift(1)).dropna()
    # 3. Sample std (ddof=1) * math.sqrt(trading_days), return as float.
    sample_std = log_returns.std(ddof=1)
    if trading_days <= 0: raise ValueError("trading_days must be positive.")
    annualized_vol = sample_std * math.sqrt(trading_days)
    return float(annualized_vol)
    


def _extract_debt_line(bs: pd.DataFrame, candidates: list[str]) -> float:
    """Pick the first matching non-null balance sheet row from the latest column."""
    if bs is None or bs.empty:
        return 0.0
    latest_col = bs.columns[0]
    for label in candidates:
        if label in bs.index:
            val = bs.loc[label, latest_col]
            if pd.notna(val):
                return float(val)
    return 0.0


def fetch_firm_inputs(
    ticker: str,
    risk_free_rate: float = 0.045,
    horizon_years: float = 1.0,
    lookback_period: str = "1y",
) -> FirmInputs:
    """Fetch live equity, volatility, and balance-sheet debt via yfinance."""
    import yfinance as yf  # local import keeps core package lightweight

    stock = yf.Ticker(ticker)
    info = stock.info or {}

    market_cap = info.get("marketCap")
    if market_cap is None or market_cap <= 0:
        raise ValueError(f"Missing valid marketCap for ticker '{ticker}'.")

    currency = str(info.get("currency", "UNKNOWN"))
    fin_currency = str(info.get("financialCurrency", currency))
    if currency != fin_currency:
        raise ValueError(
            f"Currency mismatch for '{ticker}': marketCap in {currency}, "
            f"balance sheet in {fin_currency}. Convert units before solving."
        )

    hist = stock.history(period=lookback_period, auto_adjust=True)
    if hist.empty or "Close" not in hist.columns:
        raise ValueError(f"No closing price history returned for '{ticker}'.")

    sigma_E = compute_annualized_log_vol(hist["Close"])

    bs = stock.balance_sheet
    st_debt = _extract_debt_line(
        bs,
        [
            "Current Debt",
            "Current Debt And Capital Lease Obligation",
            "Short Long Term Debt",
        ],
    )
    lt_debt = _extract_debt_line(
        bs,
        [
            "Long Term Debt",
            "Long Term Debt And Capital Lease Obligation",
        ],
    )
    default_point = compute_default_point(st_debt, lt_debt)

    return FirmInputs(
        ticker=ticker.upper(),
        as_of_date=date.today().isoformat(),
        equity_value=float(market_cap),
        equity_volatility=sigma_E,
        short_term_debt=st_debt,
        long_term_debt=lt_debt,
        default_point=default_point,
        risk_free_rate=float(risk_free_rate),
        horizon_years=float(horizon_years),
        currency=currency,
        source="yfinance",
    )
