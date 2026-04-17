"""
data_utils.py — Market data fetching via yfinance with graceful fallback.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

try:
    import yfinance as yf
    YF_AVAILABLE = True
except ImportError:
    YF_AVAILABLE = False

# Simple in-memory cache {symbol: (price, timestamp)}
_CACHE: dict[str, tuple[float, float]] = {}
CACHE_TTL = 300  # 5 minutes


from yahoo_finance import get_price as yahoo_price
import requests
import time

ALPHA_API_KEY = "MD7ZJS2SFIGM72QX"

_CACHE = {}
CACHE_TTL = 300


def get_current_price(symbol: str):
    symbol = symbol.upper().strip()
    now = time.time()

    # Cache
    if symbol in _CACHE:
        price, ts = _CACHE[symbol]
        if now - ts < CACHE_TTL:
            return price

    # ── 1. Alpha Vantage (PRIMARY) ──
    try:
        url = "https://www.alphavantage.co/query"
        params = {
            "function": "GLOBAL_QUOTE",
            "symbol": symbol,
            "apikey": ALPHA_API_KEY,
        }

        res = requests.get(url, params=params, timeout=5)
        data = res.json()

        price = data.get("Global Quote", {}).get("05. price")
        if price:
            price = float(price)
            _CACHE[symbol] = (price, now)
            print("[Alpha] ", symbol, price)
            return price

    except Exception as e:
        print("[Alpha FAIL]", e)

    # ── 2. Yahoo system (your existing powerhouse) ──
    try:
        price, source = yahoo_price(symbol)
        if price > 0:
            _CACHE[symbol] = (price, now)
            return price
    except Exception as e:
        print("[Yahoo FAIL]", e)

    return None


def sync_portfolio_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Update `current_price` column for every ticker via yfinance.
    Falls back to existing price if fetch fails.
    Returns updated DataFrame with `price_synced` flag.
    """
    df = df.copy()
    df["price_synced"] = False

    for idx, row in df.iterrows():
        symbol = str(row.get("ticker", ""))
        price  = get_current_price(symbol)
        if price is not None and price > 0:
            df.at[idx, "current_price"] = round(price, 2)
            df.at[idx, "price_synced"] = True

    # Recompute derived columns
    df["gain_loss"]     = (df["current_price"] - df["buy_price"]) * df["quantity"]
    df["gain_loss_pct"] = (df["current_price"] - df["buy_price"]) / df["buy_price"].replace(0, np.nan) * 100
    return df
