"""
yahoo_finance.py
----------------
Real-time stock price fetcher.
- Indian stocks (NSE): uses nsepython   -> TCS, RELIANCE, HDFCBANK
- US stocks:           uses Finnhub API -> AAPL, TSLA, MSFT
                       fallback: yfinance

Install:
    pip install nsepython yfinance requests

Get free Finnhub key: https://finnhub.io (30 seconds signup)
Replace FINNHUB_API_KEY below with your own key.
"""

import time
import threading
import requests

# -------------------------------------------------
# CONFIG
# -------------------------------------------------

CACHE_TTL_SECONDS    = 300
MAX_REQUESTS_PER_SEC = 5


FINNHUB_API_KEY = "d7ek40hr01qi33g6j3b0d7ek40hr01qi33g6j3bg"
FINNHUB_URL     = "https://finnhub.io/api/v1/quote"

KNOWN_US_SYMBOLS = {
    "AAPL","MSFT","GOOGL","GOOG","AMZN","TSLA","META","NVDA","NFLX",
    "AMD","INTC","ORCL","IBM","CSCO","QCOM","ADBE","CRM","PYPL",
    "JPM","BAC","GS","MS","V","MA","WMT","COST","HD","MCD","KO",
    "PEP","JNJ","PFE","MRK","ABBV","UNH","XOM","CVX","BP","GE","BA",
    "DIS","UBER","LYFT","SPOT","SNAP","PINS","SENSEX", "NIFTY50", "GOLD", "SILVER", "OIL","RBLX"
}

# -------------------------------------------------
# CACHE
# -------------------------------------------------

_cache      = {}
_cache_lock = threading.Lock()

def _get_cached(symbol):
    with _cache_lock:
        entry = _cache.get(symbol)
        if entry and (time.time() - entry["ts"]) < CACHE_TTL_SECONDS:
            return entry["price"]
    return None

def _set_cache(symbol, price):
    with _cache_lock:
        _cache[symbol] = {"price": price, "ts": time.time()}

# -------------------------------------------------
# RATE LIMITER
# -------------------------------------------------

_rate_lock     = threading.Lock()
_request_times = []

def _rate_limit():
    global _request_times
    with _rate_lock:
        now = time.time()
        _request_times = [t for t in _request_times if now - t < 1.0]
        if len(_request_times) >= MAX_REQUESTS_PER_SEC:
            sleep_time = 1.0 - (now - _request_times[0])
            if sleep_time > 0:
                time.sleep(sleep_time)
        _request_times.append(time.time())

# -------------------------------------------------
# FETCH: INDIAN stocks via nsepython
# -------------------------------------------------

def _fetch_nse(symbol):
    try:
        from nsepython import nse_eq
        data  = nse_eq(symbol)
        price = float(data["priceInfo"]["lastPrice"])
        if price > 0:
            print("[NSE] " + symbol + ": " + str(price))
            return round(price, 2)
    except Exception as e:
        print("[NSE] Error for " + symbol + ": " + str(e))
    return 0.0

# -------------------------------------------------
# FETCH: US stocks via Finnhub (primary)
# -------------------------------------------------

def _fetch_finnhub(symbol):
    try:
        r = requests.get(
            FINNHUB_URL,
            params={"symbol": symbol, "token": FINNHUB_API_KEY},
            timeout=8
        )
        if r.status_code == 200:
            price = float(r.json().get("c", 0))
            if price > 0:
                print("[Finnhub] " + symbol + ": " + str(price))
                return round(price, 2)
    except Exception as e:
        print("[Finnhub] Error for " + symbol + ": " + str(e))
    return 0.0

# -------------------------------------------------
# FETCH: US stocks via yfinance (fallback)
# -------------------------------------------------

def _fetch_yf(symbol):
    try:
        import yfinance as yf
        t = yf.Ticker(symbol)
        # Try fast_info first (much more reliable)
        try:
            price = round(float(t.fast_info['last_price']), 2)
            if price > 0:
                print("[YF] " + symbol + ": " + str(price))
                return price
        except:
            pass
            
        # Fallback to history if fast_info fails
        hist = t.history(period="1d")
        if not hist.empty:
            price = round(float(hist["Close"].iloc[-1]), 2)
            if price > 0:
                print("[YF] " + symbol + ": " + str(price))
                return price
    except Exception as e:
        print("[YF] Error for " + symbol + ": " + str(e))
    return 0.0

def _fetch_yf_nse(symbol):
    try:
        import yfinance as yf
        t = yf.Ticker(symbol + ".NS")
        # Try fast_info first (much more reliable)
        try:
            price = round(float(t.fast_info['last_price']), 2)
            if price > 0:
                print("[YF-NSE] " + symbol + ": " + str(price))
                return price
        except:
            pass

        # Fallback to history if fast_info fails
        hist = t.history(period="1d")
        if not hist.empty:
            price = round(float(hist["Close"].iloc[-1]), 2)
            if price > 0:
                print("[YF-NSE] " + symbol + ": " + str(price))
                return price
    except Exception as e:
        print("[YF-NSE] Error for " + symbol + ": " + str(e))
    return 0.0
# -------------------------------------------------
# SMART ROUTER
# -------------------------------------------------

def _fetch_price(symbol):
    _rate_limit()

    # Special symbols (indices, commodities)
    YF_SPECIAL = {
        "SENSEX":  "^BSESN",
        "NIFTY50": "^NSEI",
        "GOLD":    "GC=F",
        "SILVER":  "SI=F",
        "OIL":     "CL=F",
    }

    # 1. Handle indices/commodities first
    if symbol in YF_SPECIAL:
        price = _fetch_yf(YF_SPECIAL[symbol])
        if price > 0:
            return price, "YF/Index"
        return 0.0, "error"

    # 2. US Stocks → Finnhub → fallback yfinance
    if symbol in KNOWN_US_SYMBOLS:
        price = _fetch_finnhub(symbol)
        if price > 0:
            return price, "US/Finnhub"

        price = _fetch_yf(symbol)
        if price > 0:
            return price, "US/YFinance"

        return 0.0, "error"

    # 3. Indian Stocks → NSE → fallback yfinance
    price = _fetch_nse(symbol)
    if price > 0:
        return price, "NSE"

    price = _fetch_yf_nse(symbol)
    if price > 0:
        return price, "NSE/YFinance"

    return 0.0, "error"

# -------------------------------------------------
# PUBLIC API
# -------------------------------------------------

def get_price(symbol):
    """
    Get real-time price for a single symbol.
    Indian: TCS, RELIANCE, HDFCBANK, INFY, WIPRO ...
    US:     AAPL, TSLA, MSFT, GOOGL, NVDA ...

    Returns: (price: float, source: str)
    """
    symbol = symbol.upper().strip()
    cached = _get_cached(symbol)
    if cached:
        return cached, "cache"
    price, source = _fetch_price(symbol)
    if price > 0:
        _set_cache(symbol, price)
        return price, source
    return 0.0, "error"


def get_multiple_prices(symbols):
    """
    Get prices for a list of symbols (Indian + US mixed).

    Returns:
        {
            "TCS":  {"price": 2470.7, "source": "NSE"},
            "AAPL": {"price": 210.50, "source": "US/Finnhub"},
        }
    """
    symbols  = [s.upper().strip() for s in symbols]
    results  = {}
    to_fetch = []

    for symbol in symbols:
        cached = _get_cached(symbol)
        if cached:
            results[symbol] = {"price": cached, "source": "cache"}
        else:
            to_fetch.append(symbol)

    for symbol in to_fetch:
        price, source = get_price(symbol)
        results[symbol] = {"price": price, "source": source}

    return results


def get_cache_stats():
    with _cache_lock:
        now   = time.time()
        total = len(_cache)
        fresh = sum(1 for v in _cache.values() if now - v["ts"] < CACHE_TTL_SECONDS)
    return {
        "total_cached":  total,
        "fresh_entries": fresh,
        "stale_entries": total - fresh,
        "ttl_seconds":   CACHE_TTL_SECONDS,
    }


def clear_cache():
    with _cache_lock:
        _cache.clear()
    print("[Cache] Cleared.")


if __name__ == "__main__":
    print("=" * 55)
    print("  Stock Price Fetcher - Indian NSE + US")
    print("=" * 55)

    print("\n[Indian NSE]")
    for sym in ["TCS", "RELIANCE", "HDFCBANK", "INFY"]:
        price, source = get_price(sym)
        print("  " + sym.ljust(12) + str(price).rjust(10) + "  [" + source + "]")

    print("\n[US Stocks]")
    for sym in ["AAPL", "TSLA", "MSFT", "NVDA"]:
        price, source = get_price(sym)
        print("  " + sym.ljust(12) + str(price).rjust(10) + "  [" + source + "]")

    print("\n[Mixed batch]")
    result = get_multiple_prices(["TCS", "AAPL", "RELIANCE", "TSLA"])
    for sym, d in result.items():
        print("  " + sym.ljust(12) + str(d["price"]).rjust(10) + "  [" + d["source"] + "]")

    print("\n[Cache stats]")
    for k, v in get_cache_stats().items():
        print("  " + str(k) + ": " + str(v))