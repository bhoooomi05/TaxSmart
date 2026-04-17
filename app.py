"""
app.py
Tax-Loss Harvesting Optimization System – Flask Backend
Serves REST API endpoints consumed by the frontend dashboard.
"""

from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS

from tax_logic import (
    detect_losses,
    tax_summary,
    simulate_scenario,
    optimise_partial_sells,
    build_tax_records,
)
from ranking import compute_final_scores, format_recommendations, load_model
from data_utils import get_current_price
# ─────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

MODEL = load_model("model.pkl")
PORTFOLIO_PATH = Path("data/portfolio_snapshot.csv")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _load_portfolio() -> pd.DataFrame:
    """Load portfolio strictly from CSV with real-time updates."""

    if PORTFOLIO_PATH.exists():
        df = pd.read_csv(PORTFOLIO_PATH)

        # ✅ LIMIT TO 200 (competition rule)
        df = df.head(200)

        df["current_price"] = df["current_price"].astype(float)

        # ✅ REAL-TIME PRICE UPDATE
        for idx, row in df.iterrows():
            symbol = str(row["ticker"])
            live_price = get_current_price(symbol)

            if live_price:
                df.at[idx, "current_price"] = live_price

    else:
        # ❌ NO DEMO DATA
        return pd.DataFrame()

    # ✅ Ensure required columns exist
    if "gain_loss" not in df.columns:
        df["gain_loss"] = (df["current_price"] - df["buy_price"]) * df["quantity"]

    if "gain_loss_pct" not in df.columns:
        df["gain_loss_pct"] = (
            (df["current_price"] - df["buy_price"]) / df["buy_price"] * 100
        )

    if "holding_period" not in df.columns:
        df["holding_period"] = 180

    if "rolling_volatility" not in df.columns:
        df["rolling_volatility"] = 0.25

    if "daily_return" not in df.columns:
        df["daily_return"] = df["gain_loss_pct"] / 100

    return df


def _generate_demo_portfolio(n: int = 30) -> pd.DataFrame:
    """Return a synthetic portfolio for demo / testing."""
    rng = np.random.default_rng()
    tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",
        "META", "NVDA", "JPM", "V", "WMT",
        "RELIANCE", "TCS", "INFY", "HDFC", "WIPRO",
        "BAJFINANCE", "ICICIBANK", "HCLTECH", "SBIN", "TATAMOTORS",
        "NIFTY50", "SENSEX", "GOLD", "OIL", "SILVER",
        "ADANIPORTS", "COALINDIA", "ONGC", "NTPC", "POWERGRID",
    ][:n]

    buy_prices = rng.uniform(100, 2000, n)
    change = rng.uniform(0.55, 1.45, n)
    current_prices = buy_prices * change
    quantities = rng.integers(10, 500, n)

    return pd.DataFrame({
        "ticker": tickers,
        "buy_price": buy_prices.round(2),
        "current_price": current_prices.round(2),
        "quantity": quantities,
        "holding_period": rng.integers(30, 700, n),
        "rolling_volatility": rng.uniform(0.08, 0.75, n).round(4),
        "daily_return": ((change - 1) / rng.integers(100, 600, n)).round(6),
    })


def _safe_float(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    return float(val)


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def serve_landing():
    """Serve the landing page."""
    return render_template("landing.html")


@app.route("/dashboard", methods=["GET"])
def serve_frontend():
    """Serve the main dashboard UI."""
    return render_template("index.html")


@app.route("/api/portfolio", methods=["GET"])
def get_portfolio():
    """Return full portfolio with loss flags and partial-sell analysis."""
    df = _load_portfolio()
    df = detect_losses(df)
    df = optimise_partial_sells(df)

    records = []
    for _, row in df.iterrows():
        records.append({
            "ticker": str(row["ticker"]),
            "buy_price": _safe_float(row.get("buy_price")),
            "current_price": _safe_float(row.get("current_price")),
            "quantity": _safe_float(row.get("quantity")),
            "holding_period": int(row.get("holding_period", 0)),
            "gain_loss": _safe_float(row.get("gain_loss")),
            "gain_loss_pct": round(_safe_float(row.get("gain_loss_pct")), 2),
            "is_loss": bool(row.get("is_loss", False)),
            "rolling_volatility": round(_safe_float(row.get("rolling_volatility")), 4),
        })

    return jsonify({"portfolio": records, "count": len(records)})


@app.route("/api/tax-summary", methods=["GET"])
def get_tax_summary():
    """Return tax before/after harvesting summary."""
    df = _load_portfolio()
    df = detect_losses(df)
    summary = tax_summary(df)
    return jsonify(summary)


@app.route("/api/simulate", methods=["POST"])
def simulate():
    """
    Body: { "tickers": ["AAPL", "TSLA", ...] }
    Returns tax simulation for selected tickers.
    """
    body = request.get_json(force=True)
    selected = body.get("tickers", [])
    if not selected:
        return jsonify({"error": "No tickers provided"}), 400

    df = _load_portfolio()
    df = detect_losses(df)
    result = simulate_scenario(df, selected)
    return jsonify(result)

@app.route("/api/recommendations", methods=["GET", "POST"])
def get_recommendations():
    """Return hybrid-ranked recommendations with user-defined constraints."""
    # 1. Safely parse JSON body
    try:
        body = request.get_json(silent=True) or {}
    except Exception:
        body = {}
    
    # 2. Safely extract and cast constraints
    try:
        val = body.get("min_loss", 0)
        # Handle empty strings from the frontend input
        min_loss_threshold = float(val) if val != "" else 0.0
    except (ValueError, TypeError):
        min_loss_threshold = 0.0

    limit = int(body.get("max_limit", 20))
    
    # 3. Load and prepare data
    df = _load_portfolio()
    df = detect_losses(df)
    
    # 4. Apply manual restriction based on your input
    if min_loss_threshold > 0:
        df = df[df["gain_loss_pct"].abs() >= min_loss_threshold]

    # CRITICAL FIX: If no assets meet the criteria, return early!
    # This prevents the ML pipeline from crashing on an empty dataframe.
    if df.empty:
        return jsonify({
            "recommendations": [], 
            "total": 0,
            "applied_constraint": f"Min Loss: {min_loss_threshold}%"
        })

    # 5. Proceed with ML pipeline safely
    df = optimise_partial_sells(df)
    ranked = compute_final_scores(df, model=MODEL)
    
    # Standard loss filter
    ranked = ranked[ranked["is_loss"]]

    recs = format_recommendations(ranked.head(limit))
    return jsonify({
        "recommendations": recs, 
        "total": len(recs),
        "applied_constraint": f"Min Loss: {min_loss_threshold}%"
    })



@app.route("/api/partial-sell/<ticker>", methods=["GET"])
def partial_sell(ticker: str):
    """Return 25/50/100% sell analysis for a specific ticker."""
    df = _load_portfolio()
    df = detect_losses(df)
    df = optimise_partial_sells(df)

    row = df[df["ticker"].str.upper() == ticker.upper()]
    if row.empty:
        return jsonify({"error": f"Ticker {ticker} not found"}), 404

    r = row.iloc[0]
    return jsonify({
        "ticker": ticker.upper(),
        "gain_loss_pct": round(_safe_float(r.get("gain_loss_pct")), 2),
        "sell_25pct_tax_saved": _safe_float(r.get("sell_25pct_tax_saved")),
        "sell_50pct_tax_saved": _safe_float(r.get("sell_50pct_tax_saved")),
        "sell_100pct_tax_saved": _safe_float(r.get("sell_100pct_tax_saved")),
        "optimal_fraction": _safe_float(r.get("optimal_fraction")),
        "optimal_tax_saved": _safe_float(r.get("optimal_tax_saved")),
    })


@app.route("/api/loss-assets", methods=["GET"])
def loss_assets():
    """Return only loss-making assets sorted by loss %."""
    df = _load_portfolio()
    df = detect_losses(df)
    losses = df[df["is_loss"]].sort_values("gain_loss_pct").copy()

    results = []
    for _, row in losses.iterrows():
        results.append({
            "ticker": str(row["ticker"]),
            "gain_loss_pct": round(_safe_float(row.get("gain_loss_pct")), 2),
            "gain_loss": round(_safe_float(row.get("gain_loss")), 2),
            "current_price": _safe_float(row.get("current_price")),
            "quantity": _safe_float(row.get("quantity")),
            "rolling_volatility": round(_safe_float(row.get("rolling_volatility")), 4),
        })
    return jsonify({"loss_assets": results, "count": len(results)})


def predict_score(pipeline, data):
    import pandas as pd
    df = pd.DataFrame([data])
    if hasattr(pipeline, "predict_proba"):
        return float(pipeline.predict_proba(df)[0][1] * 100)
    else:
        raw = float(pipeline.predict(df)[0])
        # Normalise: if model was trained on 0-100 range already, return as-is;
        # if it returns a small float (e.g. 0–1), scale up.
        return raw if raw > 1.0 else raw * 100


@app.route("/predict-score", methods=["POST"])
def predict_score_endpoint():
    """Accept asset features and return ML score (0–100)."""
    body = request.get_json(force=True) or {}
    required = ["gain_loss_pct", "rolling_volatility", "daily_return", "quantity", "holding_period"]
    data = {}
    for key in required:
        try:
            data[key] = float(body.get(key, 0))
        except (ValueError, TypeError):
            data[key] = 0.0

    if MODEL is None:
        # Fallback heuristic when model.pkl is absent
        score = min(100.0, abs(data["gain_loss_pct"]) * 2 + data["rolling_volatility"] * 40)
    else:
        score = predict_score(MODEL, data)

    return jsonify({"score": round(score, 2)})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": MODEL is not None,
        "portfolio_source": "csv" if PORTFOLIO_PATH.exists() else "demo",
    })


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("Starting Tax-Loss Harvesting API on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)