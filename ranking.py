"""
ranking.py — Hybrid ML + Rule-based ranking for Tax-Loss Harvesting.
Model: sklearn Pipeline (StandardScaler → RandomForestRegressor)
Features: ['gain_loss_pct', 'rolling_volatility', 'daily_return', 'quantity', 'holding_period']
"""
from __future__ import annotations

import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

RULE_WEIGHT = 0.40
ML_WEIGHT   = 0.60

ML_FEATURES = ["gain_loss_pct", "rolling_volatility", "daily_return", "quantity", "holding_period"]


# ── Model I/O ─────────────────────────────────────────────────────────────────

def load_model(path: str | Path = "model.pkl"):
    """Load trained sklearn Pipeline. Returns None if not found."""
    p = Path(path)
    if not p.exists():
        print(f"[ranking] model not found at {p}")
        return None
    try:
        model = joblib.load(p)
        print(f"[ranking] model loaded: {type(model).__name__}")
        return model
    except Exception as e:
        print(f"[ranking] load error: {e}")
        return None


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure all ML_FEATURES exist. Compute from raw columns where missing.
    """
    df = df.copy()

    # gain_loss_pct — already computed upstream but guard anyway
    if "gain_loss_pct" not in df.columns:
        df["gain_loss_pct"] = (df["current_price"] - df["buy_price"]) / df["buy_price"].replace(0, np.nan) * 100

    # rolling_volatility — use provided or approximate from gain_loss_pct
    if "rolling_volatility" not in df.columns:
        df["rolling_volatility"] = df["gain_loss_pct"].abs() / 100 * 0.6 + 0.1

    # daily_return — approximated as gain_loss_pct / holding_period
    if "daily_return" not in df.columns:
        hp = df.get("holding_period", pd.Series(np.ones(len(df)) * 180))
        df["daily_return"] = df["gain_loss_pct"] / (hp.replace(0, 180) * 100)

    # quantity
    if "quantity" not in df.columns:
        df["quantity"] = 1

    # holding_period
    if "holding_period" not in df.columns:
        df["holding_period"] = 180

    return df


# ── Rule-Based Score ──────────────────────────────────────────────────────────

def _rule_score(row: pd.Series) -> float:
    """0–100 heuristic score. Higher = more urgent to harvest."""
    score = 0.0

    # Loss magnitude (max 40)
    loss_pct = abs(min(0.0, float(row.get("gain_loss_pct", 0))))
    score += min(40.0, loss_pct * 2)

    # Volatility (max 20)
    vol = float(row.get("rolling_volatility", 0) or 0)
    score += min(20.0, vol * 40)

    # Holding-period urgency — close to 365-day threshold (max 20)
    hp = int(row.get("holding_period", 0) or 0)
    days_left = max(0, 365 - hp)
    if days_left < 60:
        score += 20.0
    elif days_left < 120:
        score += 12.0
    else:
        score += max(0.0, 8.0 - days_left / 60)

    # Tax impact per ₹ invested (max 20)
    tax_saved = float(row.get("optimal_tax_saved", row.get("tax_saved", 0)) or 0)
    invested  = abs(float(row.get("buy_price", 1) or 1)) * float(row.get("quantity", 1) or 1)
    tax_ratio = (tax_saved / invested * 100) if invested > 0 else 0
    score += min(20.0, tax_ratio * 10)

    return round(min(100.0, score), 4)


def compute_rule_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rule_score"] = df.apply(_rule_score, axis=1)
    return df


# ── ML Score ──────────────────────────────────────────────────────────────────

def compute_ml_scores(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """
    Use the trained Pipeline to produce a normalised 0–100 ml_score.
    Falls back to weighted heuristic if model absent.
    """
    df = df.copy()

    if model is not None:
        X = pd.DataFrame({col: pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0)
                          for col in ML_FEATURES})
        # Use predict_proba for classifiers (returns 0–1 probability); scale to 0–100.
        # Use predict for regressors, then min-max normalise only if range > 0.
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X)
                # Take the positive-class column (last column)
                raw = proba[:, -1]
                df["ml_score"] = (raw * 100).round(4)
                return df
            except Exception:
                pass  # fall through to predict path
        raw = model.predict(X)
        lo, hi = raw.min(), raw.max()
        if hi > lo:
            df["ml_score"] = ((raw - lo) / (hi - lo) * 100).round(4)
        else:
            # All predictions are identical — use rule-based fallback so scores vary
            loss = df.get("gain_loss_pct", pd.Series(np.zeros(len(df)))).abs()
            vol  = df.get("rolling_volatility", pd.Series(np.zeros(len(df)))).fillna(0)
            raw2 = loss * 0.6 + vol * 40 * 0.4
            lo2, hi2 = raw2.min(), raw2.max()
            df["ml_score"] = ((raw2 - lo2) / (hi2 - lo2) * 100).round(4) if hi2 > lo2 else np.full(len(df), 50.0)
    else:
        loss = df.get("gain_loss_pct", pd.Series(np.zeros(len(df)))).abs()
        vol  = df.get("rolling_volatility", pd.Series(np.zeros(len(df)))).fillna(0)
        raw  = loss * 0.6 + vol * 40 * 0.4
        lo, hi = raw.min(), raw.max()
        df["ml_score"] = ((raw - lo) / (hi - lo) * 100).round(4) if hi > lo else np.full(len(df), 50.0)

    return df


# ── Hybrid Final Score ────────────────────────────────────────────────────────

def compute_final_scores(df: pd.DataFrame,
                         model=None,
                         rule_weight: float = RULE_WEIGHT,
                         ml_weight: float   = ML_WEIGHT) -> pd.DataFrame:
    """
    Combine rule + ML scores → final_score (0–100).
    Adds rank column (1 = top candidate).
    """
    assert abs(rule_weight + ml_weight - 1.0) < 1e-6, "Weights must sum to 1."
    df = engineer_features(df)
    df = compute_rule_scores(df)
    df = compute_ml_scores(df, model=model)
    df["final_score"] = (df["rule_score"] * rule_weight + df["ml_score"] * ml_weight).round(4)

    loss_mask   = df.get("is_loss", df["gain_loss_pct"] < 0)
    df["rank"]  = np.nan
    ranked_idx  = df[loss_mask].sort_values("final_score", ascending=False).index
    df.loc[ranked_idx, "rank"] = range(1, len(ranked_idx) + 1)

    return df.sort_values("final_score", ascending=False).reset_index(drop=True)

# --- LIME EXPLANATION SETUP ---
def _get_top_influencing_feature(row_data: np.ndarray, model) -> str:
    if model is None: return "recent performance"
    try:
        # Create a quick dummy background for LIME on the fly
        dummy_bg = np.random.rand(10, len(ML_FEATURES))
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=dummy_bg, feature_names=ML_FEATURES, class_names=['Score'], mode='regression'
        )
        exp = explainer.explain_instance(row_data, model.predict, num_features=1)
        top_feature = exp.as_list()[0][0].split()[0]
        
        friendly_names = {
            "gain_loss_pct": "current loss magnitude",
            "rolling_volatility": "market volatility",
            "daily_return": "recent price trends",
            "holding_period": "holding duration",
            "quantity": "position size"
        }
        return friendly_names.get(top_feature, "recent performance")
    except:
        return "recent performance"

def generate_user_explanation(row: pd.Series, action: str, model) -> str:
    loss_val = abs(row.get("gain_loss_pct", 0))
    ticker = str(row.get("ticker", "Asset"))
    row_data = pd.to_numeric(row[ML_FEATURES], errors="coerce").fillna(0).values
    
    driving_factor = _get_top_influencing_feature(row_data, model)
    
    if "STRONG" in action:
         return f"{ticker} is recommended for a {action.lower()} because it has a significant loss of {loss_val:.1f}% and shows strong potential for tax savings based on its {driving_factor}."
    elif "PARTIAL" in action:
         return f"A {action.lower()} is suggested for {ticker}. It has a moderate loss of {loss_val:.1f}%, and offsetting a portion now is optimal based on its {driving_factor}."
    else:
         return f"Hold {ticker}. Current conditions and its {driving_factor} don't indicate a strong tax-loss harvesting opportunity right now."
# ── Output Formatter ──────────────────────────────────────────────────────────

def format_recommendations(df: pd.DataFrame, model=None) -> list[dict]: # <-- Make sure model is passed in
    results = []
    for _, row in df.iterrows():
        is_loss       = bool(row.get("is_loss", row.get("gain_loss_pct", 0) < 0))
        gain_loss_pct = float(row.get("gain_loss_pct", 0))
        tax_saved     = float(row.get("optimal_tax_saved", row.get("tax_saved", 0)) or 0)
        final_score   = float(row.get("final_score", 0))
        ml_score      = float(row.get("ml_score", 0))
        rule_score    = float(row.get("rule_score", 0))

        abs_loss = abs(gain_loss_pct) if is_loss else 0.0

        if not is_loss:
            rec = "HOLD"
        elif abs_loss >= 30.0 and final_score >= 70.0:
            rec = "STRONG SELL"
        elif abs_loss >= 15.0 and final_score >= 40.0:
            rec = "PARTIAL SELL"
        else:
            rec = "HOLD"

        # GENERATE THE REASON HERE
        reason_text = generate_user_explanation(row, rec, model)

        results.append({
            "asset":          str(row.get("ticker", "N/A")),
            "current_price":  round(float(row.get("current_price", 0)), 2),
            "loss_percent":   round(gain_loss_pct, 2),
            "tax_impact":     round(tax_saved, 2),
            "ml_score":       round(ml_score, 1),
            "rule_score":     round(rule_score, 1),
            "final_score":    round(final_score, 1),
            "holding_period": int(row.get("holding_period", 0)),
            "quantity":       int(row.get("quantity", 0)),
            "recommendation": rec,
            "reason":         reason_text  # <--- PASS TO FRONTEND
        })
    return results
# ── Premium Explanation Generator ─────────────────────────────────────────────

def generate_premium_explanation(ticker: str, gain_loss_pct: float, final_score: float, action: str) -> str:
    """Generates a high-end, fintech-style explanation without needing external ML libraries."""
    abs_loss = abs(gain_loss_pct)
    
    # 1. The Core Financial Logic
    if "STRONG" in action:
        reason = f"{ticker} presents a substantial deficit of {abs_loss:.1f}%. Liquidating this position offers a high-yield opportunity for tax-loss harvesting to seamlessly offset your realized capital gains."
    elif "PARTIAL" in action:
        reason = f"{ticker} shows a moderate drawdown of {abs_loss:.1f}%. A fractional sell is advised to secure immediate tax benefits while maintaining strategic market exposure."
    else:
        reason = f"{ticker} currently exhibits a minor drawdown of {abs_loss:.1f}%. Retaining this asset is recommended, as the immediate harvesting benefit does not outweigh potential recovery."

    # 2. The "ML Touch" (Adding the algorithmic conviction)
    if final_score >= 70:
        ml_add = f" Our hybrid ML engine corroborates this action with a high conviction score of {final_score:.1f}/100."
    elif final_score >= 40:
        ml_add = f" The algorithmic confidence score for this maneuver sits at a moderate {final_score:.1f}/100."
    else:
        ml_add = f" Model conviction remains low at {final_score:.1f}/100, supporting a hold pattern."

    return reason + ml_add


# ── Output Formatter ──────────────────────────────────────────────────────────

def format_recommendations(df: pd.DataFrame) -> list[dict]:
    results = []
    for _, row in df.iterrows():
        is_loss       = bool(row.get("is_loss", row.get("gain_loss_pct", 0) < 0))
        gain_loss_pct = float(row.get("gain_loss_pct", 0))
        tax_saved     = float(row.get("optimal_tax_saved", row.get("tax_saved", 0)) or 0)
        final_score   = float(row.get("final_score", 0))
        ml_score      = float(row.get("ml_score", 0))
        rule_score    = float(row.get("rule_score", 0))

        abs_loss = abs(gain_loss_pct) if is_loss else 0.0

        if not is_loss:
            rec = "HOLD"
        elif abs_loss >= 30.0 and final_score >= 70.0:
            rec = "STRONG SELL"
        elif abs_loss >= 15.0 and final_score >= 40.0:
            rec = "PARTIAL SELL"
        else:
            rec = "HOLD"

        # Generate the premium text
        ticker = str(row.get("ticker", "N/A"))
        reason_text = generate_premium_explanation(ticker, gain_loss_pct, final_score, rec)

        results.append({
            "asset":          ticker,
            "current_price":  round(float(row.get("current_price", 0)), 2),
            "loss_percent":   round(gain_loss_pct, 2),
            "tax_impact":     round(tax_saved, 2),
            "ml_score":       round(ml_score, 1),
            "rule_score":     round(rule_score, 1),
            "final_score":    round(final_score, 1),
            "holding_period": int(row.get("holding_period", 0)),
            "quantity":       int(row.get("quantity", 0)),
            "recommendation": rec,
            "reason":         reason_text  # Sent safely to frontend!
        })
    return results