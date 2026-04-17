"""
tax_logic.py — Tax-Loss Harvesting Optimization System
Handles loss detection, tax calculations, scenario simulation, and partial-sell optimization.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict

SHORT_TERM_TAX_RATE = 0.30
LONG_TERM_TAX_RATE  = 0.15
LONG_TERM_THRESHOLD_DAYS = 365
SELL_FRACTIONS = [0.25, 0.50, 1.00]


@dataclass
class AssetTaxRecord:
    ticker: str
    quantity: float
    buy_price: float
    current_price: float
    holding_period: int
    gain_loss: float
    gain_loss_pct: float
    is_loss: bool
    tax_rate: float
    tax_before_harvesting: float
    tax_after_harvesting: float
    tax_saved: float
    optimal_sell_fraction: float
    optimal_tax_saved: float
    recommendation: str

    def to_dict(self):
        return asdict(self)


def _applicable_tax_rate(holding_days: int) -> float:
    return LONG_TERM_TAX_RATE if holding_days >= LONG_TERM_THRESHOLD_DAYS else SHORT_TERM_TAX_RATE


def detect_losses(portfolio: pd.DataFrame, loss_threshold_pct: float = 0.0) -> pd.DataFrame:
    df = portfolio.copy()
    if "gain_loss" not in df.columns:
        df["gain_loss"] = (df["current_price"] - df["buy_price"]) * df["quantity"]
    if "gain_loss_pct" not in df.columns:
        df["gain_loss_pct"] = (df["current_price"] - df["buy_price"]) / df["buy_price"] * 100
    df["is_loss"] = df["gain_loss_pct"] < -abs(loss_threshold_pct)
    df["loss_amount"] = df["gain_loss"].clip(upper=0).abs()
    df["gain_amount"] = df["gain_loss"].clip(lower=0)
    return df


def compute_tax_before_harvesting(portfolio: pd.DataFrame) -> float:
    gains = portfolio[portfolio["gain_loss"] > 0].copy()
    if gains.empty:
        return 0.0
    gains["tax_rate"] = gains["holding_period"].apply(_applicable_tax_rate)
    return (gains["gain_loss"] * gains["tax_rate"]).sum()


def compute_tax_after_harvesting(portfolio: pd.DataFrame) -> float:
    df = detect_losses(portfolio)
    total_gains = df["gain_amount"].sum()
    total_losses = df["loss_amount"].sum()
    net_gain = max(0.0, total_gains - total_losses)
    gains_df = df[df["gain_loss"] > 0].copy()
    if gains_df.empty:
        return 0.0
    gains_df["tax_rate"] = gains_df["holding_period"].apply(_applicable_tax_rate)
    avg = (gains_df["tax_rate"] * gains_df["gain_loss"]).sum() / gains_df["gain_loss"].sum()
    return net_gain * avg


def tax_summary(portfolio: pd.DataFrame) -> dict:
    before = compute_tax_before_harvesting(portfolio)
    after  = compute_tax_after_harvesting(portfolio)
    saved  = before - after
    return {
        "total_gains":            round(float(portfolio[portfolio["gain_loss"] > 0]["gain_loss"].sum()), 2),
        "total_losses":           round(float(portfolio[portfolio["gain_loss"] < 0]["gain_loss"].sum()), 2),
        "tax_before_harvesting":  round(before, 2),
        "tax_after_harvesting":   round(after, 2),
        "tax_saved":              round(saved, 2),
        "savings_pct":            round(saved / before * 100, 2) if before > 0 else 0.0,
    }


def simulate_scenario(portfolio: pd.DataFrame, selected_tickers: list[str]) -> dict:
    df = portfolio.copy()
    df["selected"] = df["ticker"].isin(selected_tickers)
    gains_df = df[df["gain_loss"] > 0].copy()
    sel_loss = df[df["is_loss"] & df["selected"]].copy()

    total_gains     = gains_df["gain_loss"].sum()
    harvested_losses = sel_loss["loss_amount"].sum() if "loss_amount" in sel_loss.columns else sel_loss["gain_loss"].abs().sum()
    net_gain         = max(0.0, total_gains - harvested_losses)

    avg_rate = LONG_TERM_TAX_RATE
    if not gains_df.empty:
        gains_df["tax_rate"] = gains_df["holding_period"].apply(_applicable_tax_rate)
        avg_rate = (gains_df["tax_rate"] * gains_df["gain_loss"]).sum() / gains_df["gain_loss"].sum()

    return {
        "selected_tickers":  selected_tickers,
        "harvested_losses":  round(float(harvested_losses), 2),
        "net_taxable_gain":  round(float(net_gain), 2),
        "tax_before":        round(float(total_gains * avg_rate), 2),
        "tax_after":         round(float(net_gain * avg_rate), 2),
        "tax_saved":         round(float((total_gains - net_gain) * avg_rate), 2),
    }


def partial_sell_analysis(row: pd.Series, total_gains: float, avg_tax_rate: float) -> dict:
    results, best_fraction, best_saved = {}, 0.0, 0.0
    for frac in SELL_FRACTIONS:
        harvested  = abs(float(row["gain_loss"])) * frac
        net_gain   = max(0.0, total_gains - harvested)
        tax_before = total_gains * avg_tax_rate
        saved      = tax_before - net_gain * avg_tax_rate
        results[f"sell_{int(frac*100)}pct_tax_saved"] = round(saved, 2)
        if saved > best_saved:
            best_saved = saved
            best_fraction = frac
    results["optimal_fraction"]  = best_fraction
    results["optimal_tax_saved"] = round(best_saved, 2)
    return results


def optimise_partial_sells(portfolio: pd.DataFrame) -> pd.DataFrame:
    df = detect_losses(portfolio)
    losses = df[df["is_loss"]].copy()

    total_gains = df[df["gain_loss"] > 0]["gain_loss"].sum()
    gains_df    = df[df["gain_loss"] > 0].copy()
    avg_rate    = LONG_TERM_TAX_RATE
    if not gains_df.empty:
        gains_df["tax_rate"] = gains_df["holding_period"].apply(_applicable_tax_rate)
        avg_rate = (gains_df["tax_rate"] * gains_df["gain_loss"]).sum() / gains_df["gain_loss"].sum()

    analysis_rows = []
    for _, row in losses.iterrows():
        res = partial_sell_analysis(row, total_gains, avg_rate)
        res["ticker"] = row["ticker"]
        analysis_rows.append(res)

    if not analysis_rows:
        return losses
    return losses.merge(pd.DataFrame(analysis_rows), on="ticker", how="left")


def build_tax_records(portfolio: pd.DataFrame) -> list[AssetTaxRecord]:
    df = optimise_partial_sells(detect_losses(portfolio))
    total_gains = df[df["gain_loss"] > 0]["gain_loss"].sum()
    gains_df    = df[df["gain_loss"] > 0].copy()
    avg_rate    = LONG_TERM_TAX_RATE
    if not gains_df.empty:
        gains_df["tax_rate"] = gains_df["holding_period"].apply(_applicable_tax_rate)
        avg_rate = (gains_df["tax_rate"] * gains_df["gain_loss"]).sum() / gains_df["gain_loss"].sum()

    records = []
    for _, row in df.iterrows():
        tax_rate  = _applicable_tax_rate(int(row.get("holding_period", 365)))
        gain_loss = float(row["gain_loss"])
        is_loss   = bool(row.get("is_loss", False))
        tax_before = max(0.0, total_gains) * avg_rate
        harvested  = abs(gain_loss) if is_loss else 0.0
        tax_after  = max(0.0, total_gains - harvested) * avg_rate
        loss_pct   = float(row.get("gain_loss_pct", 0))

        if is_loss and loss_pct < -15:
            rec = "SELL NOW – significant loss, maximise tax offset"
        elif is_loss and loss_pct < -5:
            rec = "CONSIDER SELLING – moderate loss, good harvesting candidate"
        elif is_loss:
            rec = "HOLD or PARTIAL SELL – minor loss"
        elif gain_loss > 0:
            rec = "HOLD – asset in profit"
        else:
            rec = "MONITOR"

        records.append(AssetTaxRecord(
            ticker=str(row["ticker"]), quantity=float(row.get("quantity", 0)),
            buy_price=float(row.get("buy_price", 0)), current_price=float(row.get("current_price", 0)),
            holding_period=int(row.get("holding_period", 0)), gain_loss=round(gain_loss, 2),
            gain_loss_pct=round(loss_pct, 2), is_loss=is_loss, tax_rate=tax_rate,
            tax_before_harvesting=round(tax_before, 2), tax_after_harvesting=round(tax_after, 2),
            tax_saved=round(tax_before - tax_after, 2),
            optimal_sell_fraction=float(row.get("optimal_fraction", 0)),
            optimal_tax_saved=float(row.get("optimal_tax_saved", 0)), recommendation=rec,
        ))
    return records
