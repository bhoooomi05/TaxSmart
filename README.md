# TaxSmart — Tax-Loss Harvesting Optimization System

AI-powered dashboard that ranks your portfolio assets by harvesting priority using a
Random Forest model + rule-based heuristics, then shows the tax savings impact.

## Quickstart

```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:5000
```

## Project Structure

```
taxsmart/
├── app.py          ← Flask backend (all API routes)
├── ranking.py      ← Hybrid ML + rule-based ranking engine
├── tax_logic.py    ← Tax calculations, loss detection, scenario simulation
├── data_utils.py   ← yfinance market price sync
├── model.pkl       ← Pre-trained RandomForest (Pipeline: Scaler → RF)
├── requirements.txt
├── static/
│   └── style.css   ← Fintech light-mode UI (Syne + DM Mono fonts)
└── templates/
    └── index.html  ← Dashboard template ({{ url_for('static',...) }})
```

## API Endpoints

| Method | Route                      | Purpose                         |
|--------|----------------------------|---------------------------------|
| GET    | /api/health                | Model + portfolio status        |
| GET    | /api/portfolio             | Full portfolio with loss flags  |
| GET    | /api/tax-summary           | Before/after harvest tax totals |
| POST   | /api/recommendations       | ML-ranked harvest candidates    |
| POST   | /api/simulate              | Scenario sim for selected ticks |
| GET    | /api/partial-sell/<ticker> | 25/50/100% sell analysis        |
| GET    | /api/loss-assets           | Loss-only asset list            |
| POST   | /api/sync-market           | Pull live prices via yfinance   |

## Model

- **Type**: `sklearn.pipeline.Pipeline` → `StandardScaler` → `RandomForestRegressor`
- **Features**: `gain_loss_pct`, `rolling_volatility`, `daily_return`, `quantity`, `holding_period`
- **Output**: Sell Priority Score (normalised to 0–100)
- **Final Score**: `0.6 × ML_score + 0.4 × rule_score`

## Custom Portfolio

Drop a CSV at `data/portfolio_snapshot.csv` with columns:
`ticker, buy_price, current_price, quantity, holding_period`

If missing, demo data is auto-generated.
