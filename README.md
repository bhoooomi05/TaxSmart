# TaxSmart — Tax-Loss Harvesting Optimization System

TaxSmart is a portfolio intelligence system designed to help investors identify tax-saving opportunities through tax-loss harvesting. It combines machine learning with financial heuristics to rank assets based on their potential to reduce tax liability while maintaining portfolio efficiency.

The system provides a clear view of unrealized losses, suggests optimized sell strategies, and simulates the tax impact of different decisions in real time.


## Overview

Managing capital gains taxes manually is complex and often inefficient. TaxSmart simplifies this by:

* Detecting underperforming assets in a portfolio
* Ranking them based on tax-saving potential
* Simulating before-and-after tax outcomes
* Allowing scenario-based decision analysis

The platform is built as an interactive dashboard powered by a Flask backend and a trained machine learning model.

---

## Key Features

* **Loss Detection Engine**
  Automatically identifies assets with unrealized losses.

* **ML-Based Ranking System**
  Uses a Random Forest model to prioritize assets for tax-loss harvesting.

* **Tax Impact Simulation**
  Compares tax liability before and after applying harvesting strategies.

* **Scenario Analysis**
  Allows partial or full asset sell simulations (25%, 50%, 100%).

* **Live Market Sync**
  Fetches updated prices using market data integration.

* **Clean Financial Dashboard**
  Simple and structured interface for portfolio insights.

---

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open in browser:

```
http://localhost:5000
```

---

## Project Structure

```
taxsmart/
├── app.py              Flask backend (API + routing)
├── ranking.py          Hybrid ML + rule-based scoring
├── tax_logic.py        Tax calculations and simulations
├── data_utils.py       Market data integration
├── model.pkl           Pre-trained ML pipeline
├── requirements.txt
├── static/
│   └── style.css       Frontend styling
└── templates/
    └── index.html      Dashboard UI
```

---

## API Endpoints

| Method | Route                      | Description                         |
| ------ | -------------------------- | ----------------------------------- |
| GET    | /api/health                | System and model status             |
| GET    | /api/portfolio             | Portfolio with gain/loss insights   |
| GET    | /api/tax-summary           | Tax comparison before/after harvest |
| POST   | /api/recommendations       | Ranked asset recommendations        |
| POST   | /api/simulate              | Custom scenario simulation          |
| GET    | /api/partial-sell/<ticker> | Partial sell analysis               |
| GET    | /api/loss-assets           | List of loss-making assets          |
| POST   | /api/sync-market           | Update market prices                |

---

## Model Details

* **Architecture**: Scikit-learn Pipeline

  * StandardScaler
  * RandomForestRegressor

* **Input Features**:

  * Gain/Loss Percentage
  * Rolling Volatility
  * Daily Return
  * Quantity
  * Holding Period

* **Output**:
  A normalized sell priority score (0–100)

* **Final Ranking Formula**:
  Combines machine learning prediction with rule-based scoring for better reliability.

---

## Custom Portfolio Input

You can provide your own portfolio by adding a CSV file:

```
data/portfolio_snapshot.csv
```

Required columns:

```
ticker, buy_price, current_price, quantity, holding_period
```

If no file is provided, the system generates a sample dataset for demonstration.

---

## Use Case

TaxSmart is useful for:

* Individual investors looking to optimize tax savings
* Students exploring financial data science applications
* Demonstrating applied machine learning in fintech systems
