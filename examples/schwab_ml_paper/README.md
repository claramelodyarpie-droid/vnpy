# Quantitative ML + Paper-Mode Schwab Integration for VeighNa

End-to-end **paper-mode** quantitative ML investing workflow built on `vnpy.alpha` and `vnpy.trader`, designed for Charles Schwab / thinkorswim accounts.

## Components

- `risk_guard.py` — Deterministic pre-trade `RiskGuard` enforcing:
  - Double-locked `paper_mode=True` default
  - Single-order notional cap (`max_order_notional`)
  - Max portfolio weight per symbol (`max_position_pct`)
  - Daily drawdown kill switch (`max_daily_loss_pct`)
  - Sliding 60-second order rate limiter & symbol whitelist
- `schwab_gateway.py` — `SchwabPaperGateway(BaseGateway)` pairing:
  - Optional **Charles Schwab Market Data API** OAuth2 REST client (`SchwabMarketDataClient`) for real US equity quotes and daily price history
  - Local `PaperBrokerState` matching engine & portfolio ledger (since Schwab's Trader API does not provide a paper-trading endpoint)
- `ml_pipeline.py` — `UsEquityFactorDataset(AlphaDataset)` + `vnpy.alpha` models (`LgbModel` LightGBM / `LassoModel`) computing momentum, mean-reversion, volatility, candlestick, and volume-price features and ranking a US equity/ETF universe
- `paper_runner.py` — Runnable CLI orchestrating data → ML training/scoring → `MainEngine` → `SchwabPaperGateway` paper rebalance (with optional `--gui` to open VeighNa Trader)

## Quick Start (Offline Paper Demo — No API Keys Needed)

Run with LightGBM:

```bash
python -m examples.schwab_ml_paper.paper_runner --model lgb --top-k 4 --capital 100000
```

Run with Lasso:

```bash
python -m examples.schwab_ml_paper.paper_runner --model lasso --top-k 4 --capital 100000
```

## Connecting Real Schwab Market Data (Still Paper Execution)

1. Register an **Individual** app on the Charles Schwab Developer Portal with **Market Data Production** enabled.
2. Export your credentials (never commit secrets):

```bash
export SCHWAB_APP_KEY="your-app-key"
export SCHWAB_APP_SECRET="your-app-secret"
export SCHWAB_CALLBACK_URL="https://127.0.0.1:8182/callback"
```

3. Generate the OAuth2 login URL and exchange the callback `code` (Schwab refresh tokens expire every 7 days):

```bash
python -m examples.schwab_ml_paper.paper_runner --auth-url
python -m examples.schwab_ml_paper.paper_runner --exchange-code "<CODE>" --schwab-token-path ~/.vntrader/schwab_token.json
```

4. Run the ML paper rebalance using live Schwab daily bars while executing all orders safely in local paper mode:

```bash
python -m examples.schwab_ml_paper.paper_runner --model lgb --schwab-token-path ~/.vntrader/schwab_token.json
```
