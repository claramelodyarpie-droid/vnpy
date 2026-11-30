"""
End-to-end Quantitative ML + Paper-Mode Schwab rebalance runner.

Runs completely offline in --demo mode using deterministic synthetic US equity
bars, or pulls real Charles Schwab Market Data API history/quotes when
SCHWAB_APP_KEY, SCHWAB_APP_SECRET, and --schwab-token-path are provided.

All orders execute exclusively in paper mode through SchwabPaperGateway + RiskGuard.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import os
from pathlib import Path
import time

from vnpy.event import EventEngine
from vnpy.trader.constant import Direction, Exchange, Interval, Offset, OrderType
from vnpy.trader.engine import MainEngine
from vnpy.trader.object import BarData, HistoryRequest, OrderRequest
from vnpy.trader.utility import extract_vt_symbol

from .ml_pipeline import (
    DEFAULT_US_UNIVERSE,
    MLPipelineResult,
    bars_to_alpha_df,
    generate_synthetic_us_bars,
    train_and_score,
)
from .risk_guard import RiskConfig
from .schwab_gateway import SchwabMarketDataClient, SchwabPaperGateway


@dataclass
class RebalanceSummary:
    """Result of executing a paper-mode ML rebalance cycle."""

    ml_result: MLPipelineResult
    submitted_order_ids: list[str]
    final_cash: float
    final_equity: float
    positions: dict[str, tuple[float, float]]


def execute_paper_rebalance(
    main_engine: MainEngine,
    gateway: SchwabPaperGateway,
    target_weights: dict[str, float],
) -> list[str]:
    """
    Rebalance the paper portfolio toward target_weights (sells first to free
    cash, then buys), routing every order through MainEngine -> SchwabPaperGateway.
    """
    equity: float = gateway.broker.get_equity()
    submitted_ids: list[str] = []

    target_by_symbol: dict[str, tuple[Exchange, float]] = {}
    for vt_symbol, weight in target_weights.items():
        symbol, exchange = extract_vt_symbol(vt_symbol)
        target_by_symbol[symbol] = (exchange, weight)

    # 1. Sell positions no longer targeted or overweight
    for symbol, pos in list(gateway.broker.positions.items()):
        mark: float = gateway.broker.last_prices.get(symbol, pos.avg_price)
        if mark <= 0:
            continue
        target_weight: float = target_by_symbol.get(symbol, (pos.exchange, 0.0))[1]
        target_shares: int = math.floor((equity * target_weight) / mark)
        sell_shares: int = int(pos.volume) - target_shares
        if sell_shares > 0:
            req: OrderRequest = OrderRequest(
                symbol=symbol,
                exchange=pos.exchange,
                direction=Direction.SHORT,
                type=OrderType.MARKET,
                volume=float(sell_shares),
                price=mark,
                offset=Offset.CLOSE,
                reference="ml_rebalance",
            )
            vt_orderid: str = main_engine.send_order(req, gateway.gateway_name)
            submitted_ids.append(vt_orderid)

    # 2. Buy underweight or newly selected symbols
    for symbol, (exchange, target_weight) in target_by_symbol.items():
        mark = gateway.broker.last_prices.get(symbol, 0.0)
        if mark <= 0:
            continue
        current_shares: int = int(gateway.broker.get_position_qty(symbol))
        target_shares = math.floor((equity * target_weight) / mark)
        buy_shares: int = target_shares - current_shares
        if buy_shares > 0:
            req = OrderRequest(
                symbol=symbol,
                exchange=exchange,
                direction=Direction.LONG,
                type=OrderType.MARKET,
                volume=float(buy_shares),
                price=mark,
                offset=Offset.OPEN,
                reference="ml_rebalance",
            )
            vt_orderid = main_engine.send_order(req, gateway.gateway_name)
            submitted_ids.append(vt_orderid)

    return submitted_ids


def run_paper_session(
    model_type: str = "lgb",
    symbols: tuple[str, ...] = DEFAULT_US_UNIVERSE,
    top_k: int = 4,
    capital: float = 100_000.0,
    max_order_notional: float = 25_000.0,
    max_position_pct: float = 0.25,
    schwab_token_path: str = "",
    launch_gui: bool = False,
) -> RebalanceSummary:
    """
    Run the full Quantitative ML -> RiskGuard -> SchwabPaperGateway session.
    """
    event_engine: EventEngine = EventEngine()
    main_engine: MainEngine = MainEngine(event_engine)

    risk_cfg: RiskConfig = RiskConfig(
        paper_mode=True,
        max_order_notional=max_order_notional,
        max_position_pct=max_position_pct,
        allowed_symbols=symbols,
    )
    gateway: SchwabPaperGateway = SchwabPaperGateway(
        event_engine=event_engine,
        gateway_name=SchwabPaperGateway.default_name,
        risk_config=risk_cfg,
    )
    main_engine.gateways[gateway.gateway_name] = gateway
    for exch in gateway.exchanges:
        if exch not in main_engine.exchanges:
            main_engine.exchanges.append(exch)

    app_key: str = os.environ.get("SCHWAB_APP_KEY", "")
    app_secret: str = os.environ.get("SCHWAB_APP_SECRET", "")

    gateway.connect(
        {
            "starting_cash": capital,
            "paper_mode": True,
            "max_order_notional": max_order_notional,
            "max_position_pct": max_position_pct,
            "allowed_symbols": symbols,
            "app_key": app_key,
            "app_secret": app_secret,
            "token_path": schwab_token_path,
        }
    )

    bars: list[BarData] = []
    if gateway.market_client is not None:
        end_dt: datetime = datetime.now()
        start_dt: datetime = end_dt - timedelta(days=600)
        for symbol in symbols:
            symbol_bars: list[BarData] = gateway.query_history(
                HistoryRequest(
                    symbol=symbol,
                    exchange=Exchange.SMART,
                    start=start_dt,
                    end=end_dt,
                    interval=Interval.DAILY,
                )
            )
            bars.extend(symbol_bars)
    else:
        bars = generate_synthetic_us_bars(symbols=symbols)

    gateway.ingest_bars(bars)

    alpha_df = bars_to_alpha_df(bars)
    ml_result: MLPipelineResult = train_and_score(
        df=alpha_df,
        model_type=model_type,
        top_k=top_k,
        max_weight=max_position_pct,
    )

    order_ids: list[str] = execute_paper_rebalance(
        main_engine=main_engine,
        gateway=gateway,
        target_weights=ml_result.target_weights,
    )

    # Give EventEngine a brief beat to drain queued events
    time.sleep(0.1)

    summary: RebalanceSummary = RebalanceSummary(
        ml_result=ml_result,
        submitted_order_ids=order_ids,
        final_cash=round(gateway.broker.cash, 2),
        final_equity=round(gateway.broker.get_equity(), 2),
        positions={
            sym: (pos.volume, round(pos.avg_price, 2))
            for sym, pos in sorted(gateway.broker.positions.items())
        },
    )

    if launch_gui:
        from vnpy.trader.ui import MainWindow, create_qapp

        qapp = create_qapp()
        main_window = MainWindow(main_engine, event_engine)
        main_window.showMaximized()
        qapp.exec()

    main_engine.close()
    return summary


def main() -> None:
    """CLI entrypoint."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Quantitative ML + Paper-Mode Schwab Integration for VeighNa"
    )
    parser.add_argument(
        "--model",
        choices=["lgb", "lasso"],
        default="lgb",
        help="Quantitative ML model from vnpy.alpha (default: lgb)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of highest-ranked US equities/ETFs to hold (default: 4)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Starting paper account cash in USD (default: 100000)",
    )
    parser.add_argument(
        "--schwab-token-path",
        type=str,
        default="",
        help="Optional path to Schwab OAuth token JSON for live market data",
    )
    parser.add_argument(
        "--auth-url",
        action="store_true",
        help="Print the Charles Schwab OAuth2 authorization URL and exit",
    )
    parser.add_argument(
        "--exchange-code",
        type=str,
        default="",
        help="Exchange a Schwab OAuth2 authorization code and save token JSON",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the VeighNa Trader desktop UI after paper rebalance",
    )
    args: argparse.Namespace = parser.parse_args()

    if args.auth_url:
        app_key: str = os.environ.get("SCHWAB_APP_KEY", "")
        callback: str = os.environ.get(
            "SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182/callback"
        )
        if not app_key:
            raise SystemExit("Set SCHWAB_APP_KEY environment variable first.")
        print(SchwabMarketDataClient.build_authorize_url(app_key, callback))
        return

    if args.exchange_code:
        app_key = os.environ.get("SCHWAB_APP_KEY", "")
        app_secret: str = os.environ.get("SCHWAB_APP_SECRET", "")
        callback = os.environ.get(
            "SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182/callback"
        )
        token_path: Path = Path(
            args.schwab_token_path or "~/.vntrader/schwab_token.json"
        ).expanduser()
        if not app_key or not app_secret:
            raise SystemExit("Set SCHWAB_APP_KEY and SCHWAB_APP_SECRET first.")
        client: SchwabMarketDataClient = SchwabMarketDataClient(
            app_key=app_key,
            app_secret=app_secret,
            token_path=token_path,
            callback_url=callback,
        )
        client.exchange_auth_code(args.exchange_code)
        print(f"Saved Schwab OAuth token to {token_path}")
        return

    summary: RebalanceSummary = run_paper_session(
        model_type=args.model,
        top_k=args.top_k,
        capital=args.capital,
        schwab_token_path=args.schwab_token_path,
        launch_gui=args.gui,
    )

    print("\n=== Quantitative ML + Schwab Paper-Mode Rebalance ===")
    print(f"Model            : {summary.ml_result.model_name.upper()} (vnpy.alpha)")
    print(f"Signal Date      : {summary.ml_result.latest_date.strftime('%Y-%m-%d')}")
    print(f"Test Rank IC     : {summary.ml_result.test_rank_ic:+.4f}")
    print(f"Orders Submitted : {len(summary.submitted_order_ids)}")
    print(f"Paper Cash       : ${summary.final_cash:,.2f}")
    print(f"Paper Equity     : ${summary.final_equity:,.2f}")
    print("\nTop ML Alpha Scores:")
    for vt_symbol, score in summary.ml_result.latest_scores.items():
        weight: float = summary.ml_result.target_weights.get(vt_symbol, 0.0)
        marker: str = f"-> target {weight:.0%}" if weight > 0 else ""
        print(f"  {vt_symbol:<12} score={score:+.5f} {marker}")

    print("\nPaper Positions Filled:")
    for sym, (qty, avg_px) in summary.positions.items():
        print(f"  {sym:<8} qty={qty:>6.0f}  avg_price=${avg_px:>8.2f}  value=${qty * avg_px:>10,.2f}")


if __name__ == "__main__":
    main()
