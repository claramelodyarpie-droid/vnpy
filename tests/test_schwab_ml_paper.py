from datetime import datetime
import math
import time

from examples.schwab_ml_paper import (
    LIVE_TRADING_CONFIRMATION,
    RiskConfig,
    RiskGuard,
    SchwabMarketDataClient,
    SchwabPaperGateway,
    bars_to_alpha_df,
    compute_target_weights,
    generate_synthetic_us_bars,
    train_and_score,
)
from examples.schwab_ml_paper.paper_runner import run_paper_session
from vnpy.event import EventEngine
from vnpy.trader.constant import Direction, Exchange, Offset, OrderType, Status
from vnpy.trader.event import EVENT_ORDER, EVENT_TRADE
from vnpy.trader.object import CancelRequest, OrderData, OrderRequest, TickData, TradeData


def _make_order_req(
    symbol: str = "AAPL",
    direction: Direction = Direction.LONG,
    volume: float = 10.0,
    price: float = 100.0,
    order_type: OrderType = OrderType.MARKET,
) -> OrderRequest:
    return OrderRequest(
        symbol=symbol,
        exchange=Exchange.SMART,
        direction=direction,
        type=order_type,
        volume=volume,
        price=price,
        offset=Offset.OPEN if direction == Direction.LONG else Offset.CLOSE,
    )


def test_risk_guard_blocks_live_mode_without_confirmation() -> None:
    guard = RiskGuard(
        RiskConfig(paper_mode=False, confirm_live_trading="wrong"),
        starting_equity=100_000.0,
    )
    assert not guard.is_live_allowed()
    res = guard.check_order(_make_order_req(), 100.0, 100_000.0, 0.0)
    assert not res.allowed
    assert "confirm_live_trading" in res.reason

    confirmed = RiskGuard(
        RiskConfig(paper_mode=False, confirm_live_trading=LIVE_TRADING_CONFIRMATION),
        starting_equity=100_000.0,
    )
    assert confirmed.is_live_allowed()


def test_risk_guard_limits_and_kill_switch() -> None:
    cfg = RiskConfig(
        paper_mode=True,
        max_order_notional=5_000.0,
        max_position_pct=0.20,
        max_daily_loss_pct=0.05,
        max_orders_per_minute=2,
        allowed_symbols=("AAPL", "MSFT"),
    )
    guard = RiskGuard(cfg, starting_equity=100_000.0)

    # Whitelist check
    res = guard.check_order(_make_order_req(symbol="TSLA"), 200.0, 100_000.0, 0.0, now_ts=10.0)
    assert not res.allowed

    # Single-order notional cap ($6,000 > $5,000)
    res = guard.check_order(_make_order_req(volume=60.0), 100.0, 100_000.0, 0.0, now_ts=10.0)
    assert not res.allowed

    # Concentration cap (existing 180 + buy 30 = 210 shares * $100 = $21k > 20%)
    res = guard.check_order(_make_order_req(volume=30.0), 100.0, 100_000.0, 180.0, now_ts=10.0)
    assert not res.allowed

    # Short-selling guard
    res = guard.check_order(
        _make_order_req(direction=Direction.SHORT, volume=5.0), 100.0, 100_000.0, 0.0, now_ts=10.0
    )
    assert not res.allowed

    # Rate limit: 2 orders allowed within 60s, 3rd rejected
    assert guard.check_order(_make_order_req(volume=10.0), 100.0, 100_000.0, 0.0, now_ts=10.0).allowed
    assert guard.check_order(_make_order_req(volume=10.0), 100.0, 100_000.0, 10.0, now_ts=20.0).allowed
    res = guard.check_order(_make_order_req(volume=10.0), 100.0, 100_000.0, 20.0, now_ts=30.0)
    assert not res.allowed
    assert "rate limit" in res.reason.lower()

    # Daily drawdown kill switch (6% loss >= 5% limit)
    res = guard.check_order(_make_order_req(volume=10.0), 100.0, 94_000.0, 0.0, now_ts=100.0)
    assert not res.allowed
    assert guard.kill_switch_triggered

    # Even if equity recovers, kill switch remains latched
    res = guard.check_order(_make_order_req(volume=10.0), 100.0, 100_000.0, 0.0, now_ts=120.0)
    assert not res.allowed
    assert "kill switch" in res.reason.lower()


def test_schwab_paper_gateway_execution_limit_and_cancel() -> None:
    ee = EventEngine()
    orders: list[OrderData] = []
    trades: list[TradeData] = []
    ee.register(EVENT_ORDER, lambda e: orders.append(e.data))
    ee.register(EVENT_TRADE, lambda e: trades.append(e.data))
    ee.start()

    try:
        gw = SchwabPaperGateway(ee)
        gw.connect({"starting_cash": 50_000.0, "slippage_bps": 0.0, "max_order_notional": 20_000.0})

        # Feed initial tick at $100
        gw.ingest_tick(
            TickData(
                symbol="AAPL",
                exchange=Exchange.SMART,
                datetime=datetime(2026, 1, 2, 10, 0),
                last_price=100.0,
                gateway_name=gw.gateway_name,
            )
        )

        # Market buy 50 shares -> fills at $100
        vt_id = gw.send_order(_make_order_req(symbol="AAPL", volume=50.0, price=100.0))
        assert vt_id.startswith("SCHWAB_PAPER.SP-")
        assert gw.broker.get_position_qty("AAPL") == 50.0
        assert math.isclose(gw.broker.cash, 45_000.0, rel_tol=1e-6)

        # Resting limit buy below market ($95) -> stays open until price drops
        vt_limit_id = gw.send_order(
            _make_order_req(
                symbol="AAPL", volume=20.0, price=95.0, order_type=OrderType.LIMIT
            )
        )
        limit_order_id = vt_limit_id.split(".", 1)[1]
        assert limit_order_id in gw.broker.open_orders
        assert math.isclose(gw.broker.get_frozen_cash(), 1_900.0, rel_tol=1e-6)

        # Price drops to $94 -> resting limit fills
        gw.ingest_tick(
            TickData(
                symbol="AAPL",
                exchange=Exchange.SMART,
                datetime=datetime(2026, 1, 2, 10, 5),
                last_price=94.0,
                gateway_name=gw.gateway_name,
            )
        )
        assert limit_order_id not in gw.broker.open_orders
        assert gw.broker.get_position_qty("AAPL") == 70.0

        # Resting limit buy that gets cancelled
        vt_cancel_id = gw.send_order(
            _make_order_req(
                symbol="AAPL", volume=10.0, price=80.0, order_type=OrderType.LIMIT
            )
        )
        cancel_order_id = vt_cancel_id.split(".", 1)[1]
        gw.cancel_order(
            CancelRequest(orderid=cancel_order_id, symbol="AAPL", exchange=Exchange.SMART)
        )
        assert cancel_order_id not in gw.broker.open_orders
        assert gw.broker.all_orders[cancel_order_id].status == Status.CANCELLED

        # Sell all 70 shares at $110 -> realizes positive P&L
        gw.ingest_tick(
            TickData(
                symbol="AAPL",
                exchange=Exchange.SMART,
                datetime=datetime(2026, 1, 2, 11, 0),
                last_price=110.0,
                gateway_name=gw.gateway_name,
            )
        )
        gw.send_order(
            _make_order_req(symbol="AAPL", direction=Direction.SHORT, volume=70.0, price=110.0)
        )
        assert gw.broker.get_position_qty("AAPL") == 0.0
        assert gw.broker.realized_pnl > 0.0

        time.sleep(0.1)
        assert len(trades) == 3
        assert any(o.status == Status.CANCELLED for o in orders)
    finally:
        ee.stop()


def test_schwab_authorize_url_helper() -> None:
    url = SchwabMarketDataClient.build_authorize_url(
        "demo-app-key", "https://127.0.0.1:8182/callback"
    )
    assert url.startswith("https://api.schwabapi.com/v1/oauth/authorize?")
    assert "client_id=demo-app-key" in url


def test_target_weights_respect_caps() -> None:
    scores = {
        "AAPL.SMART": 0.05,
        "MSFT.SMART": 0.03,
        "NVDA.SMART": 0.01,
        "SPY.SMART": -0.02,
    }
    weights = compute_target_weights(scores, top_k=2, max_weight=0.25, cash_buffer=0.05)
    assert set(weights.keys()) == {"AAPL.SMART", "MSFT.SMART"}
    assert all(w <= 0.25 for w in weights.values())


def test_ml_pipeline_lgb_and_lasso_end_to_end() -> None:
    symbols = ("AAPL", "MSFT", "NVDA", "AMZN", "SPY", "QQQ")
    bars = generate_synthetic_us_bars(symbols=symbols, n_days=180, seed=7)
    alpha_df = bars_to_alpha_df(bars)

    lgb_res = train_and_score(alpha_df, model_type="lgb", top_k=3, max_weight=0.25, seed=7)
    assert lgb_res.model_name == "lgb"
    assert len(lgb_res.latest_scores) == len(symbols)
    assert len(lgb_res.target_weights) == 3
    assert all(math.isfinite(v) for v in lgb_res.latest_scores.values())

    lasso_res = train_and_score(alpha_df, model_type="lasso", top_k=3, max_weight=0.25, seed=7)
    assert lasso_res.model_name == "lasso"
    assert len(lasso_res.target_weights) == 3


def test_run_paper_session_rebalances_within_risk_limits() -> None:
    symbols = ("AAPL", "MSFT", "NVDA", "AMZN", "SPY", "QQQ")
    summary = run_paper_session(
        model_type="lgb",
        symbols=symbols,
        top_k=3,
        capital=100_000.0,
        max_order_notional=30_000.0,
        max_position_pct=0.25,
    )
    assert len(summary.submitted_order_ids) == 3
    assert len(summary.positions) == 3
    assert summary.final_cash > 0.0
    assert summary.final_equity > 99_000.0
    # Verify no single filled position breaches the 25% cap
    for _, (qty, avg_px) in summary.positions.items():
        assert (qty * avg_px) / summary.final_equity <= 0.26
