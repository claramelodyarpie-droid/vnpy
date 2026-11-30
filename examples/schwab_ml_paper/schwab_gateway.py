"""
Paper-mode Charles Schwab / thinkorswim gateway for VeighNa (vnpy).

Because Charles Schwab's Trader API does not provide a paper-trading endpoint,
this gateway pairs optional real Schwab Market Data API calls (OAuth2 + REST)
with a deterministic local paper matching & portfolio accounting engine guarded
by RiskGuard.
"""

from base64 import b64encode
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlencode

import requests

from vnpy.event import EventEngine
from vnpy.trader.constant import Direction, Exchange, Interval, OrderType, Product, Status
from vnpy.trader.gateway import BaseGateway
from vnpy.trader.object import (
    AccountData,
    BarData,
    CancelRequest,
    ContractData,
    HistoryRequest,
    OrderData,
    OrderRequest,
    PositionData,
    SubscribeRequest,
    TickData,
    TradeData,
)

from .risk_guard import RiskCheckResult, RiskConfig, RiskGuard

SCHWAB_AUTH_URL: str = "https://api.schwabapi.com/v1/oauth/authorize"
SCHWAB_TOKEN_URL: str = "https://api.schwabapi.com/v1/oauth/token"
SCHWAB_MARKETDATA_URL: str = "https://api.schwabapi.com/marketdata/v1"


@dataclass
class PaperPosition:
    """Internal paper position state for a single US equity/ETF symbol."""

    symbol: str
    exchange: Exchange
    volume: float = 0.0
    avg_price: float = 0.0


class SchwabMarketDataClient:
    """
    Minimal Charles Schwab OAuth2 + Market Data REST client.

    Credentials and OAuth tokens are read from environment variables or a local
    token file — never hardcoded in source files.
    """

    def __init__(
        self,
        app_key: str,
        app_secret: str,
        token_path: str | Path,
        callback_url: str = "https://127.0.0.1:8182/callback",
        timeout: float = 15.0,
    ) -> None:
        self.app_key: str = app_key
        self.app_secret: str = app_secret
        self.token_path: Path = Path(token_path)
        self.callback_url: str = callback_url
        self.timeout: float = timeout
        self._token_data: dict[str, Any] = {}
        if self.token_path.exists():
            self._token_data = json.loads(self.token_path.read_text(encoding="utf-8"))

    @staticmethod
    def build_authorize_url(
        app_key: str, callback_url: str = "https://127.0.0.1:8182/callback"
    ) -> str:
        """Build the Schwab OAuth2 login URL to obtain an authorization code."""
        query: str = urlencode(
            {
                "response_type": "code",
                "client_id": app_key,
                "redirect_uri": callback_url,
            }
        )
        return f"{SCHWAB_AUTH_URL}?{query}"

    def _basic_auth_header(self) -> str:
        raw: bytes = f"{self.app_key}:{self.app_secret}".encode()
        return f"Basic {b64encode(raw).decode('ascii')}"

    def _save_token(self, payload: dict[str, Any]) -> None:
        now: float = time.time()
        expires_in: float = float(payload.get("expires_in", 1800))
        payload["expires_at"] = now + expires_in - 60.0
        self._token_data = payload
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def exchange_auth_code(self, code: str) -> dict[str, Any]:
        """
        Exchange a Schwab OAuth2 authorization code (or full redirect URL)
        for access + refresh tokens.
        """
        from urllib.parse import parse_qs, unquote, urlparse

        cleaned_code: str = code.strip()
        if "code=" in cleaned_code:
            parsed = urlparse(cleaned_code)
            qs = parse_qs(parsed.query)
            if "code" in qs and qs["code"]:
                cleaned_code = qs["code"][0]
        else:
            cleaned_code = unquote(cleaned_code)

        resp: requests.Response = requests.post(
            SCHWAB_TOKEN_URL,
            headers={
                "Authorization": self._basic_auth_header(),
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={
                "grant_type": "authorization_code",
                "code": cleaned_code,
                "redirect_uri": self.callback_url,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload: dict[str, Any] = resp.json()
        self._save_token(payload)
        return payload

    def refresh_access_token(self) -> str:
        """Refresh the Schwab access token using the stored 7-day refresh token."""
        refresh_token: str = str(self._token_data.get("refresh_token", ""))
        if not refresh_token:
            raise RuntimeError(
                f"No refresh_token found in {self.token_path}. "
                "Complete the OAuth login flow first."
            )

        resp: requests.Response = requests.post(
            SCHWAB_TOKEN_URL,
            headers={
                "Authorization": self._basic_auth_header(),
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload: dict[str, Any] = resp.json()
        if "refresh_token" not in payload:
            payload["refresh_token"] = refresh_token
        self._save_token(payload)
        return str(payload["access_token"])

    def get_access_token(self) -> str:
        """Return a valid bearer token, refreshing it automatically if expired."""
        access_token: str = str(self._token_data.get("access_token", ""))
        expires_at: float = float(self._token_data.get("expires_at", 0.0))
        if not access_token or time.time() >= expires_at:
            return self.refresh_access_token()
        return access_token

    def get_quotes(
        self, symbols: list[str], gateway_name: str = "SCHWAB_PAPER"
    ) -> list[TickData]:
        """Fetch latest equity quotes from Schwab Market Data API."""
        if not symbols:
            return []

        token: str = self.get_access_token()
        resp: requests.Response = requests.get(
            f"{SCHWAB_MARKETDATA_URL}/quotes",
            headers={"Authorization": f"Bearer {token}"},
            params={"symbols": ",".join(symbols), "fields": "quote,reference"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()

        ticks: list[TickData] = []
        now_dt: datetime = datetime.now(timezone.utc).replace(tzinfo=None)
        for symbol, entry in data.items():
            quote: dict[str, Any] = entry.get("quote", {})
            ref: dict[str, Any] = entry.get("reference", {})
            last_price: float = float(quote.get("lastPrice") or quote.get("mark") or 0.0)
            if last_price <= 0:
                continue

            ticks.append(
                TickData(
                    symbol=symbol,
                    exchange=Exchange.SMART,
                    datetime=now_dt,
                    name=str(ref.get("description", symbol)),
                    volume=float(quote.get("totalVolume", 0.0)),
                    last_price=last_price,
                    open_price=float(quote.get("openPrice", last_price)),
                    high_price=float(quote.get("highPrice", last_price)),
                    low_price=float(quote.get("lowPrice", last_price)),
                    pre_close=float(quote.get("closePrice", last_price)),
                    bid_price_1=float(quote.get("bidPrice", last_price)),
                    bid_volume_1=float(quote.get("bidSize", 0.0)),
                    ask_price_1=float(quote.get("askPrice", last_price)),
                    ask_volume_1=float(quote.get("askSize", 0.0)),
                    gateway_name=gateway_name,
                )
            )
        return ticks

    def get_price_history(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        gateway_name: str = "SCHWAB_PAPER",
    ) -> list[BarData]:
        """Fetch daily OHLCV bars for a US equity symbol from Schwab Market Data API."""
        token: str = self.get_access_token()
        start_ms: int = int(start.replace(tzinfo=timezone.utc).timestamp() * 1000)
        end_ms: int = int(end.replace(tzinfo=timezone.utc).timestamp() * 1000)

        params: dict[str, str | int] = {
            "symbol": symbol,
            "periodType": "year",
            "frequencyType": "daily",
            "frequency": 1,
            "startDate": start_ms,
            "endDate": end_ms,
            "needExtendedHoursData": "false",
        }
        resp: requests.Response = requests.get(
            f"{SCHWAB_MARKETDATA_URL}/pricehistory",
            headers={"Authorization": f"Bearer {token}"},
            params=params,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        candles: list[dict[str, Any]] = resp.json().get("candles", [])

        bars: list[BarData] = []
        for candle in candles:
            dt: datetime = datetime.fromtimestamp(
                candle["datetime"] / 1000.0, tz=timezone.utc
            ).replace(tzinfo=None)
            close_price: float = float(candle["close"])
            volume: float = float(candle.get("volume", 0.0))
            bars.append(
                BarData(
                    symbol=symbol,
                    exchange=Exchange.SMART,
                    datetime=dt,
                    interval=Interval.DAILY,
                    open_price=float(candle["open"]),
                    high_price=float(candle["high"]),
                    low_price=float(candle["low"]),
                    close_price=close_price,
                    volume=volume,
                    turnover=close_price * volume,
                    open_interest=0.0,
                    gateway_name=gateway_name,
                )
            )
        return bars


class PaperBrokerState:
    """
    Deterministic local paper matching engine and portfolio ledger.
    Simulates US equity/ETF fills with configurable slippage and commission.
    """

    def __init__(
        self,
        starting_cash: float = 100_000.0,
        slippage_bps: float = 2.0,
        commission_per_share: float = 0.0,
    ) -> None:
        self.starting_cash: float = starting_cash
        self.cash: float = starting_cash
        self.slippage_bps: float = slippage_bps
        self.commission_per_share: float = commission_per_share
        self.realized_pnl: float = 0.0
        self.positions: dict[str, PaperPosition] = {}
        self.last_prices: dict[str, float] = {}
        self.open_orders: dict[str, OrderData] = {}
        self.all_orders: dict[str, OrderData] = {}
        self.trades: list[TradeData] = []

    def update_price(self, symbol: str, price: float) -> None:
        """Record the latest mark price for a symbol."""
        if price > 0:
            self.last_prices[symbol] = price

    def get_position_qty(self, symbol: str) -> float:
        """Return current share quantity held for a symbol."""
        pos: PaperPosition | None = self.positions.get(symbol)
        return pos.volume if pos else 0.0

    def get_frozen_cash(self) -> float:
        """Return cash reserved for open resting buy limit orders."""
        frozen: float = 0.0
        for order in self.open_orders.values():
            if order.direction == Direction.LONG:
                remaining: float = max(order.volume - order.traded, 0.0)
                frozen += remaining * order.price
        return frozen

    def get_market_value(self) -> float:
        """Return total mark-to-market value of all open positions."""
        total: float = 0.0
        for symbol, pos in self.positions.items():
            mark: float = self.last_prices.get(symbol, pos.avg_price)
            total += pos.volume * mark
        return total

    def get_equity(self) -> float:
        """Return total account equity (cash + market value)."""
        return self.cash + self.get_market_value()

    def get_unrealized_pnl(self, symbol: str) -> float:
        """Return unrealized P&L for a single position."""
        pos: PaperPosition | None = self.positions.get(symbol)
        if not pos or pos.volume == 0:
            return 0.0
        mark: float = self.last_prices.get(symbol, pos.avg_price)
        return (mark - pos.avg_price) * pos.volume

    def can_fill(self, order: OrderData, market_price: float) -> tuple[bool, float]:
        """
        Determine whether an order is executable at market_price and compute
        its simulated execution price including slippage.
        """
        if market_price <= 0:
            return False, 0.0

        slip_mult: float = self.slippage_bps / 10_000.0
        if order.type == OrderType.MARKET:
            fill_price: float = (
                market_price * (1.0 + slip_mult)
                if order.direction == Direction.LONG
                else market_price * (1.0 - slip_mult)
            )
            return True, round(fill_price, 4)

        if order.type == OrderType.LIMIT:
            if order.direction == Direction.LONG and market_price <= order.price:
                fill_price = min(order.price, market_price * (1.0 + slip_mult))
                return True, round(fill_price, 4)
            if order.direction == Direction.SHORT and market_price >= order.price:
                fill_price = max(order.price, market_price * (1.0 - slip_mult))
                return True, round(fill_price, 4)

        return False, 0.0

    def execute_fill(
        self, order: OrderData, fill_price: float, trade_id: str
    ) -> TradeData | None:
        """Apply a full fill to cash and positions, returning TradeData."""
        qty: float = order.volume - order.traded
        if qty <= 0:
            return None

        commission: float = abs(qty) * self.commission_per_share
        notional: float = qty * fill_price

        if order.direction == Direction.LONG:
            if notional + commission > self.cash + 1e-6:
                order.status = Status.REJECTED
                self.open_orders.pop(order.orderid, None)
                return None

            self.cash -= notional + commission
            pos: PaperPosition = self.positions.get(
                order.symbol, PaperPosition(symbol=order.symbol, exchange=order.exchange)
            )
            total_cost: float = pos.avg_price * pos.volume + notional
            pos.volume += qty
            pos.avg_price = total_cost / pos.volume
            self.positions[order.symbol] = pos
        else:
            pos_opt: PaperPosition | None = self.positions.get(order.symbol)
            if not pos_opt or pos_opt.volume + 1e-9 < qty:
                order.status = Status.REJECTED
                self.open_orders.pop(order.orderid, None)
                return None

            self.cash += notional - commission
            self.realized_pnl += (fill_price - pos_opt.avg_price) * qty - commission
            pos_opt.volume -= qty
            if pos_opt.volume <= 1e-9:
                self.positions.pop(order.symbol, None)

        order.traded = order.volume
        order.status = Status.ALLTRADED
        self.open_orders.pop(order.orderid, None)

        trade: TradeData = TradeData(
            symbol=order.symbol,
            exchange=order.exchange,
            orderid=order.orderid,
            tradeid=trade_id,
            direction=order.direction,
            offset=order.offset,
            price=fill_price,
            volume=qty,
            datetime=datetime.now(),
            gateway_name=order.gateway_name,
        )
        self.trades.append(trade)
        return trade


class SchwabPaperGateway(BaseGateway):
    """
    VeighNa BaseGateway for paper-mode US equity/ETF trading backed by
    optional Charles Schwab Market Data API + local paper execution + RiskGuard.
    """

    default_name: str = "SCHWAB_PAPER"
    default_setting: dict[str, str | int | float | bool] = {
        "starting_cash": 100_000.0,
        "slippage_bps": 2.0,
        "paper_mode": True,
        "confirm_live_trading": "",
        "max_order_notional": 25_000.0,
        "max_position_pct": 0.25,
        "max_daily_loss_pct": 0.03,
        "app_key": "",
        "app_secret": "",
        "token_path": "",
    }
    exchanges: list[Exchange] = [
        Exchange.SMART,
        Exchange.NASDAQ,
        Exchange.NYSE,
        Exchange.ARCA,
    ]

    def __init__(
        self,
        event_engine: EventEngine,
        gateway_name: str = "SCHWAB_PAPER",
        risk_config: RiskConfig | None = None,
    ) -> None:
        super().__init__(event_engine, gateway_name)
        self._lock: threading.RLock = threading.RLock()
        self._order_seq: int = 0
        self._trade_seq: int = 0
        self.connected: bool = False
        self.subscribed: set[str] = set()
        self.contracts: dict[str, ContractData] = {}
        self.history_cache: dict[str, list[BarData]] = {}
        self.account_id: str = "SCHWAB_PAPER_001"

        self.risk_config: RiskConfig = risk_config or RiskConfig()
        self.broker: PaperBrokerState = PaperBrokerState(starting_cash=100_000.0)
        self.risk_guard: RiskGuard = RiskGuard(
            config=self.risk_config,
            starting_equity=self.broker.starting_cash,
        )
        self.market_client: SchwabMarketDataClient | None = None

    def connect(self, setting: dict[str, Any]) -> None:
        """Initialize paper broker state, RiskGuard, and optional Schwab Market Data client."""
        with self._lock:
            starting_cash: float = float(setting.get("starting_cash", 100_000.0))
            slippage_bps: float = float(setting.get("slippage_bps", 2.0))
            commission_per_share: float = float(setting.get("commission_per_share", 0.0))

            self.risk_config = RiskConfig(
                paper_mode=bool(setting.get("paper_mode", self.risk_config.paper_mode)),
                confirm_live_trading=str(
                    setting.get("confirm_live_trading", self.risk_config.confirm_live_trading)
                ),
                max_order_notional=float(
                    setting.get("max_order_notional", self.risk_config.max_order_notional)
                ),
                max_position_pct=float(
                    setting.get("max_position_pct", self.risk_config.max_position_pct)
                ),
                max_daily_loss_pct=float(
                    setting.get("max_daily_loss_pct", self.risk_config.max_daily_loss_pct)
                ),
                max_orders_per_minute=int(
                    setting.get("max_orders_per_minute", self.risk_config.max_orders_per_minute)
                ),
                allow_short_selling=bool(
                    setting.get("allow_short_selling", self.risk_config.allow_short_selling)
                ),
                allowed_symbols=tuple(
                    setting.get("allowed_symbols", self.risk_config.allowed_symbols)
                ),
            )
            self.broker = PaperBrokerState(
                starting_cash=starting_cash,
                slippage_bps=slippage_bps,
                commission_per_share=commission_per_share,
            )
            self.risk_guard = RiskGuard(
                config=self.risk_config,
                starting_equity=starting_cash,
            )

            app_key: str = str(setting.get("app_key", ""))
            app_secret: str = str(setting.get("app_secret", ""))
            token_path: str = str(setting.get("token_path", ""))
            if app_key and app_secret and token_path:
                self.market_client = SchwabMarketDataClient(
                    app_key=app_key,
                    app_secret=app_secret,
                    token_path=token_path,
                )
                self.write_log("Schwab Market Data API client configured (paper execution active)")
            else:
                self.market_client = None
                self.write_log("Connected in offline/demo paper mode (no Schwab API credentials)")

            self.connected = True
            self.query_account()
            self.query_position()

    def close(self) -> None:
        """Close gateway session."""
        with self._lock:
            self.connected = False
            self.write_log("SchwabPaperGateway closed")

    def register_contract(
        self, symbol: str, name: str = "", exchange: Exchange = Exchange.SMART
    ) -> ContractData:
        """Register a US equity/ETF contract and push EVENT_CONTRACT."""
        contract: ContractData = ContractData(
            symbol=symbol,
            exchange=exchange,
            name=name or symbol,
            product=Product.EQUITY,
            size=1.0,
            pricetick=0.01,
            min_volume=1.0,
            history_data=True,
            gateway_name=self.gateway_name,
        )
        with self._lock:
            self.contracts[symbol] = contract
        self.on_contract(copy(contract))
        return contract

    def subscribe(self, req: SubscribeRequest) -> None:
        """Subscribe a symbol for tick updates."""
        with self._lock:
            self.subscribed.add(req.symbol)
            if req.symbol not in self.contracts:
                self.register_contract(req.symbol, exchange=req.exchange)

    def poll_schwab_quotes(self) -> list[TickData]:
        """Pull live quotes for subscribed symbols from Schwab Market Data API."""
        if self.market_client is None:
            return []
        with self._lock:
            symbols: list[str] = sorted(self.subscribed)
        ticks: list[TickData] = self.market_client.get_quotes(
            symbols, gateway_name=self.gateway_name
        )
        for tick in ticks:
            self.ingest_tick(tick)
        return ticks

    def ingest_tick(self, tick: TickData) -> None:
        """
        Feed a market tick into the paper broker, update mark prices,
        attempt fills on resting limit orders, and push VeighNa events.
        """
        with self._lock:
            if tick.symbol not in self.contracts:
                self.register_contract(tick.symbol, name=tick.name, exchange=tick.exchange)
            self.broker.update_price(tick.symbol, tick.last_price)
            self.on_tick(copy(tick))
            self._match_open_orders(tick.symbol, tick.last_price)
            if tick.symbol in self.broker.positions:
                self._push_position(tick.symbol)
                self.query_account()

    def ingest_bars(self, bars: list[BarData]) -> None:
        """Cache historical bars and update latest prices from the newest bar per symbol."""
        latest_by_symbol: dict[str, BarData] = {}
        with self._lock:
            for bar in bars:
                self.history_cache.setdefault(bar.symbol, []).append(bar)
                prev: BarData | None = latest_by_symbol.get(bar.symbol)
                if prev is None or bar.datetime >= prev.datetime:
                    latest_by_symbol[bar.symbol] = bar

        for symbol, bar in latest_by_symbol.items():
            tick: TickData = TickData(
                symbol=symbol,
                exchange=bar.exchange,
                datetime=bar.datetime,
                name=symbol,
                volume=bar.volume,
                last_price=bar.close_price,
                open_price=bar.open_price,
                high_price=bar.high_price,
                low_price=bar.low_price,
                pre_close=bar.open_price,
                bid_price_1=round(bar.close_price - 0.01, 2),
                ask_price_1=round(bar.close_price + 0.01, 2),
                gateway_name=self.gateway_name,
            )
            self.ingest_tick(tick)

    def send_order(self, req: OrderRequest) -> str:
        """Validate via RiskGuard and route order to local paper matching engine."""
        with self._lock:
            self._order_seq += 1
            orderid: str = f"SP-{self._order_seq:06d}"
            order: OrderData = req.create_order_data(orderid, self.gateway_name)
            order.datetime = datetime.now()

            ref_price: float = req.price if req.price > 0 else self.broker.last_prices.get(req.symbol, 0.0)
            risk_result: RiskCheckResult = self.risk_guard.check_order(
                req=req,
                reference_price=ref_price,
                portfolio_equity=self.broker.get_equity(),
                current_position_qty=self.broker.get_position_qty(req.symbol),
            )

            if not risk_result.allowed:
                order.status = Status.REJECTED
                self.broker.all_orders[orderid] = order
                self.on_order(copy(order))
                self.write_log(f"Order {orderid} ({req.symbol}) REJECTED by RiskGuard: {risk_result.reason}")
                return order.vt_orderid

            if not self.risk_config.paper_mode:
                order.status = Status.REJECTED
                self.broker.all_orders[orderid] = order
                self.on_order(copy(order))
                self.write_log(
                    f"Order {orderid} blocked: live Schwab order POST is intentionally disabled "
                    "in SchwabPaperGateway. Review and enable a dedicated live adapter only after "
                    "extended paper validation."
                )
                return order.vt_orderid

            order.status = Status.NOTTRADED
            self.broker.open_orders[orderid] = order
            self.broker.all_orders[orderid] = order
            self.on_order(copy(order))

            market_price: float = self.broker.last_prices.get(req.symbol, ref_price)
            can_fill, fill_price = self.broker.can_fill(order, market_price)
            if can_fill:
                self._fill_order(order, fill_price)
            else:
                self.query_account()

            return order.vt_orderid

    def cancel_order(self, req: CancelRequest) -> None:
        """Cancel a resting paper order."""
        with self._lock:
            order: OrderData | None = self.broker.open_orders.pop(req.orderid, None)
            if order is None:
                self.write_log(f"Cancel ignored: order {req.orderid} is not open")
                return
            order.status = Status.CANCELLED
            self.on_order(copy(order))
            self.query_account()

    def query_account(self) -> None:
        """Emit current paper AccountData snapshot."""
        with self._lock:
            account: AccountData = AccountData(
                accountid=self.account_id,
                balance=round(self.broker.get_equity(), 2),
                frozen=round(self.broker.get_frozen_cash(), 2),
                gateway_name=self.gateway_name,
            )
        self.on_account(account)

    def query_position(self) -> None:
        """Emit current paper PositionData snapshots."""
        with self._lock:
            symbols: list[str] = list(self.broker.positions.keys())
        for symbol in symbols:
            self._push_position(symbol)

    def query_history(self, req: HistoryRequest) -> list[BarData]:
        """Fetch historical bars from Schwab Market Data API or local cache."""
        if self.market_client is not None:
            end_dt: datetime = req.end or datetime.now()
            return self.market_client.get_price_history(
                symbol=req.symbol,
                start=req.start,
                end=end_dt,
                gateway_name=self.gateway_name,
            )

        with self._lock:
            cached: list[BarData] = self.history_cache.get(req.symbol, [])
            end_dt = req.end or datetime.max
            return [
                bar for bar in cached if req.start <= bar.datetime <= end_dt
            ]

    def _match_open_orders(self, symbol: str, market_price: float) -> None:
        open_for_symbol: list[OrderData] = [
            o for o in self.broker.open_orders.values() if o.symbol == symbol
        ]
        for order in open_for_symbol:
            can_fill, fill_price = self.broker.can_fill(order, market_price)
            if can_fill:
                self._fill_order(order, fill_price)

    def _fill_order(self, order: OrderData, fill_price: float) -> None:
        self._trade_seq += 1
        trade_id: str = f"TRD-{self._trade_seq:06d}"
        trade: TradeData | None = self.broker.execute_fill(order, fill_price, trade_id)
        self.on_order(copy(order))
        if trade is None:
            self.write_log(
                f"Paper order {order.orderid} ({order.symbol}) rejected during execution "
                "(insufficient cash or shares)"
            )
            return
        self.on_trade(copy(trade))
        self._push_position(order.symbol, exchange=order.exchange)
        self.query_account()

    def _push_position(
        self, symbol: str, exchange: Exchange = Exchange.SMART
    ) -> None:
        pos: PaperPosition | None = self.broker.positions.get(symbol)
        if pos is None:
            pos_data: PositionData = PositionData(
                symbol=symbol,
                exchange=exchange,
                direction=Direction.LONG,
                volume=0.0,
                frozen=0.0,
                price=0.0,
                pnl=0.0,
                yd_volume=0.0,
                gateway_name=self.gateway_name,
            )
        else:
            pos_data = PositionData(
                symbol=pos.symbol,
                exchange=pos.exchange,
                direction=Direction.LONG,
                volume=pos.volume,
                frozen=0.0,
                price=round(pos.avg_price, 4),
                pnl=round(self.broker.get_unrealized_pnl(symbol), 2),
                yd_volume=pos.volume,
                gateway_name=self.gateway_name,
            )
        self.on_position(pos_data)
