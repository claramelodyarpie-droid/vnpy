"""
Deterministic pre-trade risk guard for paper and live Schwab order routing.
"""

from collections import deque
from dataclasses import dataclass
import time

from vnpy.trader.constant import Direction
from vnpy.trader.object import OrderRequest

LIVE_TRADING_CONFIRMATION: str = "I_UNDERSTAND_LIVE_TRADING"


@dataclass(frozen=True)
class RiskConfig:
    """Hard pre-trade risk limits enforced before any order is accepted."""

    paper_mode: bool = True
    confirm_live_trading: str = ""
    max_order_notional: float = 25_000.0
    max_position_pct: float = 0.25
    max_daily_loss_pct: float = 0.03
    max_orders_per_minute: int = 20
    allow_short_selling: bool = False
    allowed_symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class RiskCheckResult:
    """Outcome of a single pre-trade risk evaluation."""

    allowed: bool
    reason: str


class RiskGuard:
    """
    Stateful risk controller enforcing notional caps, position concentration,
    daily drawdown kill switch, order rate limits, and a live-trading safety lock.
    """

    def __init__(self, config: RiskConfig, starting_equity: float) -> None:
        self.config: RiskConfig = config
        self.starting_equity: float = starting_equity
        self.kill_switch_triggered: bool = False
        self.kill_switch_reason: str = ""
        self._order_timestamps: deque[float] = deque()
        self.audit_log: list[tuple[str, RiskCheckResult]] = []

    def is_live_allowed(self) -> bool:
        """
        Return True only when paper mode is explicitly disabled AND the
        confirmation phrase matches exactly.
        """
        return (
            not self.config.paper_mode
            and self.config.confirm_live_trading == LIVE_TRADING_CONFIRMATION
        )

    def check_live_safety_lock(self) -> RiskCheckResult:
        """Validate that live mode cannot be entered accidentally."""
        if self.config.paper_mode:
            return RiskCheckResult(True, "Paper mode active")

        if self.config.confirm_live_trading != LIVE_TRADING_CONFIRMATION:
            return RiskCheckResult(
                False,
                "Live trading blocked: set confirm_live_trading="
                f"'{LIVE_TRADING_CONFIRMATION}' to disable paper-mode safety lock",
            )

        return RiskCheckResult(True, "Live trading explicitly confirmed")

    def check_order(
        self,
        req: OrderRequest,
        reference_price: float,
        portfolio_equity: float,
        current_position_qty: float,
        now_ts: float | None = None,
    ) -> RiskCheckResult:
        """Validate an OrderRequest against all risk limits."""
        now: float = time.monotonic() if now_ts is None else now_ts

        result: RiskCheckResult = self._evaluate(
            req=req,
            reference_price=reference_price,
            portfolio_equity=portfolio_equity,
            current_position_qty=current_position_qty,
            now=now,
        )
        self.audit_log.append((req.symbol, result))
        if result.allowed:
            self._order_timestamps.append(now)
        return result

    def _evaluate(
        self,
        req: OrderRequest,
        reference_price: float,
        portfolio_equity: float,
        current_position_qty: float,
        now: float,
    ) -> RiskCheckResult:
        lock_check: RiskCheckResult = self.check_live_safety_lock()
        if not lock_check.allowed:
            return lock_check

        if self.kill_switch_triggered:
            return RiskCheckResult(
                False, f"Kill switch active: {self.kill_switch_reason}"
            )

        if self.starting_equity > 0:
            drawdown: float = (self.starting_equity - portfolio_equity) / self.starting_equity
            if drawdown >= self.config.max_daily_loss_pct:
                self.kill_switch_triggered = True
                self.kill_switch_reason = (
                    f"Daily drawdown {drawdown:.2%} reached limit "
                    f"{self.config.max_daily_loss_pct:.2%}"
                )
                return RiskCheckResult(False, f"Kill switch triggered: {self.kill_switch_reason}")

        if req.volume <= 0:
            return RiskCheckResult(False, f"Order volume must be positive (got {req.volume})")

        if reference_price <= 0:
            return RiskCheckResult(
                False, f"Invalid reference price for {req.symbol}: {reference_price}"
            )

        if self.config.allowed_symbols and req.symbol not in self.config.allowed_symbols:
            return RiskCheckResult(
                False, f"Symbol {req.symbol} is not in allowed_symbols whitelist"
            )

        # Rate limit check (sliding 60-second window)
        cutoff: float = now - 60.0
        while self._order_timestamps and self._order_timestamps[0] < cutoff:
            self._order_timestamps.popleft()
        if len(self._order_timestamps) >= self.config.max_orders_per_minute:
            return RiskCheckResult(
                False,
                f"Order rate limit exceeded ({self.config.max_orders_per_minute}/min)",
            )

        # Short-selling guard
        signed_qty: float = req.volume if req.direction == Direction.LONG else -req.volume
        projected_qty: float = current_position_qty + signed_qty
        if not self.config.allow_short_selling and projected_qty < -1e-9:
            return RiskCheckResult(
                False,
                f"Short selling disabled: selling {req.volume} exceeds holding {current_position_qty}",
            )

        # Single-order notional cap
        order_notional: float = req.volume * reference_price
        if order_notional > self.config.max_order_notional:
            return RiskCheckResult(
                False,
                f"Order notional ${order_notional:,.2f} exceeds max_order_notional "
                f"${self.config.max_order_notional:,.2f}",
            )

        # Position concentration cap (checked on buys/increases)
        if req.direction == Direction.LONG and portfolio_equity > 0:
            projected_value: float = abs(projected_qty) * reference_price
            projected_pct: float = projected_value / portfolio_equity
            if projected_pct > self.config.max_position_pct + 1e-9:
                return RiskCheckResult(
                    False,
                    f"Projected position weight {projected_pct:.2%} exceeds "
                    f"max_position_pct {self.config.max_position_pct:.2%}",
                )

        return RiskCheckResult(True, "OK")
