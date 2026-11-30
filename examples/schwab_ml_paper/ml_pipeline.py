"""
Quantitative ML alpha pipeline built on vnpy.alpha (LightGBM / Lasso)
for US equities & ETFs.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
import math
import random

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from vnpy.alpha import AlphaDataset, AlphaModel, Segment
from vnpy.alpha.dataset.processor import (
    process_cs_norm,
    process_drop_na,
    process_fill_na,
    process_replace_inf,
)
from vnpy.alpha.model.models.lasso_model import LassoModel
from vnpy.alpha.model.models.lgb_model import LgbModel
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

DEFAULT_US_UNIVERSE: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "JPM",
    "XOM",
    "SPY",
    "QQQ",
)


@dataclass
class MLPipelineResult:
    """Output of training and scoring a quantitative ML alpha model."""

    model_name: str
    scored_df: pl.DataFrame
    latest_date: datetime
    latest_scores: dict[str, float]
    test_rank_ic: float
    target_weights: dict[str, float]


def generate_synthetic_us_bars(
    symbols: tuple[str, ...] = DEFAULT_US_UNIVERSE,
    n_days: int = 420,
    start_date: datetime = datetime(2024, 1, 2),
    seed: int = 42,
) -> list[BarData]:
    """
    Generate deterministic multi-asset daily OHLCV bars with realistic
    cross-sectional momentum + mean-reversion + market beta structure so the
    ML pipeline can be verified offline without Schwab credentials.
    """
    rng: random.Random = random.Random(seed)
    np_rng: np.random.Generator = np.random.default_rng(seed)

    # Generate trading dates (Mon-Fri)
    dates: list[datetime] = []
    cur: datetime = start_date
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    market_returns: np.ndarray = np_rng.normal(0.0004, 0.009, size=n_days)
    base_prices: dict[str, float] = {
        "AAPL": 185.0,
        "MSFT": 380.0,
        "NVDA": 95.0,
        "AMZN": 165.0,
        "GOOGL": 145.0,
        "META": 420.0,
        "JPM": 175.0,
        "XOM": 105.0,
        "SPY": 490.0,
        "QQQ": 420.0,
    }

    bars: list[BarData] = []
    for idx, symbol in enumerate(symbols):
        price: float = base_prices.get(symbol, 100.0 + idx * 15.0)
        beta: float = 0.8 + (idx % 5) * 0.15
        vol_scale: float = 0.011 + (idx % 4) * 0.004
        prev_ret: float = 0.0
        regime_phase: float = idx * 0.7

        for t, dt in enumerate(dates):
            # Mild persistent trend + short-term mean reversion + market factor
            regime_drift: float = 0.0012 * math.sin(t / 35.0 + regime_phase)
            reversion: float = -0.12 * prev_ret
            idio: float = float(np_rng.normal(regime_drift + reversion, vol_scale))
            ret: float = beta * float(market_returns[t]) + idio
            ret = max(min(ret, 0.12), -0.12)

            open_p: float = round(price * (1.0 + rng.gauss(0.0, 0.002)), 2)
            close_p: float = round(max(1.0, price * (1.0 + ret)), 2)
            spread: float = abs(close_p - open_p) + price * abs(rng.gauss(0.004, 0.002))
            high_p: float = round(max(open_p, close_p) + spread * 0.6, 2)
            low_p: float = round(max(0.5, min(open_p, close_p) - spread * 0.6), 2)
            volume: float = float(
                int((1_500_000 + idx * 250_000) * (1.0 + abs(ret) * 25.0 + rng.uniform(0.0, 0.5)))
            )

            bars.append(
                BarData(
                    symbol=symbol,
                    exchange=Exchange.SMART,
                    datetime=dt,
                    interval=Interval.DAILY,
                    open_price=open_p,
                    high_price=high_p,
                    low_price=low_p,
                    close_price=close_p,
                    volume=volume,
                    turnover=round(close_p * volume, 2),
                    open_interest=0.0,
                    gateway_name="SCHWAB_PAPER",
                )
            )
            prev_ret = ret
            price = close_p

    return bars


def bars_to_alpha_df(bars: list[BarData]) -> pl.DataFrame:
    """Convert VeighNa BarData list into the Polars DataFrame schema expected by vnpy.alpha."""
    rows: list[dict[str, object]] = []
    for bar in bars:
        vwap: float = bar.turnover / bar.volume if bar.volume > 0 else bar.close_price
        rows.append(
            {
                "datetime": bar.datetime,
                "vt_symbol": bar.vt_symbol,
                "open": bar.open_price,
                "high": bar.high_price,
                "low": bar.low_price,
                "close": bar.close_price,
                "volume": bar.volume,
                "turnover": bar.turnover,
                "open_interest": bar.open_interest,
                "vwap": vwap,
            }
        )
    return pl.DataFrame(rows).sort(["datetime", "vt_symbol"])


class UsEquityFactorDataset(AlphaDataset):
    """
    Fast quantitative factor set for US equities/ETFs built on vnpy.alpha's
    expression engine (momentum, mean reversion, volatility, candlestick, volume).
    """

    def __init__(
        self,
        df: pl.DataFrame,
        train_period: tuple[str, str],
        valid_period: tuple[str, str],
        test_period: tuple[str, str],
        forward_horizon: int = 5,
    ) -> None:
        super().__init__(
            df=df,
            train_period=train_period,
            valid_period=valid_period,
            test_period=test_period,
        )

        # Candlestick structure
        self.add_feature("kmid", "(close - open) / (open + 1e-12)")
        self.add_feature("klen", "(high - low) / (open + 1e-12)")
        self.add_feature("ksft", "(close * 2 - high - low) / (high - low + 1e-12)")

        # Multi-horizon momentum, trend, volatility, and volume-price signals
        for w in (5, 10, 20, 60):
            self.add_feature(f"roc_{w}", f"close / ts_delay(close, {w}) - 1")
            self.add_feature(f"ma_ratio_{w}", f"ts_mean(close, {w}) / (close + 1e-12) - 1")
            self.add_feature(f"vol_{w}", f"ts_std(close, {w}) / (close + 1e-12)")
            self.add_feature(f"vma_{w}", f"volume / (ts_mean(volume, {w}) + 1e-12)")
            self.add_feature(f"pv_corr_{w}", f"ts_corr(close, ts_log(volume + 1), {w})")

        # Forward N-day return target
        self.set_label(f"ts_delay(close, -{forward_horizon}) / close - 1")

        # Inference and learning preprocessors (upstream add_processor annotates -> None)
        self.add_processor("infer", process_replace_inf)  # type: ignore[arg-type]
        self.add_processor("infer", partial(process_cs_norm, method="zscore"))  # type: ignore[arg-type]
        self.add_processor("infer", partial(process_fill_na, fill_value=0.0, fill_label=False))  # type: ignore[arg-type]
        self.add_processor("learn", partial(process_drop_na, names=["label"]))  # type: ignore[arg-type]


def compute_target_weights(
    latest_scores: dict[str, float],
    top_k: int = 4,
    max_weight: float = 0.25,
    cash_buffer: float = 0.05,
) -> dict[str, float]:
    """
    Convert latest ML alpha scores into long-only risk-capped target portfolio weights.
    """
    if top_k <= 0 or not latest_scores:
        return {}

    ranked: list[tuple[str, float]] = sorted(
        latest_scores.items(), key=lambda kv: kv[1], reverse=True
    )
    selected: list[tuple[str, float]] = ranked[:top_k]
    if not selected:
        return {}

    investable: float = max(0.0, min(1.0, 1.0 - cash_buffer))
    raw_weight: float = min(max_weight, investable / len(selected))
    return {vt_symbol: round(raw_weight, 4) for vt_symbol, _ in selected}


def _compute_rank_ic(scored_df: pl.DataFrame) -> float:
    """Compute mean daily cross-sectional Spearman Rank IC on non-null labels."""
    valid_df: pl.DataFrame = (
        scored_df.with_columns(pl.col("label").fill_nan(None))
        .drop_nulls(subset=["signal", "label"])
    )
    if valid_df.is_empty():
        return 0.0

    ics: list[float] = []
    for _, group in valid_df.group_by("datetime", maintain_order=True):
        if group.height < 3:
            continue
        sig: np.ndarray = group["signal"].to_numpy()
        lbl: np.ndarray = group["label"].to_numpy()
        if np.std(sig) == 0 or np.std(lbl) == 0:
            continue
        corr = spearmanr(sig, lbl).statistic
        if corr is not None and not math.isnan(float(corr)):
            ics.append(float(corr))

    return float(np.mean(ics)) if ics else 0.0


def train_and_score(
    df: pl.DataFrame,
    model_type: str = "lgb",
    top_k: int = 4,
    max_weight: float = 0.25,
    cash_buffer: float = 0.05,
    seed: int = 42,
) -> MLPipelineResult:
    """
    Split the dataset chronologically into 60% train / 20% valid / 20% test,
    compute vnpy.alpha factors, train LgbModel or LassoModel, and generate
    out-of-sample rebalance weights.
    """
    unique_dates: list[datetime] = sorted(df["datetime"].unique().to_list())
    if len(unique_dates) < 100:
        raise ValueError(
            f"Need at least 100 trading days for factor warm-up and splits (got {len(unique_dates)})"
        )

    n: int = len(unique_dates)
    train_end_idx: int = int(n * 0.60)
    valid_end_idx: int = int(n * 0.80)

    train_period: tuple[str, str] = (
        unique_dates[0].strftime("%Y-%m-%d"),
        unique_dates[train_end_idx - 1].strftime("%Y-%m-%d"),
    )
    valid_period: tuple[str, str] = (
        unique_dates[train_end_idx].strftime("%Y-%m-%d"),
        unique_dates[valid_end_idx - 1].strftime("%Y-%m-%d"),
    )
    test_period: tuple[str, str] = (
        unique_dates[valid_end_idx].strftime("%Y-%m-%d"),
        unique_dates[-1].strftime("%Y-%m-%d"),
    )

    dataset: UsEquityFactorDataset = UsEquityFactorDataset(
        df=df,
        train_period=train_period,
        valid_period=valid_period,
        test_period=test_period,
    )
    dataset.prepare_data(max_workers=2)
    dataset.process_data()

    model: AlphaModel
    if model_type == "lgb":
        model = LgbModel(
            learning_rate=0.05,
            num_leaves=15,
            num_boost_round=120,
            early_stopping_rounds=20,
            log_evaluation_period=0,
            seed=seed,
        )
    elif model_type == "lasso":
        model = LassoModel(alpha=0.001, max_iter=2000, random_state=seed)
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'lgb' or 'lasso'.")

    model.fit(dataset)
    preds: np.ndarray = model.predict(dataset, Segment.TEST)

    test_infer: pl.DataFrame = dataset.fetch_infer(Segment.TEST).sort(["datetime", "vt_symbol"])
    scored_df: pl.DataFrame = test_infer.select(["datetime", "vt_symbol", "label"]).with_columns(
        pl.Series("signal", preds)
    )

    latest_date: datetime = scored_df["datetime"].max()  # type: ignore[assignment]
    latest_slice: pl.DataFrame = scored_df.filter(pl.col("datetime") == latest_date).sort(
        "signal", descending=True
    )
    latest_scores: dict[str, float] = {
        str(row["vt_symbol"]): float(row["signal"])
        for row in latest_slice.iter_rows(named=True)
    }

    target_weights: dict[str, float] = compute_target_weights(
        latest_scores=latest_scores,
        top_k=top_k,
        max_weight=max_weight,
        cash_buffer=cash_buffer,
    )

    return MLPipelineResult(
        model_name=model_type,
        scored_df=scored_df,
        latest_date=latest_date,
        latest_scores=latest_scores,
        test_rank_ic=_compute_rank_ic(scored_df),
        target_weights=target_weights,
    )
