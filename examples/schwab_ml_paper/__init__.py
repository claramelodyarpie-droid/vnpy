"""
Quantitative ML + Paper-Mode Charles Schwab / thinkorswim integration for VeighNa.
"""

from .ml_pipeline import (
    DEFAULT_US_UNIVERSE,
    MLPipelineResult,
    UsEquityFactorDataset,
    bars_to_alpha_df,
    compute_target_weights,
    generate_synthetic_us_bars,
    train_and_score,
)
from .risk_guard import LIVE_TRADING_CONFIRMATION, RiskCheckResult, RiskConfig, RiskGuard
from .schwab_gateway import PaperBrokerState, SchwabMarketDataClient, SchwabPaperGateway

__all__ = [
    "DEFAULT_US_UNIVERSE",
    "LIVE_TRADING_CONFIRMATION",
    "MLPipelineResult",
    "PaperBrokerState",
    "RiskCheckResult",
    "RiskConfig",
    "RiskGuard",
    "SchwabMarketDataClient",
    "SchwabPaperGateway",
    "UsEquityFactorDataset",
    "bars_to_alpha_df",
    "compute_target_weights",
    "generate_synthetic_us_bars",
    "train_and_score",
]
