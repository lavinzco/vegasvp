"""场所无关的统一数据契约（Candle / FundingEvent / TradeTick / OrderIntent / Fill）。"""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

Timeframe = Literal["15m", "1h", "4h"]
Side = Literal["LONG", "SHORT"]


@dataclass(frozen=True)
class Candle:
    venue: str
    symbol: str           # 统一基础符号，如 "BTC" / "ETH"
    timeframe: Timeframe
    open_time_ms: int
    close_time_ms: int    # 必须是已收盘时间（strictly <= now）
    open: float
    high: float
    low: float
    close: float
    volume: float         # 基础币种成交量（单场所内统一）


@dataclass(frozen=True)
class FundingEvent:
    venue: str
    symbol: str
    timestamp_ms: int     # 整点结算时间（ms）
    rate: float           # 单小时资金费率（正值=多头付空头）


@dataclass(frozen=True)
class TradeTick:
    """可选逐笔接口（本阶段 VP 暂不依赖）。"""
    venue: str
    symbol: str
    timestamp_ms: int
    price: float
    size: float
    side: Literal["BUY", "SELL"]


class IntentType(str, Enum):
    ENTRY_PULLBACK = "ENTRY_PULLBACK"   # 回踩挂单 -> Post-Only
    ENTRY_BREAKOUT = "ENTRY_BREAKOUT"   # 真空突破 -> IOC（带 limit_price 保护）
    TAKE_PROFIT = "TAKE_PROFIT"         # 止盈
    TRAILING_STOP = "TRAILING_STOP"     # 移动止损
    CLOSE = "CLOSE"                     # 趋势反转 / 中性 / 残仓平仓


class OrderType(str, Enum):
    POST_ONLY = "POST_ONLY"
    IOC = "IOC"
    MARKET = "MARKET"                   # 止损、趋势反转/中性、残仓平仓等无保护市价单


@dataclass(frozen=True)
class OrderIntent:
    intent_id: str
    symbol: str
    side: Side                          # 持仓方向（OPEN 为目标方向；CLOSE 为被平仓位方向）
    action: Literal["OPEN", "CLOSE"]
    intent_type: IntentType
    order_type: OrderType
    limit_price: float                  # POST_ONLY 为挂单价；IOC 为保护限价；MARKET 为参考价
    qty: float
    signal_bar_close_ms: int            # 产生信号的 K 线收盘时间，撮合器禁止同棒成交
    reason: str = ""


@dataclass(frozen=True)
class Fill:
    intent_id: str
    symbol: str
    side: Side
    action: Literal["OPEN", "CLOSE"]
    order_type: OrderType
    fill_price: float
    fill_qty: float
    requested_qty: float
    fee: float
    slippage_bps: float
    timestamp_ms: int
    status: Literal["FILLED", "PARTIAL", "REJECTED_POST_ONLY", "EXPIRED"]
