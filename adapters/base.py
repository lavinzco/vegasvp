"""行情适配器基类与未收盘棒强过滤。"""

import time
from abc import ABC, abstractmethod

from core.models import Candle, FundingEvent, Timeframe

TF_MS: dict[Timeframe, int] = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}


def filter_closed_candles(candles: list[Candle], now_ms: int | None = None) -> list[Candle]:
    """适配器硬约束：丢弃所有未收盘的当前棒，按开盘时间升序去重。"""
    cutoff = now_ms if now_ms is not None else int(time.time() * 1000)
    closed = [c for c in candles if c.close_time_ms <= cutoff]
    dedup = {c.open_time_ms: c for c in closed}
    return [dedup[k] for k in sorted(dedup)]


class MarketDataAdapter(ABC):
    venue: str

    @abstractmethod
    async def fetch_candles(
        self, symbol: str, timeframe: Timeframe, start_ms: int, end_ms: int
    ) -> list[Candle]:
        """拉取已收盘的统一格式 K 线。"""

    @abstractmethod
    async def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> list[FundingEvent]:
        """拉取小时资金费历史。"""
