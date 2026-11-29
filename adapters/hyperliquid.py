"""标准 Hyperliquid 永续行情适配器（非 HIP-3 Entropy；仅公开 info API）。"""

import httpx

from adapters.base import MarketDataAdapter, TF_MS, filter_closed_candles
from core.models import Candle, FundingEvent, Timeframe

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HL_RECENT_15M_LIMIT = 5000  # 官方 candleSnapshot 15m 公开历史约只保留最近 5000 根


class HyperliquidPerpAdapter(MarketDataAdapter):
    venue = "hyperliquid"

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(timeout=15.0)

    async def fetch_candles(
        self, symbol: str, timeframe: Timeframe, start_ms: int, end_ms: int
    ) -> list[Candle]:
        expected_bars = max(0, (end_ms - start_ms) // TF_MS[timeframe])
        if timeframe == "15m" and expected_bars > HL_RECENT_15M_LIMIT:
            print(
                f"[Hyperliquid Warn] 请求 {expected_bars} 根 15m K线，超过公开接口约 "
                f"{HL_RECENT_15M_LIMIT} 根保留上限，仅返回交易所可提供的最近区间。"
            )

        payload = {
            "type": "candleSnapshot",
            "req": {
                "coin": symbol.upper(),  # 标准永续不带 HIP-3 部署方前缀
                "interval": timeframe,
                "startTime": start_ms,
                "endTime": end_ms,
            },
        }
        resp = await self._client.post(HL_INFO_URL, json=payload)
        resp.raise_for_status()
        raw = resp.json()

        candles: list[Candle] = []
        for item in raw:
            candles.append(
                Candle(
                    venue=self.venue,
                    symbol=symbol.upper(),
                    timeframe=timeframe,
                    open_time_ms=int(item["t"]),
                    close_time_ms=int(item["T"]),
                    open=float(item["o"]),
                    high=float(item["h"]),
                    low=float(item["l"]),
                    close=float(item["c"]),
                    volume=float(item["v"]),
                )
            )
        return filter_closed_candles(candles)

    async def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> list[FundingEvent]:
        events: list[FundingEvent] = []
        cursor = start_ms
        while cursor < end_ms:
            payload = {
                "type": "fundingHistory",
                "coin": symbol.upper(),
                "startTime": cursor,
                "endTime": end_ms,
            }
            resp = await self._client.post(HL_INFO_URL, json=payload)
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            for item in batch:
                events.append(
                    FundingEvent(
                        venue=self.venue,
                        symbol=symbol.upper(),
                        timestamp_ms=int(item["time"]),
                        rate=float(item["fundingRate"]),
                    )
                )
            last_ts = int(batch[-1]["time"])
            if last_ts <= cursor or len(batch) < 500:
                break
            cursor = last_ts + 1
        return events
