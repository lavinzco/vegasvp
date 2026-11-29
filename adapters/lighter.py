"""Lighter 公开 REST 行情适配器（/api/v1/candles & /api/v1/fundings，分页 + 严格字段校验）。"""

from typing import Any

import httpx

from adapters.base import MarketDataAdapter, TF_MS, filter_closed_candles
from core.models import Candle, FundingEvent, Timeframe

LIGHTER_API = "https://mainnet.zklighter.elliot.ai/api/v1"
REQUIRED_CANDLE_KEYS = {"t", "o", "h", "l", "c", "v"}


def parse_lighter_candles_payload(
    payload: dict[str, Any],
    symbol: str,
    timeframe: Timeframe,
) -> list[Candle]:
    """严格按当前文档解析 c[] 中的 t,o,h,l,c,v,V；结构不符直接抛错，绝不静默产脏数据。"""
    rows = payload.get("c")
    if rows is None or not isinstance(rows, list):
        raise ValueError(f"Lighter /candles 缺少 'c' 数组，请先对照真实 JSON: {str(payload)[:300]}")
    if not rows:
        return []

    missing = REQUIRED_CANDLE_KEYS - set(rows[0].keys())
    if missing:
        raise ValueError(f"Lighter /candles 字段不匹配，缺少 {missing}，原始样例: {rows[0]}")

    step_ms = TF_MS[timeframe]
    candles: list[Candle] = []
    for item in rows:
        open_ts = int(item["t"])
        if open_ts < 10**12:
            open_ts *= 1000
        candles.append(
            Candle(
                venue="lighter",
                symbol=symbol.upper(),
                timeframe=timeframe,
                open_time_ms=open_ts,
                close_time_ms=open_ts + step_ms,
                open=float(item["o"]),
                high=float(item["h"]),
                low=float(item["l"]),
                close=float(item["c"]),
                volume=float(item["v"]),  # 基础币种量 v（计价量为 V）
            )
        )
    return candles


class LighterAdapter(MarketDataAdapter):
    venue = "lighter"

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(timeout=15.0)
        self._market_id_cache: dict[str, int] = {}

    async def _resolve_market_id(self, symbol: str) -> int:
        sym = symbol.upper()
        if sym in self._market_id_cache:
            return self._market_id_cache[sym]
        resp = await self._client.get(f"{LIGHTER_API}/orderBookDetails")
        resp.raise_for_status()
        for item in resp.json().get("order_book_details", []):
            raw_sym = str(item["symbol"]).upper().split("-")[0]
            self._market_id_cache[raw_sym] = int(item["market_id"])
        if sym not in self._market_id_cache:
            raise ValueError(f"Lighter 未找到标的: {symbol}")
        return self._market_id_cache[sym]

    async def fetch_candles(
        self, symbol: str, timeframe: Timeframe, start_ms: int, end_ms: int
    ) -> list[Candle]:
        market_id = await self._resolve_market_id(symbol)
        step_ms = TF_MS[timeframe]
        page_bars = 500
        cursor = start_ms
        all_candles: list[Candle] = []

        while cursor < end_ms:
            page_end = min(end_ms, cursor + page_bars * step_ms)
            params = {
                "market_id": market_id,
                "resolution": timeframe,
                "start_timestamp": cursor,
                "end_timestamp": page_end,
                "count_back": page_bars,
            }
            resp = await self._client.get(f"{LIGHTER_API}/candles", params=params)
            resp.raise_for_status()
            all_candles.extend(parse_lighter_candles_payload(resp.json(), symbol, timeframe))
            cursor = page_end + step_ms

        return filter_closed_candles(all_candles)

    async def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> list[FundingEvent]:
        market_id = await self._resolve_market_id(symbol)
        cursor = start_ms
        page_span_ms = 7 * 24 * 3600 * 1000  # 每页 7 天
        events: list[FundingEvent] = []

        while cursor < end_ms:
            page_end = min(end_ms, cursor + page_span_ms)
            params = {
                "market_id": market_id,
                "resolution": "1h",
                "start_timestamp": cursor,
                "end_timestamp": page_end,
                "count_back": 200,
            }
            resp = await self._client.get(f"{LIGHTER_API}/fundings", params=params)
            resp.raise_for_status()
            rows = resp.json().get("fundings", [])
            for item in rows:
                ts = int(item["timestamp"])
                if ts < 10**12:
                    ts *= 1000
                rate = float(item["rate"])
                if item.get("direction") == "short":
                    rate = -abs(rate)
                events.append(
                    FundingEvent(
                        venue=self.venue,
                        symbol=symbol.upper(),
                        timestamp_ms=ts,
                        rate=rate,
                    )
                )
            cursor = page_end + 1

        dedup = {e.timestamp_ms: e for e in events}
        return [dedup[k] for k in sorted(dedup)]
