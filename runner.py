"""历史回测与实时已收盘棒纸面跟盘统一入口（仅纸面撮合，不签名、不发真实订单）。"""

import asyncio
import time

from adapters.base import MarketDataAdapter, TF_MS
from adapters.hyperliquid import HyperliquidPerpAdapter
from adapters.lighter import LighterAdapter
from config import StrategyConfig, VENUE_PROFILES, VenueProfile
from core.models import Candle, FundingEvent, IntentType, OrderIntent, OrderType
from core.strategy import MultiTimeframeStrategy
from paper.ledger import PaperLedger
from paper.matcher import PaperMatcher


class PaperEngine:
    def __init__(
        self,
        cfg: StrategyConfig,
        profile: VenueProfile,
        initial_cash: float = 10_000.0,
    ) -> None:
        self.strategy = MultiTimeframeStrategy(cfg)
        self.matcher = PaperMatcher(profile)
        self.ledger = PaperLedger(cash=initial_cash)
        self.pending_intent: OrderIntent | None = None
        self._bracket_seq = 0

    def run_backtest(
        self,
        bars_4h: list[Candle],
        bars_15m: list[Candle],
        fundings: list[FundingEvent],
    ) -> PaperLedger:
        i4 = 0
        ifund = 0

        for bar in bars_15m:
            # 1) 推进所有收盘时间 <= 当前 15m 棒开盘时间的 4H 棒
            while i4 < len(bars_4h) and bars_4h[i4].close_time_ms <= bar.open_time_ms:
                self.strategy.on_4h_bar_closed(bars_4h[i4])
                i4 += 1

            opened_this_bar = False
            carry_close_intent: OrderIntent | None = None

            # 2) 撮合上一棒产出的意图（严格下一棒撮合）
            if self.pending_intent is not None:
                fill = self.matcher.match_on_next_bar(self.pending_intent, bar)
                self.ledger.apply_fill(fill, self.strategy.risk)
                if fill.action == "OPEN" and fill.fill_qty > 0:
                    opened_this_bar = True
                elif fill.action == "CLOSE" and self.ledger.position is not None:
                    # 部分平仓未清完 -> 自动续挂下一棒市价平仓，防止残仓丢失
                    carry_close_intent = OrderIntent(
                        intent_id=f"{self.pending_intent.intent_id}_rem",
                        symbol=bar.symbol,
                        side=self.ledger.position.side,
                        action="CLOSE",
                        intent_type=IntentType.CLOSE,
                        order_type=OrderType.MARKET,
                        limit_price=bar.close,
                        qty=self.ledger.position.qty,
                        signal_bar_close_ms=bar.close_time_ms,
                        reason="partial_close_remainder",
                    )
                self.pending_intent = None

            # 3) 对非本棒刚开出的持仓检查棒内条件单（同棒双触保守判止损）
            if self.ledger.position is not None and not opened_this_bar and carry_close_intent is None:
                self._bracket_seq += 1
                b_fill = self.matcher.match_resting_bracket(self.ledger.position, bar, self._bracket_seq)
                if b_fill is not None:
                    self.ledger.apply_fill(b_fill, self.strategy.risk)
                    if self.ledger.position is not None:
                        carry_close_intent = OrderIntent(
                            intent_id=f"{b_fill.intent_id}_rem",
                            symbol=bar.symbol,
                            side=self.ledger.position.side,
                            action="CLOSE",
                            intent_type=IntentType.CLOSE,
                            order_type=OrderType.MARKET,
                            limit_price=bar.close,
                            qty=self.ledger.position.qty,
                            signal_bar_close_ms=bar.close_time_ms,
                            reason="bracket_partial_remainder",
                        )

            # 4) 若本棒结束后仍持仓（且非本棒刚开仓），在收盘后更新移动止损供下一棒使用
            if self.ledger.position is not None and not opened_this_bar:
                self.strategy.risk.update_trailing_stop_on_close(self.ledger.position, bar)

            # 5) 结算落在本棒时间内的每小时资金费
            while ifund < len(fundings) and fundings[ifund].timestamp_ms <= bar.close_time_ms:
                if fundings[ifund].timestamp_ms >= bar.open_time_ms:
                    self.ledger.apply_funding(fundings[ifund], bar.close)
                ifund += 1

            # 6) 冻结特征评估 + 推进特征；若有残仓平仓单则优先执行
            eq = self.ledger.mark_to_market_equity(bar.close)
            strat_intent = self.strategy.on_15m_bar_closed(bar, self.ledger.position, eq)
            self.pending_intent = carry_close_intent if carry_close_intent is not None else strat_intent
            self.ledger.record_equity(bar.close_time_ms, bar.close)

        return self.ledger

    async def run_live_paper(
        self,
        adapter: MarketDataAdapter,
        symbol: str,
        poll_sec: int = 15,
    ) -> None:
        """实时纸面跟盘：先拉取预热历史，之后只轮询新收盘的 4H / 15m 棒与资金费。"""
        now_ms = int(time.time() * 1000)
        bars_4h = await adapter.fetch_candles(symbol, "4h", now_ms - 200 * TF_MS["4h"], now_ms)
        bars_15m = await adapter.fetch_candles(symbol, "15m", now_ms - 350 * TF_MS["15m"], now_ms)
        fundings = await adapter.fetch_funding(symbol, now_ms - 350 * TF_MS["15m"], now_ms)

        self.run_backtest(bars_4h, bars_15m, fundings)
        last_4h_ts = bars_4h[-1].close_time_ms if bars_4h else 0
        last_15m_ts = bars_15m[-1].close_time_ms if bars_15m else 0
        last_fund_ts = fundings[-1].timestamp_ms if fundings else 0
        print(f"[LivePaper] 预热完成，当前权益={self.ledger.cash:.2f}，等待新收盘棒...")

        while True:
            await asyncio.sleep(poll_sec)
            now_ms = int(time.time() * 1000)
            new_4h = [b for b in await adapter.fetch_candles(symbol, "4h", last_4h_ts, now_ms) if b.close_time_ms > last_4h_ts]
            new_15m = [b for b in await adapter.fetch_candles(symbol, "15m", last_15m_ts, now_ms) if b.close_time_ms > last_15m_ts]
            new_fund = [f for f in await adapter.fetch_funding(symbol, last_fund_ts + 1, now_ms) if f.timestamp_ms > last_fund_ts]

            if new_15m:
                self.run_backtest(new_4h, new_15m, new_fund)
                if new_4h:
                    last_4h_ts = new_4h[-1].close_time_ms
                last_15m_ts = new_15m[-1].close_time_ms
                if new_fund:
                    last_fund_ts = new_fund[-1].timestamp_ms
                print(
                    f"[LivePaper] bar={last_15m_ts} equity={self.ledger.equity_curve[-1][1]:.2f} "
                    f"pos={self.ledger.position} fees={self.ledger.total_fees:.2f} funding={self.ledger.total_funding:.2f}"
                )


async def demo_backtest(profile_key: str = "hyperliquid_perp", symbol: str = "BTC") -> None:
    profile = VENUE_PROFILES[profile_key]
    adapter: MarketDataAdapter = (
        HyperliquidPerpAdapter() if profile.name == "hyperliquid" else LighterAdapter()
    )
    now_ms = int(time.time() * 1000)
    bars_4h = await adapter.fetch_candles(symbol, "4h", now_ms - 240 * TF_MS["4h"], now_ms)
    bars_15m = await adapter.fetch_candles(symbol, "15m", now_ms - 1000 * TF_MS["15m"], now_ms)
    fundings = await adapter.fetch_funding(symbol, now_ms - 1000 * TF_MS["15m"], now_ms)

    engine = PaperEngine(StrategyConfig(), profile, initial_cash=10_000.0)
    ledger = engine.run_backtest(bars_4h, bars_15m, fundings)
    print(
        f"[{profile_key}] fills={len(ledger.fills)} realized={ledger.realized_pnl:.2f} "
        f"fees={ledger.total_fees:.2f} funding={ledger.total_funding:.2f} final_cash={ledger.cash:.2f}"
    )


if __name__ == "__main__":
    asyncio.run(demo_backtest("hyperliquid_perp", "BTC"))
