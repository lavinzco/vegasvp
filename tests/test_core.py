"""核心因果约束、空头 LVN、Lighter Schema 校验、撮合器与回测循环离线单测。"""

import unittest
import numpy as np

from adapters.base import filter_closed_candles
from adapters.lighter import parse_lighter_candles_payload
from config import StrategyConfig, VENUE_PROFILES
from core.indicators import VolumeProfileSnapshot, is_lvn_zone
from core.models import Candle, IntentType, OrderIntent, OrderType
from core.risk import PositionState
from core.strategy import MultiTimeframeStrategy
from paper.matcher import PaperMatcher
from runner import PaperEngine


class TestCoreAndAdapters(unittest.TestCase):
    def test_lvn_direction_short_vs_long(self):
        edges = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0])
        vols = np.array([1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
        vp = VolumeProfileSnapshot(edges, vols, poc=104.5, vah=106.0, val=103.0, mean_bin_vol=float(vols.mean()))
        self.assertTrue(is_lvn_zone(vp, 102.5, "SHORT", scan_bins=3, lvn_ratio_threshold=0.35))
        self.assertFalse(is_lvn_zone(vp, 102.5, "LONG", scan_bins=3, lvn_ratio_threshold=0.35))

    def test_drop_unclosed_bar(self):
        c1 = Candle("hyperliquid", "BTC", "15m", 1000, 2000, 100, 101, 99, 100, 10)
        c2 = Candle("hyperliquid", "BTC", "15m", 2000, 3000, 100, 102, 100, 101, 10)
        res = filter_closed_candles([c1, c2], now_ms=2500)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].close_time_ms, 2000)

    def test_lighter_candles_schema_validation(self):
        good = {"c": [{"t": 1700000000, "o": "100", "h": "105", "l": "99", "c": "104", "v": "12.5", "V": "1250"}]}
        bars = parse_lighter_candles_payload(good, "BTC", "15m")
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].open_time_ms, 1700000000_000)
        self.assertEqual(bars[0].volume, 12.5)

        bad_old = {"candlesticks": [{"timestamp": 1700000000, "volume0": "10"}]}
        with self.assertRaises(ValueError):
            parse_lighter_candles_payload(bad_old, "BTC", "15m")

    def test_lighter_premium_official_params(self):
        p = VENUE_PROFILES["lighter_premium"]
        self.assertAlmostEqual(p.maker_fee, 0.00004)
        self.assertAlmostEqual(p.taker_fee, 0.00028)
        self.assertEqual(p.taker_cancel_delay_ms, 140)

    def test_ioc_enforces_limit_price_and_post_only_volume_cap(self):
        matcher = PaperMatcher(VENUE_PROFILES["lighter_standard"])
        # IOC limit_price 设得极紧，加 300ms 延迟滑点后超价 -> EXPIRED
        ioc_tight = OrderIntent("i1", "BTC", "LONG", "OPEN", IntentType.ENTRY_BREAKOUT, OrderType.IOC, 100.01, 1.0, 2000)
        bar = Candle("lighter", "BTC", "15m", 2000, 3000, 100.0, 101.0, 99.0, 100.5, volume=10.0)
        f = matcher.match_on_next_bar(ioc_tight, bar)
        self.assertEqual(f.status, "EXPIRED")

        # Post-Only 同样受 15% 成交量占比上限限制（10 * 0.15 = 1.5）
        po = OrderIntent("i2", "BTC", "LONG", "OPEN", IntentType.ENTRY_PULLBACK, OrderType.POST_ONLY, 99.5, 5.0, 2000)
        f_po = matcher.match_on_next_bar(po, bar)
        self.assertEqual(f_po.status, "PARTIAL")
        self.assertAlmostEqual(f_po.fill_qty, 1.5)

    def test_bracket_conservative_sl_over_tp_and_partial_close_carry(self):
        engine = PaperEngine(StrategyConfig(), VENUE_PROFILES["hyperliquid_perp"], initial_cash=10_000.0)
        # 构造已有仓位，棒内同时触及止损(98)与止盈(105) -> 保守判止损，且 volume=10 只能平 1.5，剩余 0.5 自动续单
        engine.ledger.position = PositionState("BTC", "LONG", qty=2.0, entry_price=100.0, stop_price=98.0, take_profit_price=105.0, peak_price=100.0)
        b1 = Candle("hyperliquid", "BTC", "15m", 1000, 2000, 100.0, 106.0, 97.0, 104.0, volume=10.0)
        b2 = Candle("hyperliquid", "BTC", "15m", 2000, 3000, 104.0, 105.0, 103.0, 104.0, volume=100.0)
        engine.run_backtest([], [b1, b2], [])

        # 第一笔是止损 PARTIAL(1.5)，第二笔是自动续单 FILLED(0.5)，最终空仓
        self.assertEqual(len(engine.ledger.fills), 2)
        self.assertTrue(engine.ledger.fills[0].intent_id.startswith("sl_"))
        self.assertEqual(engine.ledger.fills[0].status, "PARTIAL")
        self.assertAlmostEqual(engine.ledger.fills[0].fill_qty, 1.5)
        self.assertEqual(engine.ledger.fills[1].status, "FILLED")
        self.assertAlmostEqual(engine.ledger.fills[1].fill_qty, 0.5)
        self.assertIsNone(engine.ledger.position)

    def test_post_only_entry_bar_no_same_bar_sl_tp(self):
        engine = PaperEngine(StrategyConfig(), VENUE_PROFILES["hyperliquid_perp"], initial_cash=10_000.0)
        engine.pending_intent = OrderIntent("pb1", "BTC", "LONG", "OPEN", IntentType.ENTRY_PULLBACK, OrderType.POST_ONLY, 99.0, 1.0, 1000)
        # 该棒最低 95（远低于 99*0.988 止损价），但因为是本棒刚开仓，严禁同棒触发止损
        b1 = Candle("hyperliquid", "BTC", "15m", 1000, 2000, 100.0, 101.0, 95.0, 100.0, volume=100.0)
        engine.run_backtest([], [b1], [])
        self.assertEqual(len(engine.ledger.fills), 1)
        self.assertIsNotNone(engine.ledger.position)

    def test_vegas_neutral_closes_position(self):
        cfg = StrategyConfig(vegas_fast=2, vegas_slow_1=3, vegas_slow_2=4, close_on_vegas_neutral=True)
        strat = MultiTimeframeStrategy(cfg)
        strat.vegas_4h.bars_seen = 10
        strat.vegas_4h.ema_fast = 100.0
        strat.vegas_4h.ema_s1 = 99.0
        strat.vegas_4h.ema_s2 = 101.0  # fast 落在通道内 -> 中性 (None)
        pos = PositionState("BTC", "LONG", 1.0, 100.0, 98.0, 105.0, peak_price=100.0)
        bar = Candle("hyperliquid", "BTC", "15m", 1000, 2000, 100.0, 101.0, 99.0, 100.0, 50.0)
        intent = strat.on_15m_bar_closed(bar, pos, equity=10_000.0)
        self.assertIsNotNone(intent)
        self.assertEqual(intent.action, "CLOSE")
        self.assertEqual(intent.order_type, OrderType.MARKET)
        self.assertEqual(intent.reason, "4h_vegas_neutral")


if __name__ == "__main__":
    unittest.main()
