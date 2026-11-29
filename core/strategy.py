"""多周期策略状态机：严格冻结 t-1 特征，输出 OrderIntent（不直接撮合/下单）。"""

from collections import deque

from config import StrategyConfig
from core.indicators import (
    RollingVWAP,
    Vegas4HState,
    VolumeProfileSnapshot,
    build_volume_profile,
    is_lvn_zone,
)
from core.models import Candle, IntentType, OrderIntent, OrderType
from core.risk import PositionState, RiskManager


class MultiTimeframeStrategy:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg
        self.vegas_4h = Vegas4HState(cfg.vegas_fast, cfg.vegas_slow_1, cfg.vegas_slow_2)
        self.vwap_15m = RollingVWAP(cfg.vwap_window_15m)
        self.vp_bars_15m: deque[Candle] = deque(maxlen=cfg.vp_window_15m)
        self.risk = RiskManager(cfg)
        self._seq = 0

        # 冻结在 t-1 的特征快照（绝不包含当前棒 t）
        self.frozen_vwap: float | None = None
        self.frozen_vp: VolumeProfileSnapshot | None = None

    def on_4h_bar_closed(self, bar: Candle) -> None:
        """只由已收盘 4H K 线推进趋势方向。"""
        self.vegas_4h.update(bar)

    def on_15m_bar_closed(
        self,
        bar: Candle,
        position: PositionState | None,
        equity: float,
    ) -> OrderIntent | None:
        """
        严格因果顺序：
        1) 使用冻结在 t-1 的 4H bias / VWAP / VP 评估当前已收盘棒 bar (t)
        2) 若触发信号，输出 OrderIntent（signal_bar_close_ms = bar.close_time_ms，禁止同棒成交）
        3) 最后才将 bar (t) 写入 VWAP / VP，刷新下一轮的冻结特征
        """
        intent = self._evaluate_with_frozen_features(bar, position, equity)
        self._advance_features(bar)
        return intent

    def _evaluate_with_frozen_features(
        self,
        bar: Candle,
        position: PositionState | None,
        equity: float,
    ) -> OrderIntent | None:
        bias = self.vegas_4h.bias()
        vwap = self.frozen_vwap
        vp = self.frozen_vp

        # 已有持仓：棒内 TP/SL 已由撮合器条件单处理，此处检查 4H 趋势反转或转中性平仓
        if position is not None:
            should_close = False
            reason = ""
            if bias is not None and bias != position.side:
                should_close = True
                reason = "4h_vegas_flip"
            elif bias is None and self.cfg.close_on_vegas_neutral and self.vegas_4h.bars_seen >= self.vegas_4h.min_warmup:
                should_close = True
                reason = "4h_vegas_neutral"

            if should_close:
                self._seq += 1
                return OrderIntent(
                    intent_id=f"close_{self._seq}",
                    symbol=bar.symbol,
                    side=position.side,
                    action="CLOSE",
                    intent_type=IntentType.CLOSE,
                    order_type=OrderType.MARKET,
                    limit_price=bar.close,
                    qty=position.qty,
                    signal_bar_close_ms=bar.close_time_ms,
                    reason=reason,
                )
            return None

        # 空仓：需要 4H 方向 + t-1 冻结的 VWAP 与 VP
        if bias is None or vwap is None or vp is None:
            return None

        qty = self.risk.calc_qty(equity, bar.close)
        if qty <= 0:
            return None

        self._seq += 1
        buf = self.cfg.ioc_limit_buffer_bps / 10000.0

        # 信号 A：真空区突破 -> IOC（带 limit_price 保护，超价则撤单不成交）
        if bias == "LONG" and bar.close > vp.vah and bar.close > vwap:
            if is_lvn_zone(vp, bar.close, "LONG", self.cfg.lvn_scan_bins, self.cfg.lvn_ratio_threshold):
                return OrderIntent(
                    intent_id=f"brk_l_{self._seq}",
                    symbol=bar.symbol,
                    side="LONG",
                    action="OPEN",
                    intent_type=IntentType.ENTRY_BREAKOUT,
                    order_type=OrderType.IOC,
                    limit_price=bar.close * (1.0 + buf),
                    qty=qty,
                    signal_bar_close_ms=bar.close_time_ms,
                    reason="breakout_vah_into_lvn",
                )
        elif bias == "SHORT" and bar.close < vp.val and bar.close < vwap:
            if is_lvn_zone(vp, bar.close, "SHORT", self.cfg.lvn_scan_bins, self.cfg.lvn_ratio_threshold):
                return OrderIntent(
                    intent_id=f"brk_s_{self._seq}",
                    symbol=bar.symbol,
                    side="SHORT",
                    action="OPEN",
                    intent_type=IntentType.ENTRY_BREAKOUT,
                    order_type=OrderType.IOC,
                    limit_price=bar.close * (1.0 - buf),
                    qty=qty,
                    signal_bar_close_ms=bar.close_time_ms,
                    reason="breakout_val_into_lvn",
                )

        # 信号 B：回踩 t-1 VWAP -> Post-Only 挂单等待下一棒回踩成交
        if bias == "LONG" and bar.close > vwap and (bar.close - vwap) / vwap <= self.cfg.pullback_max_dist_pct:
            return OrderIntent(
                intent_id=f"pb_l_{self._seq}",
                symbol=bar.symbol,
                side="LONG",
                action="OPEN",
                intent_type=IntentType.ENTRY_PULLBACK,
                order_type=OrderType.POST_ONLY,
                limit_price=vwap,
                qty=qty,
                signal_bar_close_ms=bar.close_time_ms,
                reason="pullback_vwap_long",
            )
        if bias == "SHORT" and bar.close < vwap and (vwap - bar.close) / vwap <= self.cfg.pullback_max_dist_pct:
            return OrderIntent(
                intent_id=f"pb_s_{self._seq}",
                symbol=bar.symbol,
                side="SHORT",
                action="OPEN",
                intent_type=IntentType.ENTRY_PULLBACK,
                order_type=OrderType.POST_ONLY,
                limit_price=vwap,
                qty=qty,
                signal_bar_close_ms=bar.close_time_ms,
                reason="pullback_vwap_short",
            )
        return None

    def _advance_features(self, bar: Candle) -> None:
        """将当前已收盘棒 t 写入窗口，冻结供下一棒 t+1 使用。"""
        self.vwap_15m.update(bar)
        self.vp_bars_15m.append(bar)
        self.frozen_vwap = self.vwap_15m.value()
        if len(self.vp_bars_15m) >= self.cfg.vp_window_15m:
            self.frozen_vp = build_volume_profile(
                list(self.vp_bars_15m),
                num_bins=self.cfg.vp_num_bins,
                value_area_pct=self.cfg.vp_value_area_pct,
            )
