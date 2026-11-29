"""纸面撮合器：支持 Post-Only 拒单/深度限制、IOC 限价保护/滑点/部分成交、以及棒内保守止损。"""

from config import VenueProfile
from core.models import Candle, Fill, OrderIntent, OrderType
from core.risk import PositionState


class PaperMatcher:
    def __init__(self, profile: VenueProfile) -> None:
        self.profile = profile

    def match_on_next_bar(self, intent: OrderIntent, exec_bar: Candle) -> Fill:
        """严格要求 exec_bar.open_time_ms >= intent.signal_bar_close_ms，禁止同棒成交。"""
        if exec_bar.open_time_ms < intent.signal_bar_close_ms:
            raise ValueError("违反因果约束：禁止在信号棒同棒撮合")

        is_buy = (intent.action == "OPEN" and intent.side == "LONG") or (
            intent.action == "CLOSE" and intent.side == "SHORT"
        )
        if intent.order_type == OrderType.POST_ONLY:
            return self._match_post_only(intent, exec_bar, is_buy)
        return self._match_taker(
            intent,
            exec_bar,
            is_buy,
            enforce_limit=(intent.order_type == OrderType.IOC),
        )

    def _match_post_only(self, intent: OrderIntent, bar: Candle, is_buy: bool) -> Fill:
        # 1. 开盘瞬间若限价已经穿过市场（会成为 Taker），Post-Only 直接拒单
        if (is_buy and intent.limit_price >= bar.open) or (not is_buy and intent.limit_price <= bar.open):
            return Fill(
                intent_id=intent.intent_id,
                symbol=intent.symbol,
                side=intent.side,
                action=intent.action,
                order_type=OrderType.POST_ONLY,
                fill_price=0.0,
                fill_qty=0.0,
                requested_qty=intent.qty,
                fee=0.0,
                slippage_bps=0.0,
                timestamp_ms=bar.open_time_ms,
                status="REJECTED_POST_ONLY",
            )

        # 2. 挂单等待本棒严格穿透限价成交
        touched = (bar.low < intent.limit_price) if is_buy else (bar.high > intent.limit_price)
        if not touched:
            return Fill(
                intent_id=intent.intent_id,
                symbol=intent.symbol,
                side=intent.side,
                action=intent.action,
                order_type=OrderType.POST_ONLY,
                fill_price=0.0,
                fill_qty=0.0,
                requested_qty=intent.qty,
                fee=0.0,
                slippage_bps=0.0,
                timestamp_ms=bar.close_time_ms,
                status="EXPIRED",
            )

        # 3. Post-Only 同样受单棒成交量占比约束
        max_fillable = max(0.0, bar.volume * self.profile.post_only_max_participation)
        fill_qty = min(intent.qty, max_fillable) if max_fillable > 0 else 0.0
        if fill_qty <= 0:
            return Fill(
                intent_id=intent.intent_id,
                symbol=intent.symbol,
                side=intent.side,
                action=intent.action,
                order_type=OrderType.POST_ONLY,
                fill_price=0.0,
                fill_qty=0.0,
                requested_qty=intent.qty,
                fee=0.0,
                slippage_bps=0.0,
                timestamp_ms=bar.close_time_ms,
                status="EXPIRED",
            )

        status = "FILLED" if fill_qty >= intent.qty * 0.9999 else "PARTIAL"
        fee = intent.limit_price * fill_qty * self.profile.maker_fee
        return Fill(
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            side=intent.side,
            action=intent.action,
            order_type=OrderType.POST_ONLY,
            fill_price=intent.limit_price,
            fill_qty=fill_qty,
            requested_qty=intent.qty,
            fee=fee,
            slippage_bps=0.0,
            timestamp_ms=bar.close_time_ms,
            status=status,
        )

    def _calc_taker_slippage_bps(self, bar: Candle) -> float:
        delay_bps = (self.profile.taker_cancel_delay_ms / 100.0) * self.profile.delay_slippage_bps_per_100ms
        bar_range_bps = ((bar.high - bar.low) / bar.open * 10000.0) if bar.open > 0 else 0.0
        return self.profile.base_ioc_slippage_bps + delay_bps + 0.05 * bar_range_bps

    def _match_taker(self, intent: OrderIntent, bar: Candle, is_buy: bool, enforce_limit: bool) -> Fill:
        slip_bps = self._calc_taker_slippage_bps(bar)
        mult = (1.0 + slip_bps / 10000.0) if is_buy else (1.0 - slip_bps / 10000.0)
        fill_price = bar.open * mult

        # IOC 严格执行 limit_price 保护；超过限价直接 EXPIRED 不成交
        if enforce_limit:
            if (is_buy and fill_price > intent.limit_price) or (not is_buy and fill_price < intent.limit_price):
                return Fill(
                    intent_id=intent.intent_id,
                    symbol=intent.symbol,
                    side=intent.side,
                    action=intent.action,
                    order_type=intent.order_type,
                    fill_price=0.0,
                    fill_qty=0.0,
                    requested_qty=intent.qty,
                    fee=0.0,
                    slippage_bps=slip_bps,
                    timestamp_ms=bar.open_time_ms,
                    status="EXPIRED",
                )

        max_fillable = max(0.0, bar.volume * self.profile.max_bar_participation)
        fill_qty = min(intent.qty, max_fillable) if max_fillable > 0 else 0.0
        if fill_qty <= 0:
            return Fill(
                intent_id=intent.intent_id,
                symbol=intent.symbol,
                side=intent.side,
                action=intent.action,
                order_type=intent.order_type,
                fill_price=0.0,
                fill_qty=0.0,
                requested_qty=intent.qty,
                fee=0.0,
                slippage_bps=slip_bps,
                timestamp_ms=bar.open_time_ms,
                status="EXPIRED",
            )

        status = "FILLED" if fill_qty >= intent.qty * 0.9999 else "PARTIAL"
        fee = fill_price * fill_qty * self.profile.taker_fee
        return Fill(
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            side=intent.side,
            action=intent.action,
            order_type=intent.order_type,
            fill_price=fill_price,
            fill_qty=fill_qty,
            requested_qty=intent.qty,
            fee=fee,
            slippage_bps=slip_bps,
            timestamp_ms=bar.open_time_ms,
            status=status,
        )

    def match_resting_bracket(self, pos: PositionState, bar: Candle, seq: int) -> Fill | None:
        """
        对已持仓位（非本棒刚开出）检查棒内止损/止盈条件单：
        - 当根触发即按触发价(+滑点)成交，避免止损再拖整根 15m
        - 同一根棒同时触及止盈和止损时，保守原则一律优先判止损先触发
        """
        is_long = pos.side == "LONG"
        sl_hit = (bar.low <= pos.stop_price) if is_long else (bar.high >= pos.stop_price)
        tp_hit = (bar.high >= pos.take_profit_price) if is_long else (bar.low <= pos.take_profit_price)
        if not sl_hit and not tp_hit:
            return None

        slip_bps = self._calc_taker_slippage_bps(bar)
        if sl_hit:
            base_px = min(bar.open, pos.stop_price) if is_long else max(bar.open, pos.stop_price)
            fill_px = base_px * (1.0 - slip_bps / 10000.0) if is_long else base_px * (1.0 + slip_bps / 10000.0)
            tag = f"sl_{seq}"
        else:
            fill_px = pos.take_profit_price
            slip_bps = 0.0
            tag = f"tp_{seq}"

        max_fillable = max(0.0, bar.volume * self.profile.max_bar_participation)
        fill_qty = min(pos.qty, max_fillable) if max_fillable > 0 else 0.0
        if fill_qty <= 0:
            return None

        status = "FILLED" if fill_qty >= pos.qty * 0.9999 else "PARTIAL"
        fee = fill_px * fill_qty * self.profile.taker_fee
        return Fill(
            intent_id=tag,
            symbol=pos.symbol,
            side=pos.side,
            action="CLOSE",
            order_type=OrderType.MARKET,
            fill_price=fill_px,
            fill_qty=fill_qty,
            requested_qty=pos.qty,
            fee=fee,
            slippage_bps=slip_bps,
            timestamp_ms=bar.close_time_ms,
            status=status,
        )
