"""仓位规模、初始止盈止损与棒后移动止损更新（避免棒内高低点前视偏差）。"""

from dataclasses import dataclass

from config import StrategyConfig
from core.models import Candle, Side


@dataclass
class PositionState:
    symbol: str
    side: Side
    qty: float
    entry_price: float
    stop_price: float
    take_profit_price: float
    trailing_active: bool = False
    peak_price: float = 0.0


class RiskManager:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    def calc_qty(self, equity: float, entry_price: float) -> float:
        risk_usd = equity * self.cfg.risk_per_trade_pct
        stop_dist = entry_price * self.cfg.initial_stop_pct
        if stop_dist <= 0 or equity <= 0:
            return 0.0
        return risk_usd / stop_dist

    def build_position(self, symbol: str, side: Side, qty: float, entry_price: float) -> PositionState:
        stop_dist = entry_price * self.cfg.initial_stop_pct
        if side == "LONG":
            sl = entry_price - stop_dist
            tp = entry_price + stop_dist * self.cfg.take_profit_r
        else:
            sl = entry_price + stop_dist
            tp = entry_price - stop_dist * self.cfg.take_profit_r
        return PositionState(
            symbol=symbol,
            side=side,
            qty=qty,
            entry_price=entry_price,
            stop_price=sl,
            take_profit_price=tp,
            peak_price=entry_price,
        )

    def update_trailing_stop_on_close(self, pos: PositionState, bar: Candle) -> None:
        """
        在已收盘 K 线结束后更新移动止损价，供下一根棒的挂单条件检查使用，
        防止在单根棒内假设先创极值再回撤止损造成前视偏差。
        """
        stop_dist = pos.entry_price * self.cfg.initial_stop_pct
        if pos.side == "LONG":
            pos.peak_price = max(pos.peak_price, bar.high)
            if (pos.peak_price - pos.entry_price) >= stop_dist * self.cfg.trailing_trigger_r:
                pos.trailing_active = True
                pos.stop_price = max(pos.stop_price, pos.peak_price * (1.0 - self.cfg.trailing_stop_pct))
        else:
            pos.peak_price = min(pos.peak_price, bar.low)
            if (pos.entry_price - pos.peak_price) >= stop_dist * self.cfg.trailing_trigger_r:
                pos.trailing_active = True
                pos.stop_price = min(pos.stop_price, pos.peak_price * (1.0 + self.cfg.trailing_stop_pct))
