"""纸面账本：随成交、手续费与每小时资金费实时更新权益与持仓。"""

from dataclasses import dataclass, field

from core.models import Fill, FundingEvent
from core.risk import PositionState, RiskManager


@dataclass
class PaperLedger:
    cash: float
    position: PositionState | None = None
    realized_pnl: float = 0.0
    total_fees: float = 0.0
    total_funding: float = 0.0
    fills: list[Fill] = field(default_factory=list)
    equity_curve: list[tuple[int, float]] = field(default_factory=list)

    def mark_to_market_equity(self, mark_price: float) -> float:
        if self.position is None:
            return self.cash
        diff = mark_price - self.position.entry_price
        upnl = diff * self.position.qty if self.position.side == "LONG" else -diff * self.position.qty
        return self.cash + upnl

    def apply_fill(self, fill: Fill, risk: RiskManager) -> None:
        self.fills.append(fill)
        if fill.fill_qty <= 0:
            return

        self.cash -= fill.fee
        self.total_fees += fill.fee

        if fill.action == "OPEN":
            self.position = risk.build_position(fill.symbol, fill.side, fill.fill_qty, fill.fill_price)
        elif fill.action == "CLOSE" and self.position is not None:
            close_qty = min(fill.fill_qty, self.position.qty)
            diff = fill.fill_price - self.position.entry_price
            pnl = diff * close_qty if self.position.side == "LONG" else -diff * close_qty
            self.cash += pnl
            self.realized_pnl += pnl
            rem = self.position.qty - close_qty
            if rem <= 1e-12:
                self.position = None
            else:
                self.position.qty = rem

    def apply_funding(self, event: FundingEvent, mark_price: float) -> None:
        """每小时资金费结算：正费率时多头付费、空头收费。"""
        if self.position is None or self.position.symbol != event.symbol:
            return
        notional = self.position.qty * mark_price
        signed = -notional * event.rate if self.position.side == "LONG" else notional * event.rate
        self.cash += signed
        self.total_funding += signed

    def record_equity(self, ts_ms: int, mark_price: float) -> None:
        self.equity_curve.append((ts_ms, self.mark_to_market_equity(mark_price)))
