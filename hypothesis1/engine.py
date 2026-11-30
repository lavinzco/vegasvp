from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import statistics
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd

SPEC_VERSION = "v0.1.1"
HKT = timezone(timedelta(hours=8))
MS_15M = 15 * 60 * 1000
MS_1M = 60 * 1000
MS_1H = 60 * 60 * 1000
MS_4H = 4 * 60 * 60 * 1000
TAKER_DELAY_MS = 300

# 规格 §3 冻结时间戳（UTC 毫秒，HKT 标签由 ts_to_hkt_str 转换）
DISCOVERY_START_TS = 1739533500000  # 2025-02-14 19:45 HKT
CONFIRM_CUTOFF_TS = 1795958100000   # 2026-11-29 21:15 HKT
CONFIRM_FOLDS: Dict[str, Tuple[int, int]] = {
    "1": (1795958100000, 1803820500000),  # [2026-11-29 21:15, 2027-02-28 21:15)
    "2": (1803820500000, 1811596500000),  # [2027-02-28 21:15, 2027-05-29 21:15)
}


def ts_to_hkt_str(ts_ms: Optional[int]) -> Optional[str]:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=HKT).strftime("%Y-%m-%d %H:%M")


@dataclass(frozen=True)
class Hypothesis1FrozenParams:
    """假设 1 冻结参数表（规格 §4.4，预登记后严禁修改）"""
    ema_4h_period: int = 100
    atr_4h_period: int = 14
    vol_gate_4h_lookback: int = 100        # 之前 100 根 4H（不含当根）
    donchian_15m_lookback: int = 96        # 之前 96 根 15m（不含当根）
    vol_15m_lookback: int = 96             # 之前 96 根 15m（不含当根）
    vol_15m_mult: float = 1.5
    atr_15m_period: int = 14
    init_sl_atr_mult: float = 2.0
    chandelier_atr_mult: float = 3.0
    risk_per_trade_pct: float = 0.01
    max_positions_per_symbol: int = 1
    entry_slippage_bps: float = 5.0
    exit_slippage_bps: float = 5.0
    taker_delay_ms: int = TAKER_DELAY_MS


@dataclass(frozen=True)
class CostConfig:
    """官方成本模型配置（规格 §7）"""
    fee_tier: str = "plus"
    taker_fee_rate: float = 0.00005        # 默认 Plus 0.5bps
    entry_slippage_bps: float = 5.0
    exit_slippage_bps: float = 5.0
    delay_model: Literal["l1_trades", "l1_bbo", "one_minute_open", "none"] = "none"
    funding_sign_verified_by_human: bool = False


@dataclass(slots=True)
class Bar:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class Direction(Enum):
    LONG = 1
    SHORT = -1
    FLAT = 0


# ============================================================
# 1. 独立 4H 合成器与基础指标（不耦合 lighter_v0）
# ============================================================
class FourHourSynthesizer:
    def __init__(self) -> None:
        self._cur_bucket: Optional[int] = None
        self._open = 0.0
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._volume = 0.0

    def push_15m(self, bar: Bar) -> List[Bar]:
        completed: List[Bar] = []
        bucket = (bar.timestamp // MS_4H) * MS_4H

        if self._cur_bucket is not None and bucket > self._cur_bucket:
            completed.append(self._flush())

        if self._cur_bucket is None:
            self._cur_bucket = bucket
            self._open = bar.open
            self._high = bar.high
            self._low = bar.low
            self._close = bar.close
            self._volume = bar.volume
        else:
            self._high = max(self._high, bar.high)
            self._low = min(self._low, bar.low)
            self._close = bar.close
            self._volume += bar.volume

        if (bar.timestamp % MS_4H) == (MS_4H - MS_15M):
            completed.append(self._flush())
        return completed

    def _flush(self) -> Bar:
        assert self._cur_bucket is not None
        out = Bar(self._cur_bucket, self._open, self._high, self._low, self._close, self._volume)
        self._cur_bucket = None
        return out


class WilderATR:
    """规格 §4.4：首根 TR=H-L；前 period 个 TR 简单均值作种子；之后 Wilder 递推"""
    def __init__(self, period: int = 14) -> None:
        self.period = period
        self._prev_close: Optional[float] = None
        self._seed_trs: List[float] = []
        self.value: Optional[float] = None

    @property
    def is_ready(self) -> bool:
        return self.value is not None

    def update(self, bar: Bar) -> Optional[float]:
        if self._prev_close is None:
            tr = bar.high - bar.low
        else:
            tr = max(
                bar.high - bar.low,
                abs(bar.high - self._prev_close),
                abs(bar.low - self._prev_close),
            )
        self._prev_close = bar.close

        if self.value is None:
            self._seed_trs.append(tr)
            if len(self._seed_trs) == self.period:
                self.value = sum(self._seed_trs) / self.period
        else:
            self.value = (self.value * (self.period - 1) + tr) / self.period
        return self.value


class StandardEMA:
    """规格 §4.1：前 period 根收盘简单均值作种子，之后 k=2/(period+1) 递推，含当根"""
    def __init__(self, period: int = 100) -> None:
        self.period = period
        self.k = 2.0 / (period + 1)
        self._seed: List[float] = []
        self.value: Optional[float] = None

    @property
    def is_ready(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> Optional[float]:
        if self.value is None:
            self._seed.append(close)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = close * self.k + self.value * (1.0 - self.k)
        return self.value


class DelayPriceResolver:
    """规格 §6.4：300ms 吃单延迟取价解析器"""
    def __init__(
        self,
        delay_model: Literal["l1_trades", "l1_bbo", "one_minute_open", "none"],
        l1_trades: Optional[pd.DataFrame] = None,
        l1_bbo: Optional[pd.DataFrame] = None,
        bars_1m: Optional[Dict[int, float]] = None,
    ) -> None:
        self.delay_model = delay_model
        self._l1_trades = l1_trades.sort_values("timestamp").reset_index(drop=True) if l1_trades is not None else None
        self._l1_bbo = l1_bbo.sort_values("timestamp").reset_index(drop=True) if l1_bbo is not None else None
        self._bars_1m = bars_1m or {}
        self.intra_minute_unresolved = delay_model == "one_minute_open"

    def resolve(self, event_ts: int, trade_side: int, fallback_price: float) -> Tuple[float, bool]:
        """trade_side: +1 买入（开多/平空），-1 卖出（开空/平多）"""
        target_ts = event_ts + TAKER_DELAY_MS
        if self.delay_model == "l1_trades" and self._l1_trades is not None and not self._l1_trades.empty:
            idx = int(self._l1_trades["timestamp"].searchsorted(target_ts, side="left"))
            if idx < len(self._l1_trades):
                return float(self._l1_trades["price"].iloc[idx]), True
            return fallback_price, False

        if self.delay_model == "l1_bbo" and self._l1_bbo is not None and not self._l1_bbo.empty:
            idx = int(self._l1_bbo["timestamp"].searchsorted(target_ts, side="left"))
            if idx < len(self._l1_bbo):
                col = "ask_price" if trade_side == 1 else "bid_price"
                return float(self._l1_bbo[col].iloc[idx]), True
            return fallback_price, False

        if self.delay_model == "one_minute_open":
            m_bucket = (target_ts // MS_1M) * MS_1M
            if m_bucket in self._bars_1m:
                return float(self._bars_1m[m_bucket]), True
            return fallback_price, False

        return fallback_price, False


# ============================================================
# 2. 持仓、成交与核心引擎
# ============================================================
@dataclass
class PendingAction:
    kind: Literal["ENTRY", "EMA_REVERSE_EXIT"]
    side: int                # ENTRY 时为开仓方向(+1/-1)；EXIT 时为当前持仓方向
    signal_ts: int
    signal_atr_15m: float    # 发出信号棒的 15m ATR(14)


@dataclass
class OpenPosition:
    side: int
    entry_ts: int
    entry_price: float
    stop_loss: float
    size: float
    risk_usd: float          # 开仓时该账本权益的 1%
    entry_fee: float
    extreme_close: float     # 开仓后已走完 15m 的最高/最低收盘价
    accrued_funding: float = 0.0


@dataclass
class TradeRecord:
    symbol: str
    side: int
    exit_reason: Literal["STOP_LOSS", "EMA_REVERSE_EXIT"]
    entry_ts: int
    exit_ts: int
    entry_price: float
    exit_price: float
    size: float
    risk_usd: float
    gross_pnl: float
    fee_cost: float
    funding_pnl: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.fee_cost + self.funding_pnl

    @property
    def net_r(self) -> float:
        return 0.0 if self.risk_usd <= 1e-9 else self.net_pnl / self.risk_usd


class Hypothesis1Engine:
    def __init__(
        self,
        symbol: str,
        initial_capital: float = 10_000.0,
        params: Optional[Hypothesis1FrozenParams] = None,
        cost_cfg: Optional[CostConfig] = None,
        delay_resolver: Optional[DelayPriceResolver] = None,
    ) -> None:
        self.symbol = symbol
        self.params = params or Hypothesis1FrozenParams()
        self.cost = cost_cfg or CostConfig()
        self.delay_resolver = delay_resolver or DelayPriceResolver(self.cost.delay_model)

        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.peak_mtm = initial_capital
        self.max_mtm_dd_pct = 0.0

        # 4H 指标
        self.synth_4h = FourHourSynthesizer()
        self.ema_4h = StandardEMA(self.params.ema_4h_period)
        self.atr_4h = WilderATR(self.params.atr_4h_period)
        self.vol_ratio_4h_hist: deque[float] = deque(maxlen=self.params.vol_gate_4h_lookback)
        self.cur_4h_dir: Direction = Direction.FLAT
        self.cur_4h_vol_gate_on: bool = False

        # 15m 指标（严格保存“之前 96 根，不含当根”）
        self.atr_15m = WilderATR(self.params.atr_15m_period)
        self.highs_15m_prior: deque[float] = deque(maxlen=self.params.donchian_15m_lookback)
        self.lows_15m_prior: deque[float] = deque(maxlen=self.params.donchian_15m_lookback)
        self.vols_15m_prior: deque[float] = deque(maxlen=self.params.vol_15m_lookback)

        self.pending: Optional[PendingAction] = None
        self.position: Optional[OpenPosition] = None
        self.trades: List[TradeRecord] = []
        self.entry_timestamps: List[int] = []
        self.mtm_curve: List[Tuple[int, float]] = []

        self.ready_ts: Optional[int] = None
        self.missing_funding_hours: int = 0
        self.stop_touch_time_unresolved: bool = False
        self.gap_touched_events: int = 0

    @property
    def indicators_ready(self) -> bool:
        return (
            self.ema_4h.is_ready
            and self.atr_4h.is_ready
            and len(self.vol_ratio_4h_hist) == self.params.vol_gate_4h_lookback
            and self.atr_15m.is_ready
            and len(self.highs_15m_prior) == self.params.donchian_15m_lookback
            and len(self.vols_15m_prior) == self.params.vol_15m_lookback
        )

    def _apply_slippage(self, price: float, trade_side: int, is_entry: bool) -> float:
        bps = self.cost.entry_slippage_bps if is_entry else self.cost.exit_slippage_bps
        mult = 1.0 + (bps / 10_000.0) if trade_side == 1 else 1.0 - (bps / 10_000.0)
        return price * mult

    def _update_4h_state(self, bar_4h: Bar) -> None:
        """更新 4H EMA(100) 与 波动率扩张门控（先用 prior 100 根中位数判定，再入队）"""
        ema_val = self.ema_4h.update(bar_4h.close)
        atr_val = self.atr_4h.update(bar_4h)

        if ema_val is not None:
            if bar_4h.close > ema_val:
                self.cur_4h_dir = Direction.LONG
            elif bar_4h.close < ema_val:
                self.cur_4h_dir = Direction.SHORT
            else:
                self.cur_4h_dir = Direction.FLAT

        if atr_val is not None and bar_4h.close > 0:
            cur_ratio = atr_val / bar_4h.close
            if len(self.vol_ratio_4h_hist) == self.params.vol_gate_4h_lookback:
                med = statistics.median(self.vol_ratio_4h_hist)
                self.cur_4h_vol_gate_on = cur_ratio > med
            else:
                self.cur_4h_vol_gate_on = False
            self.vol_ratio_4h_hist.append(cur_ratio)

    def _evaluate_entry_signal(self, bar: Bar) -> Optional[PendingAction]:
        """用截至 T-1 的 prior 96 根队列评估当根 T 收盘是否触发纯突破信号"""
        if not self.indicators_ready or not self.cur_4h_vol_gate_on or self.cur_4h_dir == Direction.FLAT:
            return None
        assert self.atr_15m.value is not None

        vol_med = statistics.median(self.vols_15m_prior)
        if bar.volume <= 0.0 or bar.volume <= vol_med * self.params.vol_15m_mult:
            return None

        if self.cur_4h_dir == Direction.LONG and bar.close > max(self.highs_15m_prior):
            return PendingAction("ENTRY", side=1, signal_ts=bar.timestamp, signal_atr_15m=self.atr_15m.value)
        if self.cur_4h_dir == Direction.SHORT and bar.close < min(self.lows_15m_prior):
            return PendingAction("ENTRY", side=-1, signal_ts=bar.timestamp, signal_atr_15m=self.atr_15m.value)
        return None

    def _execute_pending_at_open(self, bar: Bar) -> bool:
        action = self.pending
        self.pending = None
        if action is None:
            return False

        if action.kind == "EMA_REVERSE_EXIT" and self.position is not None:
            pos = self.position
            is_long = pos.side == 1
            # §4.3.5 & §4.3.6：开盘已跳空穿破有效止损时，按悲观原则优先记 STOP_LOSS
            gap_hit_sl = (bar.open <= pos.stop_loss) if is_long else (bar.open >= pos.stop_loss)
            if gap_hit_sl:
                self._close_stop_loss(bar, pos)
                return False

            close_side = -pos.side
            base_px, _ = self.delay_resolver.resolve(bar.timestamp, close_side, bar.open)
            exit_px = self._apply_slippage(base_px, close_side, is_entry=False)
            self._finalize_close(bar.timestamp, exit_px, "EMA_REVERSE_EXIT")
            return False

        if action.kind == "ENTRY" and self.position is None:
            base_px, _ = self.delay_resolver.resolve(bar.timestamp, action.side, bar.open)
            entry_px = self._apply_slippage(base_px, action.side, is_entry=True)
            sl_dist = self.params.init_sl_atr_mult * action.signal_atr_15m
            if sl_dist <= 1e-12:
                return False

            stop_loss = entry_px - sl_dist if action.side == 1 else entry_px + sl_dist
            risk_usd = self.cash * self.params.risk_per_trade_pct
            size = risk_usd / sl_dist
            entry_fee = abs(size * entry_px) * self.cost.taker_fee_rate
            self.cash -= entry_fee

            self.position = OpenPosition(
                side=action.side,
                entry_ts=bar.timestamp,
                entry_price=entry_px,
                stop_loss=stop_loss,
                size=size,
                risk_usd=risk_usd,
                entry_fee=entry_fee,
                extreme_close=entry_px,
            )
            self.entry_timestamps.append(bar.timestamp)
            return True
        return False

    def _close_stop_loss(self, bar: Bar, pos: OpenPosition) -> None:
        """规格 §4.3.6 + §6.4 (v0.1.1)：止损保守取价，绝不因延迟模型反向优化止损价"""
        close_side = -pos.side
        self.stop_touch_time_unresolved = True
        delayed_px, _ = self.delay_resolver.resolve(bar.timestamp, close_side, pos.stop_loss)
        if pos.side == 1:
            conservative_base = min(delayed_px, pos.stop_loss, bar.open)
        else:
            conservative_base = max(delayed_px, pos.stop_loss, bar.open)
        exit_px = self._apply_slippage(conservative_base, close_side, is_entry=False)
        self._finalize_close(bar.timestamp, exit_px, "STOP_LOSS")

    def _finalize_close(
        self,
        exit_ts: int,
        exit_price: float,
        reason: Literal["STOP_LOSS", "EMA_REVERSE_EXIT"],
    ) -> None:
        pos = self.position
        if pos is None:
            return
        gross = pos.side * (exit_price - pos.entry_price) * pos.size
        exit_fee = abs(pos.size * exit_price) * self.cost.taker_fee_rate
        self.cash += gross - exit_fee
        self.trades.append(
            TradeRecord(
                symbol=self.symbol,
                side=pos.side,
                exit_reason=reason,
                entry_ts=pos.entry_ts,
                exit_ts=exit_ts,
                entry_price=pos.entry_price,
                exit_price=exit_price,
                size=pos.size,
                risk_usd=pos.risk_usd,
                gross_pnl=gross,
                fee_cost=pos.entry_fee + exit_fee,
                funding_pnl=pos.accrued_funding,
            )
        )
        self.position = None

    def run_window(
        self,
        bars_15m: List[Bar],
        funding_map: Dict[int, float],
        win_start_ts: int,
        win_end_ts: int,
    ) -> Dict[str, Any]:
        """在 [win_start_ts, win_end_ts) 左闭右开窗口内运行（窗前连续预热，窗内执行）"""
        last_win_bar: Optional[Bar] = None
        prev_ts: Optional[int] = None
        n = len(bars_15m)

        for idx, bar in enumerate(bars_15m):
            if bar.timestamp >= win_end_ts:
                break

            is_gap = prev_ts is not None and (bar.timestamp - prev_ts) > MS_15M
            next_ts = bars_15m[idx + 1].timestamp if (idx + 1) < n else None

            if bar.timestamp < win_start_ts:
                self.atr_15m.update(bar)
                for b4 in self.synth_4h.push_15m(bar):
                    self._update_4h_state(b4)
                if self.ready_ts is None and self.indicators_ready:
                    self.ready_ts = bar.timestamp

                if next_ts is not None and win_start_ts <= next_ts < win_end_ts:
                    self.pending = self._evaluate_entry_signal(bar)

                self.highs_15m_prior.append(bar.high)
                self.lows_15m_prior.append(bar.low)
                self.vols_15m_prior.append(bar.volume)
                prev_ts = bar.timestamp
                continue

            if is_gap and (self.pending is not None or self.position is not None):
                self.gap_touched_events += 1

            # 1. 开盘执行上一棒 pending
            exited_this_bar = False
            had_pos_before = self.position is not None
            self._execute_pending_at_open(bar)
            if had_pos_before and self.position is None:
                exited_this_bar = True

            # 2. 整点资金费结算
            if self.position is not None and (bar.timestamp % MS_1H == 0):
                if bar.timestamp in funding_map:
                    notional = abs(self.position.size) * bar.open
                    cf = -self.position.side * notional * funding_map[bar.timestamp]
                    self.cash += cf
                    self.position.accrued_funding += cf
                else:
                    self.missing_funding_hours += 1

            # 3. 盘中有效止损检查（§4.3.4：仅使用 T 开盘前已知的止损）
            if self.position is not None:
                pos = self.position
                sl_hit = (bar.low <= pos.stop_loss) if pos.side == 1 else (bar.high >= pos.stop_loss)
                if sl_hit:
                    self._close_stop_loss(bar, pos)
                    exited_this_bar = True

            # 4. 收盘后推进 15m ATR 与 4H 合成指标
            self.atr_15m.update(bar)
            completed_4h = self.synth_4h.push_15m(bar)
            for b4 in completed_4h:
                self._update_4h_state(b4)
            if self.ready_ts is None and self.indicators_ready:
                self.ready_ts = bar.timestamp

            # 5. 收盘后更新 Chandelier 移动止损（从 T+1 起生效）与 4H EMA 反向离场
            if self.position is not None and self.atr_15m.value is not None:
                pos = self.position
                if pos.side == 1:
                    pos.extreme_close = max(pos.extreme_close, bar.close)
                    cand_sl = pos.extreme_close - self.params.chandelier_atr_mult * self.atr_15m.value
                    pos.stop_loss = max(pos.stop_loss, cand_sl)
                else:
                    pos.extreme_close = min(pos.extreme_close, bar.close)
                    cand_sl = pos.extreme_close + self.params.chandelier_atr_mult * self.atr_15m.value
                    pos.stop_loss = min(pos.stop_loss, cand_sl)

                if completed_4h and self.cur_4h_dir != Direction.FLAT:
                    if (pos.side == 1 and self.cur_4h_dir == Direction.SHORT) or (
                        pos.side == -1 and self.cur_4h_dir == Direction.LONG
                    ):
                        self.pending = PendingAction("EMA_REVERSE_EXIT", pos.side, bar.timestamp, self.atr_15m.value)

            # 6. 空仓且本棒未发生离场 -> 评估新突破信号
            if self.position is None and self.pending is None and not exited_this_bar:
                self.pending = self._evaluate_entry_signal(bar)

            # 7. 将当根推入 prior 队列供下一根使用（不含当根）
            self.highs_15m_prior.append(bar.high)
            self.lows_15m_prior.append(bar.low)
            self.vols_15m_prior.append(bar.volume)

            # 8. 记录盯市净值与回撤
            unreal = (
                self.position.side * (bar.close - self.position.entry_price) * self.position.size
                if self.position is not None
                else 0.0
            )
            mtm = self.cash + unreal
            self.mtm_curve.append((bar.timestamp, mtm))
            if mtm > self.peak_mtm:
                self.peak_mtm = mtm
            if self.peak_mtm > 0:
                self.max_mtm_dd_pct = max(self.max_mtm_dd_pct, (self.peak_mtm - mtm) / self.peak_mtm)

            last_win_bar = bar
            prev_ts = bar.timestamp

        self.pending = None

        open_pos_info = None
        if self.position is not None and last_win_bar is not None:
            open_pos_info = {
                "side": "LONG" if self.position.side == 1 else "SHORT",
                "entry_ts": self.position.entry_ts,
                "entry_hkt": ts_to_hkt_str(self.position.entry_ts),
                "mark_ts": last_win_bar.timestamp,
                "mark_hkt": ts_to_hkt_str(last_win_bar.timestamp),
            }

        return {
            "symbol": self.symbol,
            "window_start_ts": win_start_ts,
            "window_end_ts": win_end_ts,
            "ready_ts": self.ready_ts,
            "entry_count": len(self.entry_timestamps),
            "first_entry_ts": self.entry_timestamps[0] if self.entry_timestamps else None,
            "last_entry_ts": self.entry_timestamps[-1] if self.entry_timestamps else None,
            "gap_touched_events": self.gap_touched_events,
            "missing_funding_hours": self.missing_funding_hours,
            "stop_touch_time_unresolved": self.stop_touch_time_unresolved,
            "intra_minute_unresolved": self.delay_resolver.intra_minute_unresolved,
            "open_position_at_end": open_pos_info,
            "open_positions_count_at_end": 1 if open_pos_info is not None else 0,
            "mtm_max_drawdown_pct": round(self.max_mtm_dd_pct * 100.0, 3),
            "trades_raw": self.trades,
        }