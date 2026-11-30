from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd

MS_15M = 15 * 60 * 1000
MS_1H = 60 * 60 * 1000
MS_4H = 4 * 60 * 60 * 1000
MS_DAY = 86_400_000


class FeeTier(Enum):
    STANDARD = "standard"  # 0.0% maker / 0.0% taker
    PREMIUM = "premium"    # 0.004% maker / 0.028% taker


FEE_SCHEDULE: Dict[FeeTier, Dict[str, float]] = {
    FeeTier.STANDARD: {"maker": 0.0, "taker": 0.0},
    FeeTier.PREMIUM: {"maker": 0.00004, "taker": 0.00028},
}


@dataclass(frozen=True)
class FrozenParams:
    """数据深度与资金费符号核对完成前严禁修改的参数冻结区"""
    risk_per_trade_pct: float = 0.01       # 1%
    stop_loss_pct: float = 0.012           # 1.2%
    reward_risk_ratio: float = 2.5         # 2.5R
    lvn_threshold: float = 0.35            # LVN 阈值
    vegas_4h_warmup_bars: int = 169        # 169 根 4h ≈ 28.17 天
    vp_15m_window_bars: int = 288          # 288 根 15m = 72 小时
    vwap_15m_window_bars: int = 288        # 72 小时滚动 VWAP
    vp_num_bins: int = 40
    neutral_exit_enabled: bool = True      # 窄中性带触发即平仓（只记频次，不改规则）
    min_walk_forward_days: float = 180.0   # 满半年才具备走步条件


@dataclass(frozen=True)
class SensitivityConfig:
    entry_bar_sl_mode: Literal["pessimistic", "optimistic"] = "pessimistic"
    tp_slippage_bps: float = 0.0           # 止盈滑点 bps（如 0 / 2 / 5）
    partial_fill_ratio: float = 1.0        # 部分成交比例（剩余撤单不补单，如 1.0 / 0.7 / 0.5）


@dataclass(frozen=True)
class RunConfig:
    fee_tier: FeeTier
    initial_capital_per_symbol: float = 10_000.0
    params: FrozenParams = field(default_factory=FrozenParams)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    # 未来合成单账户时的规则占位（v0 独立纸面账模式不启用）
    merged_account_mode: bool = False
    allow_simultaneous_positions: bool = True
    max_combined_risk_pct: float = 0.02    # 两笔各 1%，合计上限 2%


@dataclass(slots=True)
class Bar:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class Regime(Enum):
    LONG = 1
    SHORT = -1
    NEUTRAL = 0


# ============================================================
# 1. 15m -> 4h 合成器（严格按 UTC 4h 对齐，无未来函数）
# ============================================================
class FourHourSynthesizer:
    def __init__(self) -> None:
        self._cur_bucket: Optional[int] = None
        self._open = 0.0
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._volume = 0.0
        self._count = 0

    def push_15m(self, bar: Bar) -> List[Bar]:
        """
        推入一根已闭合的 15m K 线，返回本时刻刚闭合的 4h K 线列表（0 或 1 根；
        若前一个 4h 因数据缺口跳过 XX:45，则在跨入新 4h 桶时先冲刷上一根）。
        """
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
            self._count = 1
        else:
            self._high = max(self._high, bar.high)
            self._low = min(self._low, bar.low)
            self._close = bar.close
            self._volume += bar.volume
            self._count += 1

        # 精确命中该 4h 周期的最后一根 15m（如 03:45 闭合即完成 00:00-04:00）
        if (bar.timestamp % MS_4H) == (MS_4H - MS_15M):
            completed.append(self._flush())

        return completed

    def _flush(self) -> Bar:
        assert self._cur_bucket is not None
        out = Bar(
            timestamp=self._cur_bucket,
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
        )
        self._cur_bucket = None
        self._count = 0
        return out


# ============================================================
# 2. 指标模块：4h Vegas、15m Rolling VWAP、v0 窗口均匀摊量 VP
# ============================================================
class Vegas4H:
    def __init__(self, warmup_bars: int = 169) -> None:
        self.warmup_bars = warmup_bars
        self.periods = (12, 144, 169)
        self.alphas = {p: 2.0 / (p + 1) for p in self.periods}
        self.emas: Dict[int, Optional[float]] = {p: None for p in self.periods}
        self.bar_count = 0
        self.last_close: Optional[float] = None
        self.ready_ts: Optional[int] = None

    @property
    def is_ready(self) -> bool:
        return self.bar_count >= self.warmup_bars

    def update(self, bar_4h: Bar, close_event_ts: int) -> None:
        self.bar_count += 1
        for p in self.periods:
            prev = self.emas[p]
            a = self.alphas[p]
            self.emas[p] = bar_4h.close if prev is None else (a * bar_4h.close + (1.0 - a) * prev)
        self.last_close = bar_4h.close
        if self.ready_ts is None and self.is_ready:
            self.ready_ts = close_event_ts

    def get_regime(self) -> Regime:
        if not self.is_ready or self.last_close is None:
            return Regime.NEUTRAL
        e144 = self.emas[144]
        e169 = self.emas[169]
        assert e144 is not None and e169 is not None
        hi = max(e144, e169)
        lo = min(e144, e169)
        # 窄中性带：落在 EMA144 与 EMA169 之间即为 NEUTRAL
        if self.last_close > hi:
            return Regime.LONG
        if self.last_close < lo:
            return Regime.SHORT
        return Regime.NEUTRAL

    def tunnel_bounds(self) -> Tuple[float, float]:
        e144 = self.emas[144] or 0.0
        e169 = self.emas[169] or 0.0
        return min(e144, e169), max(e144, e169)


class RollingVWAP15m:
    def __init__(self, window: int = 288, recalibrate_every: int = 2000) -> None:
        self.window = window
        self.recalibrate_every = recalibrate_every
        self.buf: deque[Tuple[float, float, float]] = deque()
        self.sum_pv = 0.0
        self.sum_p2v = 0.0
        self.sum_v = 0.0
        self._n = 0
        self.vwap = 0.0
        self.std = 0.0
        self.ready_ts: Optional[int] = None

    @property
    def is_ready(self) -> bool:
        return len(self.buf) >= self.window and self.sum_v > 0.0

    def update(self, bar: Bar) -> None:
        tp = (bar.high + bar.low + bar.close) / 3.0
        v = max(bar.volume, 0.0)
        pv, p2v = tp * v, (tp * tp) * v

        if len(self.buf) == self.window:
            opv, op2v, ov = self.buf.popleft()
            self.sum_pv -= opv
            self.sum_p2v -= op2v
            self.sum_v -= ov

        self.buf.append((pv, p2v, v))
        self.sum_pv += pv
        self.sum_p2v += p2v
        self.sum_v += v
        self._n += 1

        if self._n % self.recalibrate_every == 0:
            self.sum_pv = sum(x[0] for x in self.buf)
            self.sum_p2v = sum(x[1] for x in self.buf)
            self.sum_v = sum(x[2] for x in self.buf)

        if self.sum_v > 1e-12:
            self.vwap = self.sum_pv / self.sum_v
            var = max(0.0, (self.sum_p2v / self.sum_v) - (self.vwap ** 2))
            self.std = math.sqrt(var)

        if self.ready_ts is None and self.is_ready:
            self.ready_ts = bar.timestamp

    def z_score(self, price: float) -> float:
        return 0.0 if self.std <= 1e-9 else (price - self.vwap) / self.std


@dataclass
class VPProfileV0:
    method: str  # "v0_window_rebucket_hl_uniform_not_tick"
    poc: float
    vah: float
    val: float
    win_low: float
    bin_width: float
    bucket_vols: List[float]


class WindowUniformVolumeProfileV0:
    """
    Volume Profile v0：
    - 窗口内重分桶（按当前滚动窗口 [min_low, max_high] 等宽分桶）
    - 按每根 15m K 线 [low, high] 区间均匀摊量
    - 明确声明：非逐笔成交（aggTrades）分布
    """
    METHOD_TAG = "v0_window_rebucket_hl_uniform_not_tick"

    def __init__(self, window: int = 288, num_bins: int = 40, va_ratio: float = 0.70) -> None:
        self.window = window
        self.num_bins = num_bins
        self.va_ratio = va_ratio
        self.bars: deque[Tuple[float, float, float]] = deque(maxlen=window)
        self.snapshot: Optional[VPProfileV0] = None
        self.ready_ts: Optional[int] = None

    @property
    def is_ready(self) -> bool:
        return len(self.bars) >= self.window and self.snapshot is not None

    def update(self, bar: Bar) -> Optional[VPProfileV0]:
        self.bars.append((bar.low, bar.high, max(bar.volume, 0.0)))
        if len(self.bars) < self.window:
            return None

        win_low = min(b[0] for b in self.bars)
        win_high = max(b[1] for b in self.bars)
        span = max(win_high - win_low, 1e-9)
        bin_w = span / self.num_bins
        vols = [0.0] * self.num_bins

        for b_low, b_high, b_vol in self.bars:
            if b_vol <= 0.0:
                continue
            b_span = b_high - b_low
            if b_span <= 1e-12:
                idx = min(self.num_bins - 1, max(0, int((b_low - win_low) / bin_w)))
                vols[idx] += b_vol
                continue
            i0 = max(0, int((b_low - win_low) / bin_w))
            i1 = min(self.num_bins - 1, int((b_high - win_low) / bin_w))
            for i in range(i0, i1 + 1):
                el = win_low + i * bin_w
                er = el + bin_w
                ov = max(0.0, min(b_high, er) - max(b_low, el))
                vols[i] += b_vol * (ov / b_span)

        total_v = sum(vols)
        if total_v <= 1e-12:
            self.snapshot = None
            return None

        poc_i = max(range(self.num_bins), key=lambda i: vols[i])
        acc = vols[poc_i]
        left, right = poc_i - 1, poc_i + 1
        val_i, vah_i = poc_i, poc_i
        target = total_v * self.va_ratio

        while acc < target and (left >= 0 or right < self.num_bins):
            vl = vols[left] if left >= 0 else -1.0
            vr = vols[right] if right < self.num_bins else -1.0
            if vr >= vl:
                vah_i = right
                acc += vr
                right += 1
            else:
                val_i = left
                acc += vl
                left -= 1

        self.snapshot = VPProfileV0(
            method=self.METHOD_TAG,
            poc=win_low + (poc_i + 0.5) * bin_w,
            vah=win_low + (vah_i + 1) * bin_w,
            val=win_low + val_i * bin_w,
            win_low=win_low,
            bin_width=bin_w,
            bucket_vols=vols,
        )
        if self.ready_ts is None:
            self.ready_ts = bar.timestamp
        return self.snapshot

    def is_lvn(self, price: float, threshold_ratio: float = 0.35) -> bool:
        snap = self.snapshot
        if snap is None or not snap.bucket_vols:
            return False
        avg_v = sum(snap.bucket_vols) / len(snap.bucket_vols)
        if avg_v <= 1e-12:
            return False
        idx = int((price - snap.win_low) / max(snap.bin_width, 1e-9))
        # 超出窗口区间视为极低筹码阻力真空区
        if idx < 0 or idx >= len(snap.bucket_vols):
            return True
        return snap.bucket_vols[idx] < (avg_v * threshold_ratio)


# ============================================================
# 3. 独立纸面账本与撮合状态
# ============================================================
@dataclass
class PendingOrder:
    signal_type: Literal["BREAKOUT", "PULLBACK"]
    side: int                # +1 LONG, -1 SHORT
    is_maker: bool
    signal_ts: int


@dataclass
class OpenPosition:
    signal_type: Literal["BREAKOUT", "PULLBACK"]
    side: int
    entry_ts: int
    entry_price: float
    stop_loss: float
    take_profit: float
    planned_size: float
    filled_size: float
    risk_usd_filled: float
    entry_fee: float
    accrued_funding: float = 0.0
    bars_held: int = 0


@dataclass
class TradeRecord:
    symbol: str
    signal_type: Literal["BREAKOUT", "PULLBACK"]
    exit_reason: Literal["TAKE_PROFIT", "STOP_LOSS", "VEGAS_NEUTRAL_EXIT", "EOD_MARK"]
    side: int
    entry_ts: int
    exit_ts: int
    planned_size: float
    filled_size: float
    entry_price: float
    exit_price: float
    risk_usd_filled: float
    gross_pnl: float
    fee_cost: float
    funding_pnl: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.fee_cost + self.funding_pnl

    @property
    def net_r(self) -> float:
        return 0.0 if self.risk_usd_filled <= 1e-9 else self.net_pnl / self.risk_usd_filled


class PaperLedger:
    def __init__(self, symbol: str, initial_cash: float, fee_tier: FeeTier) -> None:
        self.symbol = symbol
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.fee_tier = fee_tier
        self.fee_rates = FEE_SCHEDULE[fee_tier]

        self.trades: List[TradeRecord] = []
        self.mtm_curve: List[Tuple[int, float]] = []
        self.peak_mtm = initial_cash
        self.max_mtm_dd_pct = 0.0

        self.funding_long_pnl = 0.0
        self.funding_short_pnl = 0.0
        self.missing_funding_hours = 0
        self.neutral_exit_count = 0

    def calc_fee(self, notional: float, is_maker: bool) -> float:
        rate = self.fee_rates["maker"] if is_maker else self.fee_rates["taker"]
        return abs(notional) * rate

    def apply_hourly_funding(
        self, side: int, filled_size: float, mark_price: float, signed_hourly_rate: float
    ) -> float:
        """
        约定：signed_hourly_rate > 0 表示多头付给空头。
        - LONG (+1), rate > 0 => cashflow < 0（支付）
        - SHORT (-1), rate > 0 => cashflow > 0（收取）
        """
        notional = abs(filled_size) * mark_price
        cashflow = -side * notional * signed_hourly_rate
        self.cash += cashflow
        if side == 1:
            self.funding_long_pnl += cashflow
        else:
            self.funding_short_pnl += cashflow
        return cashflow

    def record_mtm(self, ts: int, unrealized_pnl: float) -> None:
        mtm = self.cash + unrealized_pnl
        self.mtm_curve.append((ts, mtm))
        if mtm > self.peak_mtm:
            self.peak_mtm = mtm
        if self.peak_mtm > 0:
            dd = (self.peak_mtm - mtm) / self.peak_mtm
            if dd > self.max_mtm_dd_pct:
                self.max_mtm_dd_pct = dd


# ============================================================
# 4. 单标的 v0 回测执行器（支持全样本与左闭右开走步窗口）
# ============================================================
class SymbolBacktestV0:
    def __init__(self, symbol: str, cfg: RunConfig) -> None:
        self.symbol = symbol
        self.cfg = cfg
        p = cfg.params

        self.synth_4h = FourHourSynthesizer()
        self.vegas = Vegas4H(warmup_bars=p.vegas_4h_warmup_bars)
        self.vwap = RollingVWAP15m(window=p.vwap_15m_window_bars)
        self.vp = WindowUniformVolumeProfileV0(window=p.vp_15m_window_bars, num_bins=p.vp_num_bins)
        self.ledger = PaperLedger(symbol, cfg.initial_capital_per_symbol, cfg.fee_tier)

        self.pending: Optional[PendingOrder] = None
        self.position: Optional[OpenPosition] = None
        self.eval_start_ts: Optional[int] = None
        self.last_ts: Optional[int] = None
        self.prev_close_15m: Optional[float] = None
        self.vp_method_tag = self.vp.METHOD_TAG

    @property
    def pullback_ready(self) -> bool:
        """回踩信号不依赖 VP，无需等待 288 根 VP 预热"""
        return self.vegas.is_ready and self.vwap.is_ready

    @property
    def breakout_ready(self) -> bool:
        """突破信号依赖 Vegas + VWAP + VP"""
        return self.vegas.is_ready and self.vwap.is_ready and self.vp.is_ready

    def run(self, bars_15m: List[Bar], funding_map: Dict[int, float]) -> Dict[str, Any]:
        for bar in bars_15m:
            self.step(bar, funding_map)
        return self.build_report()

    def _update_indicators_only(self, bar: Bar) -> List[Bar]:
        """推进 15m 指标与合成 4H Vegas（不触发撮合或账本变动）"""
        self.vwap.update(bar)
        self.vp.update(bar)
        completed_4h = self.synth_4h.push_15m(bar)
        for b4 in completed_4h:
            self.vegas.update(b4, close_event_ts=bar.timestamp)

        if self.eval_start_ts is None:
            if (
                self.vegas.ready_ts is not None
                and self.vwap.ready_ts is not None
                and self.vp.ready_ts is not None
            ):
                self.eval_start_ts = max(self.vegas.ready_ts, self.vwap.ready_ts, self.vp.ready_ts)
        return completed_4h

    def run_window(
        self,
        bars_15m: List[Bar],
        funding_map: Dict[int, float],
        win_start_ts: int,
        win_end_ts: int,
    ) -> Dict[str, Any]:
        """
        在 [win_start_ts, win_end_ts) 左闭右开窗口内运行锁定参数回测（规格 v0.1.1）：
        - 窗口之前（timestamp < win_start_ts）连续预热全部指标，不开仓、不记账。
        - 紧邻窗口起点的最后一根预热棒上，以空仓态评估跨界 pending，在 win_start_ts 开盘按重置账本成交。
        - 窗口内直接复用 self.step() 撮合与离场逻辑，杜绝平行引擎。
        - 窗末未平仓以实际纳入窗口的最后一根 15m（timestamp < win_end_ts）收盘价计入盯市，不强平、不计入已结算笔数。
        - 窗末最后一根产生的 pending 成交落在 >= win_end_ts，本窗取消。
        """
        last_window_bar: Optional[Bar] = None
        n_bars = len(bars_15m)

        for idx, bar in enumerate(bars_15m):
            if bar.timestamp >= win_end_ts:
                break

            next_ts = bars_15m[idx + 1].timestamp if (idx + 1) < n_bars else None

            if bar.timestamp < win_start_ts:
                self._update_indicators_only(bar)
                if next_ts is not None and win_start_ts <= next_ts < win_end_ts:
                    if self.eval_start_ts is not None and bar.timestamp >= self.eval_start_ts:
                        self.pending = self._evaluate_entry_signal(bar)
                self.prev_close_15m = bar.close
                continue

            self.step(bar, funding_map)
            last_window_bar = bar

        self.pending = None

        open_pos_info: Optional[Dict[str, Any]] = None
        if self.position is not None and last_window_bar is not None:
            open_pos_info = {
                "symbol": self.symbol,
                "signal_type": self.position.signal_type,
                "side": "LONG" if self.position.side == 1 else "SHORT",
                "entry_ts": self.position.entry_ts,
                "entry_price": self.position.entry_price,
                "filled_size": self.position.filled_size,
                "mark_ts": last_window_bar.timestamp,
                "mark_price": last_window_bar.close,
                "mtm_unrealized_usd": round(self._calc_unrealized(last_window_bar.close), 2),
            }

        rep = self.build_report()
        rep["window_start_ts"] = win_start_ts
        rep["window_end_ts"] = win_end_ts
        rep["last_window_bar_ts"] = last_window_bar.timestamp if last_window_bar is not None else None
        rep["open_position_at_end"] = open_pos_info
        rep["open_positions_count_at_end"] = 1 if open_pos_info is not None else 0
        return rep

    def step(self, bar: Bar, funding_map: Dict[int, float]) -> None:
        self.last_ts = bar.timestamp

        # A. 若上一根收盘产生了待成交信号，在本根开盘撮合
        just_entered = False
        if self.pending is not None and self.position is None:
            self._fill_pending_at_open(bar)
            just_entered = self.position is not None

        # B. 整点结算小时资金费（按当前持仓名义价值）
        if self.position is not None and (bar.timestamp % MS_1H == 0):
            if bar.timestamp in funding_map:
                cf = self.ledger.apply_hourly_funding(
                    side=self.position.side,
                    filled_size=self.position.filled_size,
                    mark_price=bar.open,
                    signed_hourly_rate=funding_map[bar.timestamp],
                )
                self.position.accrued_funding += cf
            else:
                self.ledger.missing_funding_hours += 1

        # C. 盘中 SL / TP 撮合（受敏感性 1 & 2 控制）
        if self.position is not None:
            self._check_bar_exits(bar, is_entry_bar=just_entered)

        # D. 推进 15m 指标与合成 4h Vegas
        completed_4h = self._update_indicators_only(bar)

        # E. Vegas 窄中性带触发即平仓（只记录频率，不改规则）
        if (
            self.position is not None
            and completed_4h
            and self.cfg.params.neutral_exit_enabled
            and self.vegas.get_regime() == Regime.NEUTRAL
        ):
            self.ledger.neutral_exit_count += 1
            self._close_position(bar.timestamp, bar.close, "VEGAS_NEUTRAL_EXIT", is_maker=False)

        # F. 正式绩效窗口判定：预热期不产生成交，也不污染账本
        in_formal_window = self.eval_start_ts is not None and bar.timestamp >= self.eval_start_ts
        if in_formal_window:
            if self.position is None and self.pending is None:
                self.pending = self._evaluate_entry_signal(bar)
            unreal = self._calc_unrealized(bar.close)
            self.ledger.record_mtm(bar.timestamp, unreal)

        self.prev_close_15m = bar.close

    def _fill_pending_at_open(self, bar: Bar) -> None:
        order = self.pending
        self.pending = None
        if order is None:
            return

        p = self.cfg.params
        sens = self.cfg.sensitivity
        entry_px = bar.open
        sl_dist = entry_px * p.stop_loss_pct
        tp_dist = sl_dist * p.reward_risk_ratio

        stop_loss = entry_px - sl_dist if order.side == 1 else entry_px + sl_dist
        take_profit = entry_px + tp_dist if order.side == 1 else entry_px - tp_dist

        # 以损定仓：固定 1% 风险 / 1.2% 止损距离
        risk_usd_planned = self.ledger.cash * p.risk_per_trade_pct
        planned_size = risk_usd_planned / max(sl_dist, 1e-9)
        # 敏感性 3：部分成交不补单
        filled_size = planned_size * sens.partial_fill_ratio
        if filled_size <= 0.0:
            return

        entry_fee = self.ledger.calc_fee(filled_size * entry_px, is_maker=order.is_maker)
        self.ledger.cash -= entry_fee

        self.position = OpenPosition(
            signal_type=order.signal_type,
            side=order.side,
            entry_ts=bar.timestamp,
            entry_price=entry_px,
            stop_loss=stop_loss,
            take_profit=take_profit,
            planned_size=planned_size,
            filled_size=filled_size,
            risk_usd_filled=filled_size * sl_dist,
            entry_fee=entry_fee,
        )

    def _check_bar_exits(self, bar: Bar, is_entry_bar: bool) -> None:
        pos = self.position
        if pos is None:
            return
        pos.bars_held += 1
        sens = self.cfg.sensitivity

        is_long = pos.side == 1
        sl_hit = (bar.low <= pos.stop_loss) if is_long else (bar.high >= pos.stop_loss)
        tp_hit = (bar.high >= pos.take_profit) if is_long else (bar.low <= pos.take_profit)

        # 敏感性 1：开仓当根是否允许触发止损
        if is_entry_bar and sens.entry_bar_sl_mode == "optimistic":
            sl_hit = False

        # 保守撮合顺序：同根同时触及 SL 与 TP 时，先判止损
        if sl_hit:
            self._close_position(bar.timestamp, pos.stop_loss, "STOP_LOSS", is_maker=False)
            return

        if tp_hit:
            # 敏感性 2：止盈滑点（bps）
            slip = sens.tp_slippage_bps / 10_000.0
            tp_fill = pos.take_profit * (1.0 - slip) if is_long else pos.take_profit * (1.0 + slip)
            self._close_position(bar.timestamp, tp_fill, "TAKE_PROFIT", is_maker=True)

    def _close_position(
        self,
        exit_ts: int,
        exit_price: float,
        reason: Literal["TAKE_PROFIT", "STOP_LOSS", "VEGAS_NEUTRAL_EXIT", "EOD_MARK"],
        is_maker: bool,
    ) -> None:
        pos = self.position
        if pos is None:
            return
        gross = pos.side * (exit_price - pos.entry_price) * pos.filled_size
        exit_fee = self.ledger.calc_fee(pos.filled_size * exit_price, is_maker=is_maker)
        self.ledger.cash += gross - exit_fee

        self.ledger.trades.append(
            TradeRecord(
                symbol=self.symbol,
                signal_type=pos.signal_type,
                exit_reason=reason,
                side=pos.side,
                entry_ts=pos.entry_ts,
                exit_ts=exit_ts,
                planned_size=pos.planned_size,
                filled_size=pos.filled_size,
                entry_price=pos.entry_price,
                exit_price=exit_price,
                risk_usd_filled=pos.risk_usd_filled,
                gross_pnl=gross,
                fee_cost=pos.entry_fee + exit_fee,
                funding_pnl=pos.accrued_funding,
            )
        )
        self.position = None

    def _evaluate_entry_signal(self, bar: Bar) -> Optional[PendingOrder]:
        regime = self.vegas.get_regime()
        if regime == Regime.NEUTRAL:
            return None

        p = self.cfg.params
        z = self.vwap.z_score(bar.close)
        vwap_px = self.vwap.vwap

        # 子信号 1：回踩信号（仅依赖 Vegas 4h + 15m VWAP，完全不依赖 VP）
        if self.pullback_ready and self.prev_close_15m is not None:
            if regime == Regime.LONG:
                touched_vwap = bar.low <= vwap_px * 1.002 and bar.close > vwap_px and bar.close > bar.open
                if touched_vwap and -1.0 <= z <= 1.0:
                    return PendingOrder("PULLBACK", side=1, is_maker=True, signal_ts=bar.timestamp)
            elif regime == Regime.SHORT:
                touched_vwap = bar.high >= vwap_px * 0.998 and bar.close < vwap_px and bar.close < bar.open
                if touched_vwap and -1.0 <= z <= 1.0:
                    return PendingOrder("PULLBACK", side=-1, is_maker=True, signal_ts=bar.timestamp)

        # 子信号 2：突破信号（依赖 Vegas 4h + 15m VWAP + v0 VP LVN）
        if self.breakout_ready and self.vp.snapshot is not None:
            snap = self.vp.snapshot
            if regime == Regime.LONG and bar.close > snap.vah and z < 2.0:
                if self.vp.is_lvn(bar.close, threshold_ratio=p.lvn_threshold):
                    return PendingOrder("BREAKOUT", side=1, is_maker=False, signal_ts=bar.timestamp)
            elif regime == Regime.SHORT and bar.close < snap.val and z > -2.0:
                if self.vp.is_lvn(bar.close, threshold_ratio=p.lvn_threshold):
                    return PendingOrder("BREAKOUT", side=-1, is_maker=False, signal_ts=bar.timestamp)

        return None

    def _calc_unrealized(self, mark_price: float) -> float:
        if self.position is None:
            return 0.0
        return self.position.side * (mark_price - self.position.entry_price) * self.position.filled_size

    @staticmethod
    def aggregate_trades(sub: List[TradeRecord]) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"trades": 0, "win_rate": 0.0, "expectancy_usd": 0.0, "expectancy_r": 0.0, "net_pnl": 0.0}
        wins = sum(1 for t in sub if t.net_pnl > 0)
        net_sum = sum(t.net_pnl for t in sub)
        r_sum = sum(t.net_r for t in sub)
        return {
            "trades": n,
            "win_rate": round(wins / n, 4),
            "expectancy_usd": round(net_sum / n, 4),
            "expectancy_r": round(r_sum / n, 4),
            "net_pnl": round(net_sum, 2),
        }

    def build_report(self) -> Dict[str, Any]:
        trades = self.ledger.trades
        tradable_days = (
            (self.last_ts - self.eval_start_ts) / MS_DAY
            if (self.eval_start_ts is not None and self.last_ts is not None and self.last_ts > self.eval_start_ts)
            else 0.0
        )
        sample_mode = (
            "WALK_FORWARD_ELIGIBLE"
            if tradable_days >= self.cfg.params.min_walk_forward_days
            else "EXPLORATORY_ONLY"
        )

        _agg = self.aggregate_trades
        ending_mtm = self.ledger.mtm_curve[-1][1] if self.ledger.mtm_curve else self.ledger.cash
        neutral_trades = [t for t in trades if t.exit_reason == "VEGAS_NEUTRAL_EXIT"]

        return {
            "symbol": self.symbol,
            "fee_tier": self.cfg.fee_tier.value,
            "vp_method": self.vp_method_tag,
            "eval_start_ts": self.eval_start_ts,
            "tradable_days": round(tradable_days, 2),
            "sample_mode": sample_mode,
            "initial_cash": self.ledger.initial_cash,
            "ending_mtm_equity": round(ending_mtm, 2),
            "ending_cash": round(self.ledger.cash, 2),
            "mtm_max_drawdown_pct": round(self.ledger.max_mtm_dd_pct * 100.0, 3),
            "overall": _agg(trades),
            "cost_attribution": {
                "gross_pnl": round(sum(t.gross_pnl for t in trades), 2),
                "total_fees": round(sum(t.fee_cost for t in trades), 2),
                "total_funding_pnl": round(self.ledger.funding_long_pnl + self.ledger.funding_short_pnl, 2),
                "funding_long_pnl": round(self.ledger.funding_long_pnl, 2),
                "funding_short_pnl": round(self.ledger.funding_short_pnl, 2),
                "missing_funding_hours": self.ledger.missing_funding_hours,
            },
            "breakdown": {
                "LONG": _agg([t for t in trades if t.side == 1]),
                "SHORT": _agg([t for t in trades if t.side == -1]),
                "BREAKOUT": _agg([t for t in trades if t.signal_type == "BREAKOUT"]),
                "PULLBACK": _agg([t for t in trades if t.signal_type == "PULLBACK"]),
                "TAKE_PROFIT": _agg([t for t in trades if t.exit_reason == "TAKE_PROFIT"]),
                "STOP_LOSS": _agg([t for t in trades if t.exit_reason == "STOP_LOSS"]),
                "VEGAS_NEUTRAL_EXIT": _agg(neutral_trades),
            },
            "neutral_band_audit": {
                "trigger_count": self.ledger.neutral_exit_count,
                "share_of_all_exits": round(len(neutral_trades) / len(trades), 4) if trades else 0.0,
                "avg_exit_r": round(sum(t.net_r for t in neutral_trades) / len(neutral_trades), 4)
                if neutral_trades
                else 0.0,
            },
            "mtm_curve": self.ledger.mtm_curve,
            "trades_raw": trades,
        }


# ============================================================
# 5. 双标的简单合并报告、快照加载与 CLI 入口
# ============================================================
def build_simple_merged_report(btc_rep: Dict[str, Any], eth_rep: Dict[str, Any]) -> Dict[str, Any]:
    """两个独立纸面账的简单等时间戳合并汇总（不含联合仓位上限约束）"""
    btc_map = dict(btc_rep["mtm_curve"])
    eth_map = dict(eth_rep["mtm_curve"])
    common_ts = sorted(set(btc_map.keys()) & set(eth_map.keys()))

    peak = 0.0
    max_dd = 0.0
    for ts in common_ts:
        eq = btc_map[ts] + eth_map[ts]
        if eq > peak:
            peak = eq
        if peak > 0:
            max_dd = max(max_dd, (peak - eq) / peak)

    all_trades: List[TradeRecord] = btc_rep["trades_raw"] + eth_rep["trades_raw"]
    n = len(all_trades)
    net_sum = sum(t.net_pnl for t in all_trades)
    r_sum = sum(t.net_r for t in all_trades)

    return {
        "mode": "SIMPLE_MERGED_INDEPENDENT_BOOKS",
        "initial_total_cash": btc_rep["initial_cash"] + eth_rep["initial_cash"],
        "ending_total_mtm": round(btc_rep["ending_mtm_equity"] + eth_rep["ending_mtm_equity"], 2),
        "combined_mtm_max_dd_pct": round(max_dd * 100.0, 3),
        "total_trades": n,
        "post_cost_expectancy_usd": round(net_sum / n, 4) if n else 0.0,
        "post_cost_expectancy_r": round(r_sum / n, 4) if n else 0.0,
        "total_net_pnl": round(net_sum, 2),
    }


def load_snapshot_symbol(snapshot_dir: Path, sym: str) -> Tuple[List[Bar], Dict[int, float]]:
    df_15m = pd.read_parquet(snapshot_dir / f"{sym.lower()}_15m.parquet").sort_values("timestamp")
    df_fund = pd.read_parquet(snapshot_dir / f"{sym.lower()}_funding_1h.parquet")

    bars = [
        Bar(int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
        for r in df_15m.itertuples(index=False)
    ]
    fund_map = {int(r.timestamp): float(r.signed_hourly_rate) for r in df_fund.itertuples(index=False)}
    return bars, fund_map


def run_suite(snapshot_dir: Path, fee_tier: FeeTier, initial_capital: float = 10_000.0) -> None:
    btc_bars, btc_fund = load_snapshot_symbol(snapshot_dir, "BTC")
    eth_bars, eth_fund = load_snapshot_symbol(snapshot_dir, "ETH")

    scenarios: List[Tuple[str, SensitivityConfig]] = [
        ("baseline", SensitivityConfig("pessimistic", 0.0, 1.0)),
        ("entry_bar_sl=optimistic", SensitivityConfig("optimistic", 0.0, 1.0)),
        ("tp_slippage=2bps", SensitivityConfig("pessimistic", 2.0, 1.0)),
        ("tp_slippage=5bps", SensitivityConfig("pessimistic", 5.0, 1.0)),
        ("partial_fill=0.7", SensitivityConfig("pessimistic", 0.0, 0.7)),
        ("partial_fill=0.5", SensitivityConfig("pessimistic", 0.0, 0.5)),
    ]

    summary_rows: List[Dict[str, Any]] = []
    for name, sens in scenarios:
        cfg = RunConfig(fee_tier=fee_tier, initial_capital_per_symbol=initial_capital, sensitivity=sens)
        btc_rep = SymbolBacktestV0("BTC", cfg).run(btc_bars, btc_fund)
        eth_rep = SymbolBacktestV0("ETH", cfg).run(eth_bars, eth_fund)
        merged = build_simple_merged_report(btc_rep, eth_rep)

        if name == "baseline":
            print("\n=== BASELINE DETAIL (FROZEN PARAMS) ===")
            for rep in (btc_rep, eth_rep):
                clean = {k: v for k, v in rep.items() if k not in ("mtm_curve", "trades_raw")}
                print(json.dumps(clean, indent=2, ensure_ascii=False))
            print("\n=== SIMPLE MERGED REPORT ===")
            print(json.dumps(merged, indent=2, ensure_ascii=False))

        summary_rows.append(
            {
                "scenario": name,
                "btc_trades": btc_rep["overall"]["trades"],
                "btc_exp_R": btc_rep["overall"]["expectancy_r"],
                "btc_mtm_dd%": btc_rep["mtm_max_drawdown_pct"],
                "eth_trades": eth_rep["overall"]["trades"],
                "eth_exp_R": eth_rep["overall"]["expectancy_r"],
                "eth_mtm_dd%": eth_rep["mtm_max_drawdown_pct"],
                "merged_exp_R": merged["post_cost_expectancy_r"],
                "merged_dd%": merged["combined_mtm_max_dd_pct"],
            }
        )

    print("\n=== SENSITIVITY MATRIX ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Lighter BTC/ETH v0 frozen backtest or walk-forward suite.")
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--fee-tier", choices=["standard", "premium"], required=True)
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--walk-forward", action="store_true", help="Run locked-parameter walk-forward (spec v0.1.1).")
    parser.add_argument("--folds", type=str, default="1-5,5-tail", help="Fold selector, e.g. '1-5,5-tail' or '1,4'.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save walk-forward JSON/CSV artifacts.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.walk_forward:
        try:
            from lighter_v0.walk_forward_v0 import run_walk_forward_cli
        except ImportError:
            from walk_forward_v0 import run_walk_forward_cli

        run_walk_forward_cli(
            snapshot_dir=args.snapshot_dir,
            fee_tier=FeeTier(args.fee_tier),
            initial_capital=args.capital,
            folds_arg=args.folds,
            output_dir=args.output_dir,
        )
    else:
        run_suite(args.snapshot_dir, FeeTier(args.fee_tier), args.capital)


if __name__ == "__main__":
    main()