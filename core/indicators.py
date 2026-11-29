"""多周期指标：4H Vegas 通道、15m Rolling VWAP、K 线分桶 Volume Profile 与双向 LVN 判定。"""

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from core.models import Candle, Side


class AnchoredVWAPProvider(Protocol):
    """预留 Anchored VWAP 扩展接口（本阶段非完成条件）。"""
    def update(self, bar: Candle) -> None: ...
    def value(self) -> float | None: ...


class DualWindowVPProvider(Protocol):
    """预留双窗口 Volume Profile 扩展接口（本阶段非完成条件）。"""
    def update(self, bar: Candle) -> None: ...
    def short_profile(self) -> "VolumeProfileSnapshot | None": ...
    def long_profile(self) -> "VolumeProfileSnapshot | None": ...


@dataclass(frozen=True)
class VolumeProfileSnapshot:
    bin_edges: np.ndarray       # 长度 = num_bins + 1
    bin_volumes: np.ndarray     # 长度 = num_bins
    poc: float
    vah: float
    val: float
    mean_bin_vol: float


def build_volume_profile(
    bars: list[Candle],
    num_bins: int = 48,
    value_area_pct: float = 0.70,
) -> VolumeProfileSnapshot | None:
    """基于已收盘 K 线 [t-window, ..., t-1] 做成交量分桶，绝不包含当前判断棒 t。"""
    if len(bars) < 10:
        return None

    lows = np.array([b.low for b in bars], dtype=float)
    highs = np.array([b.high for b in bars], dtype=float)
    min_p, max_p = float(lows.min()), float(highs.max())
    if max_p <= min_p:
        return None

    edges = np.linspace(min_p, max_p, num_bins + 1)
    vols = np.zeros(num_bins, dtype=float)

    for b in bars:
        if b.volume <= 0:
            continue
        lo_idx = int(np.searchsorted(edges, b.low, side="right") - 1)
        hi_idx = int(np.searchsorted(edges, b.high, side="right") - 1)
        lo_idx = max(0, min(num_bins - 1, lo_idx))
        hi_idx = max(0, min(num_bins - 1, hi_idx))
        span = hi_idx - lo_idx + 1
        vols[lo_idx : hi_idx + 1] += b.volume / span

    total_vol = float(vols.sum())
    if total_vol <= 0:
        return None

    poc_idx = int(np.argmax(vols))
    poc = float((edges[poc_idx] + edges[poc_idx + 1]) * 0.5)

    target = total_vol * value_area_pct
    acc = float(vols[poc_idx])
    left = right = poc_idx
    while acc < target and (left > 0 or right < num_bins - 1):
        left_v = float(vols[left - 1]) if left > 0 else -1.0
        right_v = float(vols[right + 1]) if right < num_bins - 1 else -1.0
        if right_v >= left_v:
            right += 1
            acc += right_v
        else:
            left -= 1
            acc += left_v

    return VolumeProfileSnapshot(
        bin_edges=edges,
        bin_volumes=vols,
        poc=poc,
        vah=float(edges[right + 1]),
        val=float(edges[left]),
        mean_bin_vol=total_vol / num_bins,
    )


def is_lvn_zone(
    vp: VolumeProfileSnapshot,
    price: float,
    direction: Side,
    scan_bins: int = 3,
    lvn_ratio_threshold: float = 0.35,
) -> bool:
    """
    判断 price 沿 direction 前方的区域是否处于低量真空区 (LVN)：
    - LONG : 扫描 price 所在桶及上方共 scan_bins 个桶
    - SHORT: 扫描 price 所在桶及下方共 scan_bins 个桶（修复只往上方累加的问题）
    """
    n = len(vp.bin_volumes)
    idx = int(np.searchsorted(vp.bin_edges, price, side="right") - 1)
    idx = max(0, min(n - 1, idx))

    if direction == "LONG":
        end = min(n, idx + scan_bins)
        window = vp.bin_volumes[idx:end]
    else:
        start = max(0, idx - scan_bins + 1)
        window = vp.bin_volumes[start : idx + 1]

    if len(window) == 0 or vp.mean_bin_vol <= 0:
        return False
    return float(window.mean()) <= vp.mean_bin_vol * lvn_ratio_threshold


class Vegas4HState:
    """4H Vegas 通道（EMA12 vs EMA144/169），仅由已收盘 4H K 线推进。"""

    def __init__(self, fast: int = 12, slow_1: int = 144, slow_2: int = 169) -> None:
        self.a_fast = 2.0 / (fast + 1)
        self.a_s1 = 2.0 / (slow_1 + 1)
        self.a_s2 = 2.0 / (slow_2 + 1)
        self.ema_fast: float | None = None
        self.ema_s1: float | None = None
        self.ema_s2: float | None = None
        self.bars_seen = 0
        self.min_warmup = slow_2

    def update(self, bar: Candle) -> None:
        if bar.timeframe != "4h":
            raise ValueError(f"Vegas4HState 仅接受 4h K线，收到 {bar.timeframe}")
        c = bar.close
        if self.ema_fast is None:
            self.ema_fast = self.ema_s1 = self.ema_s2 = c
        else:
            self.ema_fast = self.a_fast * c + (1 - self.a_fast) * self.ema_fast
            self.ema_s1 = self.a_s1 * c + (1 - self.a_s1) * self.ema_s1
            self.ema_s2 = self.a_s2 * c + (1 - self.a_s2) * self.ema_s2
        self.bars_seen += 1

    def bias(self) -> Side | None:
        if self.bars_seen < self.min_warmup or self.ema_fast is None:
            return None
        hi = max(self.ema_s1, self.ema_s2)
        lo = min(self.ema_s1, self.ema_s2)
        if self.ema_fast > hi:
            return "LONG"
        if self.ema_fast < lo:
            return "SHORT"
        return None


class RollingVWAP:
    """15m Rolling VWAP（默认 96 根 = 24h）。"""

    def __init__(self, window: int = 96) -> None:
        self.buf: deque[tuple[float, float]] = deque(maxlen=window)

    def update(self, bar: Candle) -> None:
        tp = (bar.high + bar.low + bar.close) / 3.0
        self.buf.append((tp * bar.volume, bar.volume))

    def value(self) -> float | None:
        if not self.buf:
            return None
        pv = sum(x[0] for x in self.buf)
        v = sum(x[1] for x in self.buf)
        return pv / v if v > 0 else None
