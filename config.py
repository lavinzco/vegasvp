"""策略参数与场所费率/账户档配置（参数化，不写死单一交易所）。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class VenueProfile:
    name: str
    account_tier: str
    maker_fee: float                    # 小数，例如 0.00015 = 0.015%
    taker_fee: float                    # 小数，例如 0.00045 = 0.045%
    taker_cancel_delay_ms: int = 0      # Lighter Standard=300ms, Premium=140ms
    base_ioc_slippage_bps: float = 2.0
    delay_slippage_bps_per_100ms: float = 1.5
    max_bar_participation: float = 0.15         # IOC / MARKET 单棒最大可吃成交量占比
    post_only_max_participation: float = 0.15   # Post-Only 单棒最大可成交量占比


VENUE_PROFILES: dict[str, VenueProfile] = {
    "hyperliquid_perp": VenueProfile(
        name="hyperliquid",
        account_tier="base",
        maker_fee=0.00015,              # 文档基准 0.015%
        taker_fee=0.00045,              # 文档基准 0.045%
        taker_cancel_delay_ms=0,
        base_ioc_slippage_bps=2.0,
        delay_slippage_bps_per_100ms=1.5,
    ),
    "lighter_standard": VenueProfile(
        name="lighter",
        account_tier="standard",
        maker_fee=0.0,                  # 文档基准 0%
        taker_fee=0.0,                  # 文档基准 0%
        taker_cancel_delay_ms=300,      # Standard Taker / 撤改 300ms 延迟
        base_ioc_slippage_bps=2.0,
        delay_slippage_bps_per_100ms=1.8,
    ),
    "lighter_premium": VenueProfile(
        name="lighter",
        account_tier="premium",
        maker_fee=0.00004,              # 文档基础档 0.004%
        taker_fee=0.00028,              # 文档基础档 0.028%
        taker_cancel_delay_ms=140,      # 文档基础档吃单延迟 140ms
        base_ioc_slippage_bps=1.5,
        delay_slippage_bps_per_100ms=1.5,
    ),
}


@dataclass(frozen=True)
class StrategyConfig:
    vwap_window_15m: int = 96           # 15m Rolling VWAP = 24h
    vp_window_15m: int = 288            # 15m Volume Profile = 72h
    vp_num_bins: int = 48
    vp_value_area_pct: float = 0.70
    lvn_ratio_threshold: float = 0.35   # 桶成交量低于均值 35% 视为低量真空区
    lvn_scan_bins: int = 3              # 沿突破方向向前扫描的桶数
    vegas_fast: int = 12
    vegas_slow_1: int = 144
    vegas_slow_2: int = 169
    close_on_vegas_neutral: bool = True # 4H Vegas 转中性时是否平仓
    risk_per_trade_pct: float = 0.01
    initial_stop_pct: float = 0.012
    take_profit_r: float = 2.5
    trailing_trigger_r: float = 1.2
    trailing_stop_pct: float = 0.008
    ioc_limit_buffer_bps: float = 15.0  # IOC 突破单限价保护缓冲（bps）
    pullback_max_dist_pct: float = 0.008
    # 预留扩展接口参数（本阶段默认关闭）
    anchored_vwap_start_ms: int | None = None
    vp_long_window_15m: int | None = None
