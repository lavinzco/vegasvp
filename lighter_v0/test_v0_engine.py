import pytest

from backtest_v0 import (
    Bar,
    FeeTier,
    FourHourSynthesizer,
    FrozenParams,
    MS_15M,
    MS_1H,
    MS_4H,
    MS_DAY,
    PaperLedger,
    PendingOrder,
    RunConfig,
    SensitivityConfig,
    SymbolBacktestV0,
    WindowUniformVolumeProfileV0,
)
from probe_lighter_snapshot import normalize_lighter_funding


# ============================================================
# 1. Lighter 资金费符号与多空双向现金流测试
# ============================================================
def test_normalize_lighter_funding_direction_and_percent() -> None:
    # 0.0012% 小时费率 -> 0.000012 小数
    assert normalize_lighter_funding("0.0012", "long", direction_meaning="payer") == pytest.approx(0.000012)
    assert normalize_lighter_funding("0.0012", "short", direction_meaning="payer") == pytest.approx(-0.000012)
    assert normalize_lighter_funding("0", "short", direction_meaning="payer") == 0.0


@pytest.mark.parametrize(
    "side,signed_rate,expected_cf",
    [
        (+1, +0.0001, -1.0),   # 正费率：多头付钱
        (-1, +0.0001, +1.0),   # 正费率：空头收钱
        (+1, -0.0001, +1.0),   # 负费率：多头收钱
        (-1, -0.0001, -1.0),   # 负费率：空头付钱
    ],
)
def test_ledger_hourly_funding_four_quadrants(side: int, signed_rate: float, expected_cf: float) -> None:
    ledger = PaperLedger("BTC", initial_cash=10_000.0, fee_tier=FeeTier.STANDARD)
    # 名义价值 = 0.1 * 100,000 = 10,000 USD；10,000 * 0.0001 = 1.0 USD
    cf = ledger.apply_hourly_funding(side=side, filled_size=0.1, mark_price=100_000.0, signed_hourly_rate=signed_rate)
    assert cf == pytest.approx(expected_cf)
    assert ledger.cash == pytest.approx(10_000.0 + expected_cf)


# ============================================================
# 2. 15m 合成 4h 严格对齐与无未来函数测试
# ============================================================
def test_four_hour_synthesizer_exact_alignment_and_no_lookahead() -> None:
    synth = FourHourSynthesizer()
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)  # 精确 UTC 4h 起点

    emitted_all = []
    for i in range(16):
        b = Bar(
            timestamp=t0 + i * MS_15M,
            open=100.0 + i,
            high=105.0 + i,
            low=95.0 - i,
            close=101.0 + i,
            volume=10.0,
        )
        out = synth.push_15m(b)
        if i < 15:
            # 03:30 之前绝不提前吐出 4h 棒
            assert out == []
        else:
            assert len(out) == 1
            emitted_all.extend(out)

    b4 = emitted_all[0]
    assert b4.timestamp == t0
    assert b4.open == 100.0
    assert b4.high == 120.0
    assert b4.low == 80.0
    assert b4.close == 116.0
    assert b4.volume == pytest.approx(160.0)


def test_four_hour_synthesizer_flushes_on_missing_boundary_bar() -> None:
    synth = FourHourSynthesizer()
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)

    # 仅推送第 0 根，跳过 03:45，直接推送下一周期 04:00
    assert synth.push_15m(Bar(t0, 100, 110, 90, 105, 50)) == []
    out = synth.push_15m(Bar(t0 + MS_4H, 106, 112, 102, 108, 60))
    assert len(out) == 1
    assert out[0].timestamp == t0
    assert out[0].close == 105.0


# ============================================================
# 3. 预热期零泄漏 & 回踩信号不等待 288 根 VP 测试
# ============================================================
def test_pullback_readiness_decoupled_from_vp() -> None:
    cfg = RunConfig(fee_tier=FeeTier.STANDARD)
    eng = SymbolBacktestV0("BTC", cfg)

    # 仅喂入 4h Vegas(169) 与 15m VWAP(288)，刻意不喂满 VP
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    for i in range(169):
        eng.vegas.update(Bar(t0 + i * MS_4H, 100, 101, 99, 100.5, 10), close_event_ts=t0 + i * MS_4H)
    for i in range(288):
        eng.vwap.update(Bar(t0 + i * MS_15M, 100, 101, 99, 100.5, 10))

    assert eng.vp.is_ready is False
    assert eng.pullback_ready is True
    assert eng.breakout_ready is False


def test_warmup_zero_performance_leakage_and_sample_gate() -> None:
    cfg = RunConfig(fee_tier=FeeTier.STANDARD)
    eng = SymbolBacktestV0("ETH", cfg)
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)

    # 造 35 天 15m 数据（28.2 天预热 + 约 6.8 天有效交易期 < 180 天）
    total_bars = 35 * 96
    bars = [
        Bar(t0 + i * MS_15M, 2000.0 + i * 0.05, 2005.0 + i * 0.05, 1995.0 + i * 0.05, 2002.0 + i * 0.05, 100.0)
        for i in range(total_bars)
    ]
    rep = eng.run(bars, funding_map={})

    assert rep["eval_start_ts"] is not None
    # 正式曲线起点绝不早于 eval_start_ts
    assert eng.ledger.mtm_curve[0][0] >= rep["eval_start_ts"]
    for tr in eng.ledger.trades:
        assert tr.entry_ts >= rep["eval_start_ts"]
    assert rep["sample_mode"] == "EXPLORATORY_ONLY"


# ============================================================
# 4. VP v0 体积守恒与三项敏感性撮合精度测试
# ============================================================
def test_vp_v0_method_tag_and_volume_conservation() -> None:
    vp = WindowUniformVolumeProfileV0(window=10, num_bins=20)
    t0 = 1_700_000_000_000
    for i in range(10):
        vp.update(Bar(t0 + i * MS_15M, 100 + i, 105 + i, 98 + i, 102 + i, 25.0))
    assert vp.snapshot is not None
    assert vp.snapshot.method == "v0_window_rebucket_hl_uniform_not_tick"
    assert sum(vp.snapshot.bucket_vols) == pytest.approx(250.0, rel=1e-6)


def test_sensitivity_entry_bar_sl_pessimistic_vs_optimistic() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    # 同一根入场棒：开盘 100，盘中跌破 1.2% 止损位(98.8)到 98.0，收盘回到 100.5
    entry_bar = Bar(t0, open=100.0, high=101.0, low=98.0, close=100.5, volume=10.0)

    for mode, expect_stopped in [("pessimistic", True), ("optimistic", False)]:
        cfg = RunConfig(
            fee_tier=FeeTier.STANDARD,
            sensitivity=SensitivityConfig(entry_bar_sl_mode=mode),
        )
        eng = SymbolBacktestV0("BTC", cfg)
        eng.eval_start_ts = t0
        eng.pending = PendingOrder("PULLBACK", side=1, is_maker=True, signal_ts=t0 - MS_15M)
        eng.step(entry_bar, funding_map={})

        if expect_stopped:
            assert eng.position is None
            assert len(eng.ledger.trades) == 1
            assert eng.ledger.trades[0].exit_reason == "STOP_LOSS"
        else:
            assert eng.position is not None
            assert len(eng.ledger.trades) == 0


def test_sensitivity_tp_slippage_and_partial_fill_no_refill() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    bar_entry = Bar(t0, open=100.0, high=100.5, low=99.5, close=100.2, volume=10.0)
    # 2.5R 止盈位 = 100 * (1 + 0.012 * 2.5) = 103.0
    bar_tp = Bar(t0 + MS_15M, open=100.2, high=103.5, low=100.0, close=103.2, volume=10.0)

    def _run_case(tp_slip: float, fill_ratio: float):
        cfg = RunConfig(
            fee_tier=FeeTier.STANDARD,
            sensitivity=SensitivityConfig("pessimistic", tp_slippage_bps=tp_slip, partial_fill_ratio=fill_ratio),
        )
        eng = SymbolBacktestV0("BTC", cfg)
        eng.eval_start_ts = t0
        eng.pending = PendingOrder("PULLBACK", side=1, is_maker=True, signal_ts=t0 - MS_15M)
        eng.step(bar_entry, {})
        eng.step(bar_tp, {})
        return eng.ledger.trades[0]

    tr_base = _run_case(0.0, 1.0)
    tr_slip = _run_case(5.0, 1.0)
    tr_half = _run_case(0.0, 0.5)

    assert tr_base.net_pnl == pytest.approx(250.0, rel=1e-6)  # 100 USD 风险 * 2.5R
    assert tr_slip.exit_price == pytest.approx(103.0 * (1.0 - 0.0005))
    assert tr_slip.net_pnl < tr_base.net_pnl
    # 部分成交 0.5 且不补单：实成仓位与净盈亏精确减半
    assert tr_half.filled_size == pytest.approx(tr_base.planned_size * 0.5)
    assert tr_half.net_pnl == pytest.approx(tr_base.net_pnl * 0.5, rel=1e-6)


def test_mtm_drawdown_captures_intraday_unrealized_loss() -> None:
    ledger = PaperLedger("BTC", initial_cash=10_000.0, fee_tier=FeeTier.STANDARD)
    ledger.record_mtm(1, unrealized_pnl=0.0)
    ledger.record_mtm(2, unrealized_pnl=-500.0)  # 盘中浮亏 5%
    ledger.record_mtm(3, unrealized_pnl=200.0)   # 最终浮盈
    assert ledger.max_mtm_dd_pct == pytest.approx(0.05)