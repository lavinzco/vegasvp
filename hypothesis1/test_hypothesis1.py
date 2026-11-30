from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import pytest

from hypothesis1.cli import (
    evaluate_confirm_verdict,
    run_discovery,
    validate_preregistration,
    verify_no_lookahead_perturbation,
)
from hypothesis1.engine import (
    DISCOVERY_START_TS,
    MS_15M,
    MS_4H,
    Bar,
    CostConfig,
    DelayPriceResolver,
    Hypothesis1Engine,
    Hypothesis1FrozenParams,
    PendingAction,
    TradeRecord,
)


def _make_bars(start_ts: int, n: int, base: float = 100.0) -> list[Bar]:
    return [Bar(start_ts + i * MS_15M, base + i * 0.05, base + i * 0.05 + 0.5, base + i * 0.05 - 0.5, base + i * 0.05 + 0.1, 100.0) for i in range(n)]


def test_frozen_params() -> None:
    p = Hypothesis1FrozenParams()
    assert (p.ema_4h_period, p.atr_4h_period, p.vol_gate_4h_lookback, p.donchian_15m_lookback, p.vol_15m_mult) == (100, 14, 100, 96, 1.5)
    assert (p.init_sl_atr_mult, p.chandelier_atr_mult, p.risk_per_trade_pct) == (2.0, 3.0, 0.01)


def test_no_lookahead_perturbation() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    bars = _make_bars(t0, 2400)
    assert verify_no_lookahead_perturbation(bars, t0 + 1900 * MS_15M, t0 + 2400 * MS_15M) is True


def test_chandelier_updates_only_for_next_bar() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    eng = Hypothesis1Engine("BTC", cost_cfg=CostConfig(entry_slippage_bps=0.0, exit_slippage_bps=0.0, taker_fee_rate=0.0))
    eng.atr_15m.value = 1.0
    eng.pending = PendingAction("ENTRY", side=1, signal_ts=t0 - MS_15M, signal_atr_15m=1.0)
    bars = [Bar(t0, 100.0, 121.0, 98.5, 120.0, 100.0), Bar(t0 + MS_15M, 120.0, 121.0, 119.5, 120.5, 100.0)]
    rep = eng.run_window(bars, {}, t0, t0 + 2 * MS_15M)
    assert len(rep["trades_raw"]) == 0 and rep["open_positions_count_at_end"] == 1
    assert eng.position is not None and eng.position.stop_loss > 98.0


def test_v011_conservative_sl_and_gap_pricing() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    resolver = DelayPriceResolver("one_minute_open", bars_1m={t0 + MS_15M: 102.0})
    eng = Hypothesis1Engine(
        "ETH",
        cost_cfg=CostConfig(fee_tier="plus", taker_fee_rate=0.00005, entry_slippage_bps=0.0, exit_slippage_bps=5.0, delay_model="one_minute_open"),
        delay_resolver=resolver,
    )
    eng.atr_15m.value = 1.0
    eng.pending = PendingAction("ENTRY", side=1, signal_ts=t0 - MS_15M, signal_atr_15m=1.0)
    bars = [Bar(t0, 100.0, 100.5, 99.5, 100.0, 100.0), Bar(t0 + MS_15M, 96.0, 97.0, 95.0, 96.5, 100.0)]
    rep = eng.run_window(bars, {}, t0, t0 + 2 * MS_15M)
    assert len(rep["trades_raw"]) == 1
    assert rep["trades_raw"][0].exit_reason == "STOP_LOSS"
    assert rep["stop_touch_time_unresolved"] is True
    assert rep["trades_raw"][0].exit_price == pytest.approx(96.0 * (1.0 - 0.0005), rel=1e-6)


def test_discovery_report_sanitized(tmp_path: Path) -> None:
    t0 = DISCOVERY_START_TS - 200 * MS_15M
    bars = _make_bars(t0, 260)
    df = pd.DataFrame([{"timestamp": b.timestamp, "open": b.open, "high": b.high, "low": b.low, "close": b.close, "volume": b.volume} for b in bars])
    df.to_parquet(tmp_path / "btc_15m.parquet", index=False)
    df.to_parquet(tmp_path / "eth_15m.parquet", index=False)

    rep = run_discovery(tmp_path, tmp_path / "out")
    dumped = json.dumps(rep)
    for forbidden in ("net_pnl", "expectancy", "drawdown", "win_rate", "overall_verdict"):
        assert forbidden not in dumped


def test_prereg_gate_and_confirm_pass_blockers() -> None:
    ok, missing = validate_preregistration({"rule_doc_version": "v0.1"})
    assert ok is False and len(missing) > 0

    def _tr(sym: str, side: int) -> TradeRecord:
        return TradeRecord(sym, side, "EMA_REVERSE_EXIT", 1, 2, 100.0, 105.0, 1.0, 100.0, 500.0, 1.0, 0.0)

    folds = {
        fid: {sym: {"entry_count": 12, "mtm_max_drawdown_pct": 5.0, "trades_raw": [_tr(sym, 1)] * 6 + [_tr(sym, -1)] * 6} for sym in ("BTC", "ETH")}
        for fid in ("1", "2")
    }
    bad_cost = CostConfig(fee_tier="standard", taker_fee_rate=0.0, delay_model="none", funding_sign_verified_by_human=False)
    verdict = evaluate_confirm_verdict(folds, bad_cost, {"confirm_data_has_l1_or_1m": False, "funding_sign_verified_by_human": False})
    assert verdict["overall_verdict"] == "INCONCLUSIVE_NOT_PASS"
    assert len(verdict["pass_blockers"]) == 3