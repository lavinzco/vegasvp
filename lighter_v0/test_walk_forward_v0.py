from datetime import datetime
import pytest

from lighter_v0.backtest_v0 import Bar, FeeTier, FrozenParams, MS_15M, MS_4H, PendingOrder, RunConfig, SymbolBacktestV0, TradeRecord
from lighter_v0.walk_forward_v0 import FOLD_SPECS, FoldSpec, HKT, evaluate_failure_rules, parse_folds_arg, run_single_fold_symbol


def _make_uptrend_bars(start_ts: int, count: int, base_px: float = 100.0) -> list[Bar]:
    return [Bar(start_ts + i * MS_15M, base_px + i * 0.02, base_px + i * 0.02 + 0.3, base_px + i * 0.02 - 0.3, base_px + i * 0.02 + 0.1, 100.0) for i in range(count)]


def test_frozen_params_unchanged() -> None:
    p = FrozenParams()
    assert (p.risk_per_trade_pct, p.stop_loss_pct, p.reward_risk_ratio, p.lvn_threshold) == (0.01, 0.012, 2.5, 0.35)
    assert (p.vegas_4h_warmup_bars, p.vp_15m_window_bars, p.vwap_15m_window_bars, p.vp_num_bins, p.neutral_exit_enabled) == (169, 288, 288, 40, True)


def test_left_closed_right_open_no_double_count() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    warmup_n = 2880
    bars = _make_uptrend_bars(t0, warmup_n + 40)
    f1_s, mid, f2_e = t0 + warmup_n * MS_15M, t0 + (warmup_n + 20) * MS_15M, t0 + (warmup_n + 40) * MS_15M
    cfg = RunConfig(fee_tier=FeeTier.STANDARD)

    rep1 = SymbolBacktestV0("BTC", cfg).run_window(bars, {}, f1_s, mid)
    rep2 = SymbolBacktestV0("BTC", cfg).run_window(bars, {}, mid, f2_e)
    assert rep1["last_window_bar_ts"] == mid - MS_15M
    assert all(f1_s <= tr.entry_ts < mid for tr in rep1["trades_raw"])
    assert all(mid <= tr.entry_ts < f2_e for tr in rep2["trades_raw"])
    for k in ("1", "2", "3", "4"):
        assert FOLD_SPECS[k].test_end_ts == FOLD_SPECS[str(int(k) + 1)].test_start_ts


def test_test_window_resets_ledger_and_ignores_control_position() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    warmup_n = 2880
    bars = _make_uptrend_bars(t0, warmup_n + 200)
    fold = FoldSpec("iso", t0 + warmup_n * MS_15M, t0 + (warmup_n + 100) * MS_15M, t0 + (warmup_n + 100) * MS_15M, t0 + (warmup_n + 200) * MS_15M, True, "iso")
    res = run_single_fold_symbol("BTC", bars, {}, RunConfig(fee_tier=FeeTier.STANDARD), fold, "baseline", run_control=True)
    assert res["test"]["initial_cash"] == 10_000.0
    assert res["test"]["sample_mode"] == "WALK_FORWARD_FOLD"
    assert all(tr.entry_ts >= fold.test_start_ts for tr in res["test"]["trades_raw"])


def test_open_position_at_end_and_missing_last_bar_fallback() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    bars = [
        Bar(t0, 100.0, 100.4, 99.6, 100.2, 50.0),
        Bar(t0 + MS_15M, 100.2, 100.5, 99.8, 100.3, 50.0),
        Bar(t0 + 2 * MS_15M, 100.3, 100.4, 99.5, 99.7, 50.0),  # 刻意缺失 win_end - 15m
    ]
    eng = SymbolBacktestV0("BTC", RunConfig(fee_tier=FeeTier.STANDARD))
    eng.eval_start_ts = t0
    eng.pending = PendingOrder("PULLBACK", side=1, is_maker=True, signal_ts=t0 - MS_15M)
    rep = eng.run_window(bars, {}, t0, t0 + 4 * MS_15M)
    assert rep["overall"]["trades"] == 0
    assert rep["open_positions_count_at_end"] == 1
    assert rep["last_window_bar_ts"] == t0 + 2 * MS_15M
    assert rep["mtm_max_drawdown_pct"] > 0


def test_indicators_warmed_up_at_test_start_not_cold_start() -> None:
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % MS_4H)
    warmup_n = 169 * 16 + 16
    bars = _make_uptrend_bars(t0, warmup_n + 20)
    ts, te = t0 + warmup_n * MS_15M, t0 + (warmup_n + 20) * MS_15M
    cfg = RunConfig(fee_tier=FeeTier.STANDARD)

    cold = SymbolBacktestV0("ETH", cfg)
    cold.run_window(bars[warmup_n:], {}, ts, te)
    assert cold.vegas.is_ready is False

    warm = SymbolBacktestV0("ETH", cfg)
    warm.run_window(bars, {}, ts, te)
    assert warm.vegas.is_ready is True and warm.vwap.is_ready is True and warm.vp.is_ready is True


def test_redline_tristate_and_btc_only_removes_positive_wins() -> None:
    def _mk(sym: str, side: int, pnl: float) -> TradeRecord:
        ts = int(datetime(2026, 6, 15, 12, 0, tzinfo=HKT).timestamp() * 1000)
        return TradeRecord(sym, "BREAKOUT", "TAKE_PROFIT" if pnl > 0 else "STOP_LOSS", side, ts - MS_15M, ts, 1.0, 1.0, 100.0, 100.0 + pnl, 100.0, pnl, 0.0, 0.0)

    base, tp5 = {}, {}
    for fid in ("1", "2", "3", "4", "5"):
        b_tr = [_mk("BTC", -1, -50.0), _mk("BTC", -1, -40.0)] if fid == "1" else [_mk("BTC", -1, 100.0)]
        e_tr = [_mk("ETH", 1, 200.0)] if fid in ("1", "2") else [_mk("ETH", -1, 200.0)]
        base[fid] = {"BTC": {"test": {"trades_raw": b_tr, "mtm_max_drawdown_pct": 5.0}}, "ETH": {"test": {"trades_raw": e_tr, "mtm_max_drawdown_pct": 5.0}}}
        tp5[fid] = {"BTC": {"test": {"trades_raw": b_tr, "mtm_max_drawdown_pct": 5.5}}, "ETH": {"test": {"trades_raw": e_tr, "mtm_max_drawdown_pct": 5.5}}}

    j = evaluate_failure_rules({"baseline": base, "tp_slippage=5bps": tp5})
    assert j["redlines"]["1_eth_long"]["status"] == "INCONCLUSIVE_NOT_PASS"
    assert j["overall_verdict"] != "PASS"
    assert j["redlines"]["3_btc_fragility"]["per_fold"]["1"]["net_pnl_ex_top3_wins"] == -90.0


def test_parse_folds_main_excludes_tail() -> None:
    folds = parse_folds_arg("1-5,5-tail")
    assert [f.fold_id for f in folds] == ["1", "2", "3", "4", "5", "5-tail"]
    assert [f.fold_id for f in folds if f.is_main_fold] == ["1", "2", "3", "4", "5"]