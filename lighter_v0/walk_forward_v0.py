from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    from lighter_v0.backtest_v0 import (
        Bar,
        FeeTier,
        FrozenParams,
        RunConfig,
        SensitivityConfig,
        SymbolBacktestV0,
        TradeRecord,
        build_simple_merged_report,
        load_snapshot_symbol,
    )
except ImportError:
    from backtest_v0 import (
        Bar,
        FeeTier,
        FrozenParams,
        RunConfig,
        SensitivityConfig,
        SymbolBacktestV0,
        TradeRecord,
        build_simple_merged_report,
        load_snapshot_symbol,
    )

SPEC_VERSION = "v0.1.1"
BASE_COMMIT = "87177b747ff7c7cb2ce2d6281024f684771c0e7c"
HKT = timezone(timedelta(hours=8))
CONCENTRATED_ETH_MONTHS = frozenset({"2025-11", "2026-02", "2026-10"})
NEAR_ZERO_EXP_R_THRESHOLD = 0.02
ETH_FOLD4_DD_ABS_THRESHOLD_PCT = 36.610  # 28.610 + 8.0
ETH_FOLD4_DD_MEDIAN_DELTA_PCT = 8.0

MANDATORY_FAILURE_CONCLUSION = (
    "不能将当前 lighter_v0 视为有效策略；仍不得调整已冻结的 1% / 1.2% / 2.5R / 0.35 LVN，"
    "也不得恢复旧草稿或改写回踩/成交规则来硬凑正收益。"
    "应先在同一套切分上完成待补的开仓滑点与吃单延迟压力测试，以及资金费符号人工核对，"
    "再决定放弃或从底层逻辑重新立项。"
)


@dataclass(frozen=True)
class FoldSpec:
    fold_id: str
    control_start_ts: int
    control_end_ts: int
    test_start_ts: int
    test_end_ts: int
    is_main_fold: bool
    note: str


FOLD_SPECS: Dict[str, FoldSpec] = {
    "1": FoldSpec("1", 1739533500000, 1755171900000, 1755171900000, 1763120700000, True, "含 2025-11 上半月；不含最后 10 天"),
    "2": FoldSpec("2", 1747223100000, 1763120700000, 1763120700000, 1771069500000, True, "含 2025-11 下半月与 2026-02 上半月；不含最后 10 天"),
    "3": FoldSpec("3", 1755171900000, 1771069500000, 1771069500000, 1778759100000, True, "含 2026-02 下半月；约 89 天；不含最后 10 天"),
    "4": FoldSpec("4", 1763120700000, 1778759100000, 1778759100000, 1786707900000, True, "洁净折：完全不含 2025-11 / 2026-02 / 2026-10"),
    "5": FoldSpec("5", 1771069500000, 1786707900000, 1786707900000, 1794656700000, True, "不含最后 10 天，但含 2026-10"),
    "5-tail": FoldSpec("5-tail", 1772284500000, 1788009300000, 1788009300000, 1795959000000, False, "辅助折：含最后 10 天，不计入主折汇总"),
}

WALK_FORWARD_SCENARIOS: List[Tuple[str, SensitivityConfig]] = [
    ("baseline", SensitivityConfig("pessimistic", 0.0, 1.0)),
    ("tp_slippage=5bps", SensitivityConfig("pessimistic", 5.0, 1.0)),
    ("partial_fill=0.7", SensitivityConfig("pessimistic", 0.0, 0.7)),
    ("partial_fill=0.5", SensitivityConfig("pessimistic", 0.0, 0.5)),
]


def ts_to_hkt_str(ts_ms: Optional[int]) -> Optional[str]:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=HKT).strftime("%Y-%m-%d %H:%M")


def ts_to_hkt_month(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=HKT).strftime("%Y-%m")


def parse_folds_arg(folds_arg: str) -> List[FoldSpec]:
    selected: List[str] = []
    for token in (t.strip().lower() for t in folds_arg.split(",") if t.strip()):
        if token == "5-tail":
            if "5-tail" not in selected:
                selected.append("5-tail")
        elif "-" in token:
            lo_s, hi_s = token.split("-", 1)
            if not (lo_s.isdigit() and hi_s.isdigit()) or int(lo_s) > int(hi_s):
                raise ValueError(f"Invalid fold range token: {token!r}")
            for i in range(int(lo_s), int(hi_s) + 1):
                fid = str(i)
                if fid not in FOLD_SPECS:
                    raise ValueError(f"Unknown fold id: {fid!r}")
                if fid not in selected:
                    selected.append(fid)
        else:
            if token not in FOLD_SPECS:
                raise ValueError(f"Unknown fold id: {token!r}")
            if token not in selected:
                selected.append(token)
    if not selected:
        raise ValueError("No folds selected.")
    return [FOLD_SPECS[fid] for fid in selected]


def _raw_stats(trades: Sequence[TradeRecord]) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "net_pnl_raw": 0.0, "expectancy_usd_raw": 0.0, "expectancy_r_raw": 0.0}
    net_sum = sum(t.net_pnl for t in trades)
    r_sum = sum(t.net_r for t in trades)
    return {"trades": n, "net_pnl_raw": net_sum, "expectancy_usd_raw": net_sum / n, "expectancy_r_raw": r_sum / n}


def _strip_heavy_fields(rep: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rep.items() if k not in ("mtm_curve", "trades_raw")}


def _decorate_fold_report(rep: Dict[str, Any], fold: FoldSpec, window_role: str, scenario_name: str) -> Dict[str, Any]:
    rep["sample_mode"] = "WALK_FORWARD_FOLD"
    rep["spec_version"] = SPEC_VERSION
    rep["fold_id"] = fold.fold_id
    rep["is_main_fold"] = fold.is_main_fold
    rep["window_role"] = window_role
    rep["scenario"] = scenario_name
    rep["control_window_hkt"] = [ts_to_hkt_str(fold.control_start_ts), ts_to_hkt_str(fold.control_end_ts)]
    rep["test_window_hkt"] = [ts_to_hkt_str(fold.test_start_ts), ts_to_hkt_str(fold.test_end_ts)]
    rep["window_start_hkt"] = ts_to_hkt_str(rep.get("window_start_ts"))
    rep["window_end_hkt"] = ts_to_hkt_str(rep.get("window_end_ts"))
    rep["last_window_bar_hkt"] = ts_to_hkt_str(rep.get("last_window_bar_ts"))
    if rep.get("open_position_at_end") is not None:
        op = rep["open_position_at_end"]
        op["entry_hkt"] = ts_to_hkt_str(op["entry_ts"])
        op["mark_hkt"] = ts_to_hkt_str(op["mark_ts"])
    if window_role == "control_distribution_only":
        rep["excluded_from_failure_judgement"] = True
    return rep


def run_single_fold_symbol(
    symbol: str,
    bars_15m: List[Bar],
    funding_map: Dict[int, float],
    cfg: RunConfig,
    fold: FoldSpec,
    scenario_name: str,
    run_control: bool = True,
) -> Dict[str, Any]:
    test_rep = SymbolBacktestV0(symbol, cfg).run_window(bars_15m, funding_map, fold.test_start_ts, fold.test_end_ts)
    _decorate_fold_report(test_rep, fold, "test", scenario_name)

    control_rep: Optional[Dict[str, Any]] = None
    if run_control:
        control_rep = SymbolBacktestV0(symbol, cfg).run_window(bars_15m, funding_map, fold.control_start_ts, fold.control_end_ts)
        _decorate_fold_report(control_rep, fold, "control_distribution_only", scenario_name)

    return {"test": test_rep, "control": control_rep}


def trades_to_dataframe(trades: Sequence[TradeRecord], fold_id: str, scenario: str) -> pd.DataFrame:
    rows = [
        {
            "scenario": scenario,
            "fold_id": fold_id,
            "symbol": t.symbol,
            "side": "LONG" if t.side == 1 else "SHORT",
            "signal_type": t.signal_type,
            "exit_reason": t.exit_reason,
            "entry_ts": t.entry_ts,
            "exit_ts": t.exit_ts,
            "entry_hkt": ts_to_hkt_str(t.entry_ts),
            "exit_hkt": ts_to_hkt_str(t.exit_ts),
            "exit_month_hkt": ts_to_hkt_month(t.exit_ts),
            "planned_size": t.planned_size,
            "filled_size": t.filled_size,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "risk_usd_filled": t.risk_usd_filled,
            "gross_pnl": round(t.gross_pnl, 6),
            "fee_cost": round(t.fee_cost, 6),
            "funding_pnl": round(t.funding_pnl, 6),
            "net_pnl": round(t.net_pnl, 6),
            "net_r": round(t.net_r, 6),
        }
        for t in trades
    ]
    cols = [
        "scenario", "fold_id", "symbol", "side", "signal_type", "exit_reason",
        "entry_ts", "exit_ts", "entry_hkt", "exit_hkt", "exit_month_hkt",
        "planned_size", "filled_size", "entry_price", "exit_price", "risk_usd_filled",
        "gross_pnl", "fee_cost", "funding_pnl", "net_pnl", "net_r",
    ]
    return pd.DataFrame(rows, columns=cols)


def _is_neg_or_near_zero(stats_raw: Dict[str, Any]) -> Tuple[bool, str]:
    if stats_raw["net_pnl_raw"] < 0.0:
        return True, "negative"
    if stats_raw["expectancy_r_raw"] < NEAR_ZERO_EXP_R_THRESHOLD:
        return True, "near_zero"
    return False, "positive_above_threshold"


def evaluate_failure_rules(
    scenario_results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> Dict[str, Any]:
    main_ids = ["1", "2", "3", "4", "5"]
    baseline = scenario_results.get("baseline", {})
    missing_main = [fid for fid in main_ids if fid not in baseline]
    if missing_main:
        return {
            "spec_version": SPEC_VERSION,
            "overall_verdict": "INCONCLUSIVE_NOT_PASS",
            "reason": f"Missing required main folds in baseline: {missing_main}",
            "redlines": {},
            "mandatory_action_note": MANDATORY_FAILURE_CONCLUSION,
        }

    # 红线 1：ETH 多头在多数主折不稳（三态判定）
    eth_long_detail, eth_long_eligible, eth_long_bad = {}, [], []
    for fid in main_ids:
        tr = [t for t in baseline[fid]["ETH"]["test"]["trades_raw"] if t.side == 1]
        st = _raw_stats(tr)
        is_bad, tag = _is_neg_or_near_zero(st) if st["trades"] >= 1 else (False, "no_trades")
        eth_long_detail[fid] = {
            "trades": st["trades"],
            "net_pnl": round(st["net_pnl_raw"], 4),
            "expectancy_usd": round(st["expectancy_usd_raw"], 4),
            "expectancy_r": round(st["expectancy_r_raw"], 4),
            "classification": tag,
        }
        if st["trades"] >= 1:
            eth_long_eligible.append(fid)
            if is_bad:
                eth_long_bad.append(fid)

    k_long = len(eth_long_eligible)
    if k_long < 3:
        r1_status = "INCONCLUSIVE_NOT_PASS"
        r1_note = "ETH 多头含交易主折 < 3，不能宣称多头可重复，整体不得记为通过"
    elif len(eth_long_bad) >= (k_long // 2) + 1:
        r1_status = "FAIL"
        r1_note = f"ETH 多头在 {len(eth_long_bad)}/{k_long} 个主折为负或贴近零"
    else:
        r1_status = "PASS"
        r1_note = f"ETH 多头仅 {len(eth_long_bad)}/{k_long} 个主折为负或贴近零"

    # 红线 2：ETH 离开集中盈利月不稳
    eth_f4_rep = baseline["4"]["ETH"]["test"]
    eth_f4_raw = _raw_stats(eth_f4_rep["trades_raw"])
    eth_f4_dd = float(eth_f4_rep["mtm_max_drawdown_pct"])
    other_dd_median = statistics.median(float(baseline[fid]["ETH"]["test"]["mtm_max_drawdown_pct"]) for fid in ("1", "2", "3", "5"))
    f4_triggered = (
        eth_f4_raw["net_pnl_raw"] < 0.0
        or eth_f4_dd >= ETH_FOLD4_DD_ABS_THRESHOLD_PCT
        or eth_f4_dd >= (other_dd_median + ETH_FOLD4_DD_MEDIAN_DELTA_PCT)
    )

    all_main_eth = [t for fid in main_ids for t in baseline[fid]["ETH"]["test"]["trades_raw"]]
    ex_conc = [t for t in all_main_eth if ts_to_hkt_month(t.exit_ts) not in CONCENTRATED_ETH_MONTHS]
    ex_conc_raw = _raw_stats(ex_conc)
    ex_conc_triggered = ex_conc_raw["trades"] > 0 and ex_conc_raw["net_pnl_raw"] < 0.0
    r2_status = "FAIL" if (f4_triggered or ex_conc_triggered) else ("INCONCLUSIVE_NOT_PASS" if ex_conc_raw["trades"] == 0 else "PASS")

    # 红线 3：BTC 持续脆弱（仅剔除 net_pnl > 0 的正盈利赢单）
    btc_bad, btc_flipped, btc_per_fold = [], [], {}
    for fid in main_ids:
        tr = baseline[fid]["BTC"]["test"]["trades_raw"]
        st = _raw_stats(tr)
        is_bad, tag = _is_neg_or_near_zero(st)
        if is_bad:
            btc_bad.append(fid)
        pos_pnls = sorted((t.net_pnl for t in tr if t.net_pnl > 0.0), reverse=True)
        net_raw = st["net_pnl_raw"]
        ex1, ex3 = net_raw - sum(pos_pnls[:1]), net_raw - sum(pos_pnls[:3])
        flipped = (net_raw > 0.0) and (ex1 < 0.0 or ex3 < 0.0)
        if flipped:
            btc_flipped.append(fid)
        btc_per_fold[fid] = {
            "trades": st["trades"],
            "positive_trades": len(pos_pnls),
            "net_pnl": round(net_raw, 4),
            "expectancy_usd": round(st["expectancy_usd_raw"], 4),
            "expectancy_r": round(st["expectancy_r_raw"], 4),
            "mtm_max_drawdown_pct": baseline[fid]["BTC"]["test"]["mtm_max_drawdown_pct"],
            "net_pnl_ex_top1_win": round(ex1, 4),
            "net_pnl_ex_top3_wins": round(ex3, 4),
            "classification": tag,
            "flipped_negative_ex_top_wins": flipped,
        }
    r3_status = "FAIL" if (len(btc_bad) >= 3 or len(btc_flipped) > 0) else "PASS"

    # 红线 4：叠加成交压力（本期必测 tp_slippage=5bps）
    tp5 = scenario_results.get("tp_slippage=5bps")
    if tp5 is None or any(fid not in tp5 for fid in main_ids):
        r4_status = "INCONCLUSIVE_NOT_PASS"
        tp5_summary: Dict[str, Any] = {"status": "MISSING_TP5_SCENARIO"}
    else:
        btc_non_pos = [fid for fid in main_ids if _raw_stats(tp5[fid]["BTC"]["test"]["trades_raw"])["net_pnl_raw"] <= 0.0]
        eth_non_pos = [fid for fid in main_ids if _raw_stats(tp5[fid]["ETH"]["test"]["trades_raw"])["net_pnl_raw"] <= 0.0]
        r4_status = "FAIL" if (len(btc_non_pos) >= 3 or len(eth_non_pos) >= 3) else "PASS"
        tp5_summary = {
            "btc_non_positive_folds": btc_non_pos,
            "eth_non_positive_folds": eth_non_pos,
            "btc_triggered": len(btc_non_pos) >= 3,
            "eth_triggered": len(eth_non_pos) >= 3,
        }

    partial_audit = {}
    for pname in ("partial_fill=0.7", "partial_fill=0.5"):
        pdata = scenario_results.get(pname)
        if pdata and all(fid in pdata for fid in main_ids):
            partial_audit[pname] = {
                sym: {
                    "non_positive_folds": [
                        fid for fid in main_ids if _raw_stats(pdata[fid][sym]["test"]["trades_raw"])["net_pnl_raw"] <= 0.0
                    ],
                    "per_fold_exp_r": {fid: pdata[fid][sym]["test"]["overall"]["expectancy_r"] for fid in main_ids},
                    "per_fold_dd_pct": {fid: pdata[fid][sym]["test"]["mtm_max_drawdown_pct"] for fid in main_ids},
                }
                for sym in ("BTC", "ETH")
            }

    redlines = {
        "1_eth_long": {"name": "ETH_LONG_UNSTABLE", "status": r1_status, "eligible_main_folds": eth_long_eligible, "bad_folds": eth_long_bad, "per_fold": eth_long_detail, "note": r1_note},
        "2_eth_ex_concentrated_months": {
            "name": "ETH_EX_CONCENTRATED_MONTHS_UNSTABLE",
            "status": r2_status,
            "fold4_clean_check": {"trades": eth_f4_raw["trades"], "net_pnl": round(eth_f4_raw["net_pnl_raw"], 4), "expectancy_r": round(eth_f4_raw["expectancy_r_raw"], 4), "mtm_max_drawdown_pct": eth_f4_dd, "other_folds_dd_median_pct": round(other_dd_median, 3), "triggered": f4_triggered},
            "ex_concentrated_months_residual": {"excluded_exit_months_hkt": sorted(CONCENTRATED_ETH_MONTHS), "remaining_trades": ex_conc_raw["trades"], "remaining_net_pnl": round(ex_conc_raw["net_pnl_raw"], 4), "remaining_expectancy_r": round(ex_conc_raw["expectancy_r_raw"], 4), "continuous_mtm_dd_recomputed": False, "triggered": ex_conc_triggered},
        },
        "3_btc_fragility": {"name": "BTC_PERSISTENTLY_FRAGILE", "status": r3_status, "bad_folds_majority_check": btc_bad, "flipped_ex_top_wins_folds": btc_flipped, "per_fold": btc_per_fold},
        "4_execution_stress": {"name": "EDGE_ERODED_UNDER_EXECUTION_STRESS", "status": r4_status, "tp_slippage_5bps": tp5_summary, "partial_fill_audit_non_trigger": partial_audit, "pending_future_sensitivities_same_split": ["entry_slippage", "taker_latency_300ms"]},
    }
    statuses = [r["status"] for r in redlines.values()]
    overall = "FAIL" if "FAIL" in statuses else ("INCONCLUSIVE_NOT_PASS" if "INCONCLUSIVE_NOT_PASS" in statuses else "PASS")
    return {
        "spec_version": SPEC_VERSION,
        "overall_verdict": overall,
        "redlines": redlines,
        "mandatory_action_note": MANDATORY_FAILURE_CONCLUSION if overall != "PASS" else "四条红线全部通过（仍须先完成待补开仓滑点/吃单延迟测试与资金费符号人工核对）",
    }


def build_main_summary(scenario_results: Dict[str, Any], folds: Sequence[FoldSpec]) -> Dict[str, Any]:
    main_folds = [f for f in folds if f.is_main_fold]
    out: Dict[str, Any] = {"spec_version": SPEC_VERSION, "included_main_folds": [f.fold_id for f in main_folds], "tail_fold_excluded": True, "scenarios": {}}
    for sc_name, sc_data in scenario_results.items():
        rows = []
        for f in main_folds:
            if f.fold_id not in sc_data:
                continue
            b, e = sc_data[f.fold_id]["BTC"]["test"], sc_data[f.fold_id]["ETH"]["test"]
            rows.append({
                "fold_id": f.fold_id,
                "test_window_hkt": [ts_to_hkt_str(f.test_start_ts), ts_to_hkt_str(f.test_end_ts)],
                "BTC": {"overall": b["overall"], "mtm_max_drawdown_pct": b["mtm_max_drawdown_pct"], "breakdown": b["breakdown"], "open_positions_count_at_end": b["open_positions_count_at_end"]},
                "ETH": {"overall": e["overall"], "mtm_max_drawdown_pct": e["mtm_max_drawdown_pct"], "breakdown": e["breakdown"], "open_positions_count_at_end": e["open_positions_count_at_end"]},
                "simple_sum_reference_only": build_simple_merged_report(b, e),
            })
        out["scenarios"][sc_name] = {"per_fold": rows}
    return out


def build_tail_comparison(scenario_results: Dict[str, Any]) -> Dict[str, Any]:
    comp: Dict[str, Any] = {"spec_version": SPEC_VERSION, "excluded_from_main_summary": True, "scenarios": {}}
    for sc_name, sc_data in scenario_results.items():
        if "5-tail" not in sc_data:
            continue
        comp["scenarios"][sc_name] = {
            f"fold_{fid}": {
                sym: {
                    "test_window_hkt": sc_data[fid][sym]["test"]["test_window_hkt"],
                    "overall": sc_data[fid][sym]["test"]["overall"],
                    "mtm_max_drawdown_pct": sc_data[fid][sym]["test"]["mtm_max_drawdown_pct"],
                    "breakdown": sc_data[fid][sym]["test"]["breakdown"],
                    "open_position_at_end": sc_data[fid][sym]["test"]["open_position_at_end"],
                }
                for sym in ("BTC", "ETH")
            }
            for fid in ("5", "5-tail") if fid in sc_data
        }
    return comp


def run_walk_forward(
    btc_bars: List[Bar],
    btc_fund: Dict[int, float],
    eth_bars: List[Bar],
    eth_fund: Dict[int, float],
    fee_tier: FeeTier,
    initial_capital: float = 10_000.0,
    folds: Optional[Sequence[FoldSpec]] = None,
    scenarios: Optional[Sequence[Tuple[str, SensitivityConfig]]] = None,
) -> Dict[str, Any]:
    active_folds = list(folds) if folds is not None else parse_folds_arg("1-5,5-tail")
    active_scenarios = list(scenarios) if scenarios is not None else list(WALK_FORWARD_SCENARIOS)

    scenario_results: Dict[str, Any] = {}
    for sc_name, sens in active_scenarios:
        cfg = RunConfig(fee_tier=fee_tier, initial_capital_per_symbol=initial_capital, params=FrozenParams(), sensitivity=sens)
        scenario_results[sc_name] = {
            fold.fold_id: {
                "BTC": run_single_fold_symbol("BTC", btc_bars, btc_fund, cfg, fold, sc_name, run_control=(sc_name == "baseline")),
                "ETH": run_single_fold_symbol("ETH", eth_bars, eth_fund, cfg, fold, sc_name, run_control=(sc_name == "baseline")),
            }
            for fold in active_folds
        }

    return {
        "metadata": {
            "spec_version": SPEC_VERSION,
            "base_commit": BASE_COMMIT,
            "fee_tier": fee_tier.value,
            "timezone": "Asia/Hong_Kong (UTC+8)",
            "initial_capital_per_symbol": initial_capital,
            "independent_ledgers": True,
            "frozen_params": asdict(FrozenParams()),
            "folds": [f.fold_id for f in active_folds],
            "scenarios": [name for name, _ in active_scenarios],
            "pending_future_sensitivities": ["entry_slippage", "taker_latency_300ms"],
            "funding_sign_verified_by_human": False,
        },
        "scenario_results": scenario_results,
        "main_summary": build_main_summary(scenario_results, active_folds),
        "tail_comparison": build_tail_comparison(scenario_results),
        "failure_judgement": evaluate_failure_rules(scenario_results),
    }


def write_walk_forward_artifacts(output_dir: Path, wf_output: Dict[str, Any], snapshot_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(wf_output["metadata"], snapshot_dir=str(snapshot_dir))
    (output_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "main_summary_folds_1_5.json").write_text(json.dumps(wf_output["main_summary"], indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "tail_comparison_fold_5_vs_5_tail.json").write_text(json.dumps(wf_output["tail_comparison"], indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "failure_judgement.json").write_text(json.dumps(wf_output["failure_judgement"], indent=2, ensure_ascii=False), encoding="utf-8")

    for sc_name, sc_data in wf_output["scenario_results"].items():
        sc_dir = output_dir / sc_name.replace("=", "_")
        sc_dir.mkdir(parents=True, exist_ok=True)
        for fid, sym_map in sc_data.items():
            fold_json = {
                sym: {
                    "test": _strip_heavy_fields(sym_map[sym]["test"]),
                    "control": _strip_heavy_fields(sym_map[sym]["control"]) if sym_map[sym]["control"] else None,
                }
                for sym in ("BTC", "ETH")
            }
            (sc_dir / f"fold_{fid}_summary.json").write_text(json.dumps(fold_json, indent=2, ensure_ascii=False), encoding="utf-8")
            for sym in ("BTC", "ETH"):
                trades_to_dataframe(sym_map[sym]["test"]["trades_raw"], fid, sc_name).to_csv(
                    sc_dir / f"trades_fold_{fid}_{sym.lower()}.csv", index=False
                )


def run_walk_forward_cli(
    snapshot_dir: Path,
    fee_tier: FeeTier,
    initial_capital: float = 10_000.0,
    folds_arg: str = "1-5,5-tail",
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    folds = parse_folds_arg(folds_arg)
    btc_bars, btc_fund = load_snapshot_symbol(snapshot_dir, "BTC")
    eth_bars, eth_fund = load_snapshot_symbol(snapshot_dir, "ETH")
    wf_output = run_walk_forward(btc_bars, btc_fund, eth_bars, eth_fund, fee_tier, initial_capital, folds=folds)
    if output_dir is not None:
        write_walk_forward_artifacts(output_dir, wf_output, snapshot_dir)
    print("\n=== FAILURE JUDGEMENT (SPEC v0.1.1) ===")
    print(json.dumps(wf_output["failure_judgement"], indent=2, ensure_ascii=False))
    return wf_output