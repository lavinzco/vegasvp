from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import pandas as pd

from hypothesis1.engine import (
    CONFIRM_CUTOFF_TS,
    CONFIRM_FOLDS,
    DISCOVERY_START_TS,
    SPEC_VERSION,
    Bar,
    CostConfig,
    DelayPriceResolver,
    Hypothesis1Engine,
    Hypothesis1FrozenParams,
    TradeRecord,
    ts_to_hkt_str,
)

DISCOVERY_MIN_ENTRIES = 15
CONFIRM_MIN_ENTRIES_PER_FOLD = 10
NEAR_ZERO_EXP_R = 0.02
MAX_ALLOWED_DD_PCT = 25.0

REQUIRED_PREREG_FIELDS = (
    "rule_doc_version",
    "rule_doc_sha256",
    "spec_version",
    "code_commit",
    "volume_field",
    "official_fee_tier",
    "official_taker_fee_rate",
    "fee_source_url",
    "fee_fetched_at_hkt",
    "delay_model",
    "confirm_data_has_l1_or_1m",
    "funding_sign_verified_by_human",
    "params_selected_after_old_fail",
    "preregistered_at_hkt",
    "viewed_post_cutoff_pnl_only_after_prereg",
)


def load_15m_and_funding(snapshot_dir: Path, symbol: str) -> Tuple[List[Bar], Dict[int, float]]:
    sym_l = symbol.lower()
    df_15m = pd.read_parquet(snapshot_dir / f"{sym_l}_15m.parquet").sort_values("timestamp")
    bars = [
        Bar(int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
        for r in df_15m.itertuples(index=False)
    ]
    fund_path = snapshot_dir / f"{sym_l}_funding_1h.parquet"
    fund_map: Dict[int, float] = {}
    if fund_path.exists():
        df_f = pd.read_parquet(fund_path)
        fund_map = {int(r.timestamp): float(r.signed_hourly_rate) for r in df_f.itertuples(index=False)}
    return bars, fund_map


def load_delay_resolver(
    snapshot_dir: Path,
    symbol: str,
    delay_model: Literal["l1_trades", "l1_bbo", "one_minute_open", "none"],
) -> DelayPriceResolver:
    sym_l = symbol.lower()
    if delay_model == "l1_trades":
        p = snapshot_dir / f"{sym_l}_l1_trades.parquet"
        return DelayPriceResolver(delay_model, l1_trades=pd.read_parquet(p) if p.exists() else None)
    if delay_model == "l1_bbo":
        p = snapshot_dir / f"{sym_l}_l1_bbo.parquet"
        return DelayPriceResolver(delay_model, l1_bbo=pd.read_parquet(p) if p.exists() else None)
    if delay_model == "one_minute_open":
        p = snapshot_dir / f"{sym_l}_1m.parquet"
        bars_1m = {}
        if p.exists():
            df_1m = pd.read_parquet(p)
            bars_1m = {int(r.timestamp): float(r.open) for r in df_1m.itertuples(index=False)}
        return DelayPriceResolver(delay_model, bars_1m=bars_1m)
    return DelayPriceResolver("none")


# ============================================================
# 1. 发现期排雷（§5.1：严格禁止输出任何盈亏/R/回撤/胜率字段）
# ============================================================
def verify_no_lookahead_perturbation(bars_15m: List[Bar], win_start_ts: int, win_end_ts: int) -> bool:
    """截断中点后篡改未来所有 K 线，验证中点之前的全部入场时间戳完全不变"""
    if len(bars_15m) < 400:
        return True
    mid_idx = len(bars_15m) // 2
    mid_ts = bars_15m[mid_idx].timestamp

    eng_orig = Hypothesis1Engine("CHECK", cost_cfg=CostConfig(delay_model="none"))
    eng_orig.run_window(bars_15m, {}, win_start_ts, win_end_ts)
    orig_before = [t for t in eng_orig.entry_timestamps if t < mid_ts]

    perturbed = list(bars_15m[:mid_idx]) + [
        Bar(b.timestamp, b.open * 3.0, b.high * 4.0, b.low * 0.2, b.close * 2.5, b.volume * 10.0)
        for b in bars_15m[mid_idx:]
    ]
    eng_pert = Hypothesis1Engine("CHECK", cost_cfg=CostConfig(delay_model="none"))
    eng_pert.run_window(perturbed, {}, win_start_ts, win_end_ts)
    pert_before = [t for t in eng_pert.entry_timestamps if t < mid_ts]
    return orig_before == pert_before


def run_discovery(snapshot_dir: Path, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    symbols_out: Dict[str, Any] = {}
    all_sparsity_ok = True
    all_no_lookahead = True

    for sym in ("BTC", "ETH"):
        bars, _ = load_15m_and_funding(snapshot_dir, sym)
        eng = Hypothesis1Engine(sym, initial_capital=10_000.0, cost_cfg=CostConfig(delay_model="none"))
        raw = eng.run_window(bars, {}, DISCOVERY_START_TS, CONFIRM_CUTOFF_TS)
        no_la = verify_no_lookahead_perturbation(bars, DISCOVERY_START_TS, CONFIRM_CUTOFF_TS)
        sparsity_ok = raw["entry_count"] >= DISCOVERY_MIN_ENTRIES

        all_no_lookahead = all_no_lookahead and no_la
        all_sparsity_ok = all_sparsity_ok and sparsity_ok

        # 严格白名单字段，杜绝任何盈亏、期望、回撤、胜率或红线泄露
        symbols_out[sym] = {
            "completed": True,
            "no_lookahead_passed": no_la,
            "ready_ts": raw["ready_ts"],
            "ready_hkt": ts_to_hkt_str(raw["ready_ts"]),
            "entry_count": raw["entry_count"],
            "min_entries_required": DISCOVERY_MIN_ENTRIES,
            "sparsity_passed": sparsity_ok,
            "first_entry_ts": raw["first_entry_ts"],
            "first_entry_hkt": ts_to_hkt_str(raw["first_entry_ts"]),
            "last_entry_ts": raw["last_entry_ts"],
            "last_entry_hkt": ts_to_hkt_str(raw["last_entry_ts"]),
            "gap_touched_events": raw["gap_touched_events"],
        }

    report = {
        "mode": "discovery",
        "spec_version": SPEC_VERSION,
        "window_hkt": [ts_to_hkt_str(DISCOVERY_START_TS), ts_to_hkt_str(CONFIRM_CUTOFF_TS)],
        "completed": True,
        "no_lookahead_passed": all_no_lookahead,
        "sparsity_passed": all_sparsity_ok,
        "discovery_passed": all_no_lookahead and all_sparsity_ok,
        "symbols": symbols_out,
        "note": "发现期仅排雷（无未来函数/完整性/过稀），不含任何盈亏或确认证明。",
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "discovery_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ============================================================
# 2. 预登记校验与确认期官方判定（§5.2, §7, §9.2）
# ============================================================
def validate_preregistration(prereg: Dict[str, Any]) -> Tuple[bool, List[str]]:
    missing = [k for k in REQUIRED_PREREG_FIELDS if k not in prereg or prereg[k] in (None, "", "TBD")]
    return len(missing) == 0, missing


def _agg_trades(trades: Sequence[TradeRecord]) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "net_pnl": 0.0, "expectancy_usd": 0.0, "expectancy_r": 0.0}
    net_sum = sum(t.net_pnl for t in trades)
    r_sum = sum(t.net_r for t in trades)
    return {
        "trades": n,
        "net_pnl": round(net_sum, 4),
        "expectancy_usd": round(net_sum / n, 4),
        "expectancy_r": round(r_sum / n, 4),
    }


def evaluate_confirm_verdict(
    fold_results: Dict[str, Dict[str, Dict[str, Any]]],
    cost_cfg: CostConfig,
    prereg: Dict[str, Any],
) -> Dict[str, Any]:
    fold_ids = sorted(fold_results.keys())
    pass_blockers: List[str] = []

    if cost_cfg.fee_tier.lower() == "standard" or cost_cfg.taker_fee_rate <= 0.0:
        pass_blockers.append("fee_tier_standard_or_zero_taker_fee_cannot_pass")
    if cost_cfg.delay_model == "none" or not prereg.get("confirm_data_has_l1_or_1m", False):
        pass_blockers.append("missing_l1_or_1m_delay_data_cannot_pass")
    if not cost_cfg.funding_sign_verified_by_human or not prereg.get("funding_sign_verified_by_human", False):
        pass_blockers.append("funding_sign_unverified_cannot_pass")
    if fold_ids != ["1", "2"]:
        pass_blockers.append(f"incomplete_confirm_folds:{fold_ids}")

    majority_n = 1 if len(fold_ids) <= 2 else (len(fold_ids) // 2 + 1)

    # 1. 方向不稳
    dir_status = "PASS"
    dir_detail: Dict[str, Any] = {}
    for sym in ("BTC", "ETH"):
        dir_detail[sym] = {}
        for side_name, side_val in (("LONG", 1), ("SHORT", -1)):
            bad_folds, total_dir_trades, per_f = [], 0, {}
            for fid in fold_ids:
                tr = [t for t in fold_results[fid][sym]["trades_raw"] if t.side == side_val]
                total_dir_trades += len(tr)
                st = _agg_trades(tr)
                per_f[fid] = st
                if st["trades"] == 0 or st["net_pnl"] < 0.0 or st["expectancy_r"] < NEAR_ZERO_EXP_R:
                    bad_folds.append(fid)
            dir_detail[sym][side_name] = {"total_trades": total_dir_trades, "bad_folds": bad_folds, "per_fold": per_f}
            if total_dir_trades == 0:
                if dir_status != "FAIL":
                    dir_status = "INCONCLUSIVE_NOT_PASS"
            elif len(bad_folds) >= majority_n:
                dir_status = "FAIL"

    # 2. 头部赢单依赖
    top3_status = "PASS"
    top3_detail: Dict[str, Any] = {}
    for sym in ("BTC", "ETH"):
        all_tr = [t for fid in fold_ids for t in fold_results[fid][sym]["trades_raw"]]
        sym_det: Dict[str, Any] = {"per_fold": {}}
        for label, tr_list in [("ALL", all_tr)] + [(f"fold_{fid}", fold_results[fid][sym]["trades_raw"]) for fid in fold_ids]:
            net_sum = sum(t.net_pnl for t in tr_list)
            pos = sorted((t.net_pnl for t in tr_list if t.net_pnl > 0.0), reverse=True)
            ex3 = net_sum - sum(pos[:3])
            flipped = net_sum > 0.0 and ex3 < 0.0
            if flipped:
                top3_status = "FAIL"
            entry = {"trades": len(tr_list), "net_pnl": round(net_sum, 4), "net_pnl_ex_top3_wins": round(ex3, 4), "flipped": flipped}
            if label == "ALL":
                sym_det["overall"] = entry
            else:
                sym_det["per_fold"][label] = entry
        top3_detail[sym] = sym_det

    # 3. 执行后无边际
    edge_status = "PASS"
    edge_detail: Dict[str, Any] = {}
    for sym in ("BTC", "ETH"):
        non_pos, per_f = [], {}
        for fid in fold_ids:
            st = _agg_trades(fold_results[fid][sym]["trades_raw"])
            per_f[fid] = st
            if st["trades"] == 0 or st["expectancy_r"] <= 0.0:
                non_pos.append(fid)
        if len(non_pos) >= majority_n:
            edge_status = "FAIL"
        edge_detail[sym] = {"non_positive_folds": non_pos, "per_fold": per_f}

    # 4. 回撤 >= 25%
    dd_status = "PASS"
    dd_detail: Dict[str, Any] = {}
    for sym in ("BTC", "ETH"):
        per_f = {fid: float(fold_results[fid][sym]["mtm_max_drawdown_pct"]) for fid in fold_ids}
        bad_dd = [fid for fid, dd in per_f.items() if dd >= MAX_ALLOWED_DD_PCT]
        if bad_dd:
            dd_status = "FAIL"
        dd_detail[sym] = {"bad_dd_folds": bad_dd, "per_fold_dd_pct": per_f}

    # 5. 过稀补充
    sparsity_status = "PASS"
    sparsity_detail: Dict[str, Any] = {}
    for sym in ("BTC", "ETH"):
        thin = [fid for fid in fold_ids if fold_results[fid][sym]["entry_count"] < CONFIRM_MIN_ENTRIES_PER_FOLD]
        if thin:
            sparsity_status = "INCONCLUSIVE_NOT_PASS"
        sparsity_detail[sym] = {"thin_folds": thin, "per_fold_entries": {fid: fold_results[fid][sym]["entry_count"] for fid in fold_ids}}

    checks = {
        "1_direction_stability": {"status": dir_status, "detail": dir_detail},
        "2_top3_win_dependency": {"status": top3_status, "detail": top3_detail},
        "3_post_cost_edge": {"status": edge_status, "detail": edge_detail},
        "4_max_drawdown": {"status": dd_status, "detail": dd_detail},
        "5_confirm_sparsity": {"status": sparsity_status, "detail": sparsity_detail},
    }
    statuses = [c["status"] for c in checks.values()]
    overall = "FAIL" if "FAIL" in statuses else ("INCONCLUSIVE_NOT_PASS" if ("INCONCLUSIVE_NOT_PASS" in statuses or pass_blockers) else "PASS")

    return {"spec_version": SPEC_VERSION, "overall_verdict": overall, "pass_blockers": pass_blockers, "checks": checks}


def run_confirm(
    snapshot_dir: Path,
    prereg_path: Path,
    folds_arg: str = "1,2",
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    ok, missing = validate_preregistration(prereg)
    if not ok:
        raise ValueError(f"Preregistration incomplete; refusing official confirm output. Missing fields: {missing}")

    cost_cfg = CostConfig(
        fee_tier=str(prereg["official_fee_tier"]),
        taker_fee_rate=float(prereg["official_taker_fee_rate"]),
        entry_slippage_bps=5.0,
        exit_slippage_bps=5.0,
        delay_model=prereg["delay_model"],
        funding_sign_verified_by_human=bool(prereg["funding_sign_verified_by_human"]),
    )
    fold_ids = [f.strip() for f in folds_arg.split(",") if f.strip()]
    for fid in fold_ids:
        if fid not in CONFIRM_FOLDS:
            raise ValueError(f"Unknown confirm fold id: {fid!r}")

    fold_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for fid in fold_ids:
        start_ts, end_ts = CONFIRM_FOLDS[fid]
        fold_results[fid] = {}
        for sym in ("BTC", "ETH"):
            bars, fund = load_15m_and_funding(snapshot_dir, sym)
            resolver = load_delay_resolver(snapshot_dir, sym, cost_cfg.delay_model)
            eng = Hypothesis1Engine(sym, initial_capital=10_000.0, cost_cfg=cost_cfg, delay_resolver=resolver)
            fold_results[fid][sym] = eng.run_window(bars, fund, start_ts, end_ts)

    verdict = evaluate_confirm_verdict(fold_results, cost_cfg, prereg)
    summary_folds = {
        fid: {
            sym: {
                "entry_count": fold_results[fid][sym]["entry_count"],
                "mtm_max_drawdown_pct": fold_results[fid][sym]["mtm_max_drawdown_pct"],
                "overall": _agg_trades(fold_results[fid][sym]["trades_raw"]),
                "LONG": _agg_trades([t for t in fold_results[fid][sym]["trades_raw"] if t.side == 1]),
                "SHORT": _agg_trades([t for t in fold_results[fid][sym]["trades_raw"] if t.side == -1]),
                "STOP_LOSS": _agg_trades([t for t in fold_results[fid][sym]["trades_raw"] if t.exit_reason == "STOP_LOSS"]),
                "EMA_REVERSE_EXIT": _agg_trades([t for t in fold_results[fid][sym]["trades_raw"] if t.exit_reason == "EMA_REVERSE_EXIT"]),
                "open_positions_count_at_end": fold_results[fid][sym]["open_positions_count_at_end"],
                "stop_touch_time_unresolved": fold_results[fid][sym]["stop_touch_time_unresolved"],
                "intra_minute_unresolved": fold_results[fid][sym]["intra_minute_unresolved"],
            }
            for sym in ("BTC", "ETH")
        }
        for fid in fold_ids
    }

    report = {
        "mode": "confirm",
        "spec_version": SPEC_VERSION,
        "frozen_params": asdict(Hypothesis1FrozenParams()),
        "preregistration": prereg,
        "folds": summary_folds,
        "verdict": verdict,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "confirm_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Hypothesis 1 (v0.1.1) Discovery & Confirm Runner")
    parser.add_argument("--mode", choices=["discovery", "confirm"], required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--prereg-file", type=Path, default=None, help="Required for --mode confirm")
    parser.add_argument("--folds", type=str, default="1,2")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "discovery":
        rep = run_discovery(args.snapshot_dir, args.output_dir)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        if args.prereg_file is None:
            raise SystemExit("--prereg-file is required in confirm mode.")
        rep = run_confirm(args.snapshot_dir, args.prereg_file, args.folds, args.output_dir)
        print(json.dumps(rep["verdict"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()