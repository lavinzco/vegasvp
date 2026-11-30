from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

# 只导入无策略逻辑的纯时间常量与 4H 合成器，严禁导入任何策略评估或盈亏代码
from hypothesis1.engine import (
    CONFIRM_CUTOFF_TS,
    CONFIRM_FOLDS,
    Bar,
    FourHourSynthesizer,
    HKT,
    MS_15M,
    MS_1H,
    MS_1M,
    MS_4H,
    ts_to_hkt_str,
)

DEFAULT_BASE_URL = "https://mainnet.zklighter.elliot.ai"
MS_DAY = 86_400_000
SETTLE_BUFFER_MS = 15_000  # 15 秒收盘缓冲，避免拉入未完全落定的尾部棒

# 15m 30 天预热硬门槛：2026-10-30 21:15 HKT（比切分线 2026-11-29 21:15 早 30 天）
WARMUP_30D_TARGET_TS = CONFIRM_CUTOFF_TS - 30 * MS_DAY
WARMUP_BACKFILL_TARGET_TS = CONFIRM_CUTOFF_TS - 31 * MS_DAY  # 回补多留 1 天缓冲
MIN_4H_BARS_REQUIRED_H1 = 114
TARGET_4H_BARS_30D = 180

# 增量拉取重叠窗口（防止分页边界漏棒）
OVERLAP_MS = {
    "1m": 48 * MS_1H,
    "15m": 72 * MS_1H,
    "4h": 7 * MS_DAY,
    "funding_1h": 72 * MS_1H,
}

OHLCV_COLS = ["open", "high", "low", "close", "volume"]
FUNDING_COLS = ["raw_rate", "direction", "signed_hourly_rate"]


def _to_ms(ts: Any) -> int:
    v = int(float(ts))
    return v * 1000 if v < 10_000_000_000 else v


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> str:
    tmp = target.with_suffix(target.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    digest = _sha256_file(tmp)
    os.replace(tmp, target)
    # 回读二次校验
    verify_digest = _sha256_file(target)
    if verify_digest != digest:
        raise RuntimeError(f"SHA256 read-back mismatch on {target}")
    return verify_digest


def normalize_lighter_funding(
    raw_rate: float | str,
    direction: str,
    direction_meaning: str = "payer",
) -> float:
    mag = abs(float(raw_rate)) / 100.0
    if mag == 0.0:
        return 0.0
    d = str(direction).strip().lower()
    if d not in ("long", "short"):
        raise ValueError(f"Unexpected funding direction: {direction!r}")
    if direction_meaning == "payer":
        return mag if d == "long" else -mag
    if direction_meaning == "receiver":
        return -mag if d == "long" else mag
    raise ValueError(f"Unsupported direction_meaning: {direction_meaning!r}")


class LighterArchiveClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: int = 20, sleep_sec: float = 0.25):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.sleep_sec = sleep_sec
        self.session = requests.Session()

    def _get_with_retry(self, path: str, params: Optional[Dict[str, Any]] = None, retries: int = 4) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        for attempt in range(retries):
            resp = self.session.get(url, params=params, timeout=self.timeout)
            if resp.status_code == 429 and attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Exhausted retries for {url}")

    def resolve_market_ids(self, symbols: List[str]) -> Dict[str, int]:
        """规格 §6.5：每次运行通过 /api/v1/orderBooks 动态解析 BTC / ETH market_id"""
        data = self._get_with_retry("/api/v1/orderBooks")
        books = data.get("order_books") or data.get("data") or []
        found: Dict[str, int] = {}
        wanted = {s.upper() for s in symbols}
        for item in books:
            sym = str(item.get("symbol", "")).upper()
            base = sym.replace("-PERP", "").replace("-USD", "").replace("USDC", "").replace("USDT", "")
            if base in wanted and base not in found:
                found[base] = int(item["market_id"])
        missing = wanted - set(found.keys())
        if missing:
            raise RuntimeError(f"Failed to resolve market_id for {missing}")
        return found

    def fetch_candles_range(
        self,
        market_id: int,
        resolution: str,
        start_ms: int,
        end_ms: int,
        count_back: int = 500,
        max_pages: int = 120,
    ) -> pd.DataFrame:
        """按 [start_ms, end_ms] 向前翻页拉取已收盘 K 线，量能严格锁定 Lighter `v`（基础币种量）"""
        step_ms = {"1m": MS_1M, "15m": MS_15M, "4h": MS_4H}[resolution]
        rows: Dict[int, Dict[str, Any]] = {}
        cursor_end = end_ms

        for _ in range(max_pages):
            if cursor_end < start_ms:
                break
            cursor_start = max(start_ms, cursor_end - count_back * step_ms)
            payload = self._get_with_retry(
                "/api/v1/candles",
                params={
                    "market_id": market_id,
                    "resolution": resolution,
                    "start_timestamp": cursor_start,
                    "end_timestamp": cursor_end,
                    "count_back": count_back,
                },
            )
            candles = payload.get("c") or payload.get("candlesticks") or payload.get("candles") or []
            if not candles:
                break

            oldest_ts: Optional[int] = None
            new_added = 0
            for c in candles:
                ts = _to_ms(c.get("t", c.get("timestamp")))
                # 严格剔除未收盘棒
                if ts > end_ms:
                    continue
                if ts not in rows:
                    new_added += 1
                rows[ts] = {
                    "timestamp": ts,
                    "open": float(c.get("o", c.get("open"))),
                    "high": float(c.get("h", c.get("high"))),
                    "low": float(c.get("l", c.get("low"))),
                    "close": float(c.get("c", c.get("close"))),
                    # 规格 §6.1：冻结为 Lighter `v`（基础币种量），不得取计价量 `V`
                    "volume": float(c.get("v", c.get("volume0", c.get("volume", 0.0)))),
                }
                oldest_ts = ts if oldest_ts is None else min(oldest_ts, ts)

            if new_added == 0 or oldest_ts is None or oldest_ts <= start_ms:
                break
            cursor_end = oldest_ts - step_ms
            time.sleep(self.sleep_sec)

        cols = ["timestamp"] + OHLCV_COLS
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(rows.values())[cols].sort_values("timestamp").reset_index(drop=True)

    def fetch_fundings_range(
        self,
        market_id: int,
        start_ms: int,
        end_ms: int,
        direction_meaning: str = "payer",
        count_back: int = 750,
        max_pages: int = 40,
    ) -> pd.DataFrame:
        rows: Dict[int, Dict[str, Any]] = {}
        cursor_end = end_ms

        for _ in range(max_pages):
            if cursor_end < start_ms:
                break
            cursor_start = max(start_ms, cursor_end - count_back * MS_1H)
            payload = self._get_with_retry(
                "/api/v1/fundings",
                params={
                    "market_id": market_id,
                    "resolution": "1h",
                    "start_timestamp": cursor_start,
                    "end_timestamp": cursor_end,
                    "count_back": count_back,
                },
            )
            items = payload.get("fundings") or payload.get("data") or []
            if not items:
                break

            oldest_ts: Optional[int] = None
            new_added = 0
            for item in items:
                ts = _to_ms(item["timestamp"])
                if ts > end_ms:
                    continue
                raw_rate = str(item["rate"])
                direction = str(item.get("direction", ""))
                signed = normalize_lighter_funding(raw_rate, direction, direction_meaning)
                if ts not in rows:
                    new_added += 1
                rows[ts] = {
                    "timestamp": ts,
                    "raw_rate": raw_rate,
                    "direction": direction,
                    "signed_hourly_rate": signed,
                }
                oldest_ts = ts if oldest_ts is None else min(oldest_ts, ts)

            if new_added == 0 or oldest_ts is None or oldest_ts <= start_ms:
                break
            # 步进回退保持 1h 重叠，彻底消除旧探测脚本每 750 小时掉 1 个整点的问题
            cursor_end = oldest_ts
            time.sleep(self.sleep_sec)

        cols = ["timestamp"] + FUNDING_COLS
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(rows.values())[cols].sort_values("timestamp").reset_index(drop=True)


def merge_append_only(
    existing_df: Optional[pd.DataFrame],
    new_df: pd.DataFrame,
    step_ms: int,
    value_cols: List[str],
    check_stitch_gap: bool = True,
    tol: float = 1e-9,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    不可变增量合并：
    - 保留已归档历史行不覆写，记录重叠区漂移行数 drift_rows
    - 前向增量时检测拼接缝隙是否被接口截断（new_min_ts > old_max_ts + step_ms）
    - 严禁插补缺口
    """
    if existing_df is None or existing_df.empty:
        out = new_df.drop_duplicates(subset=["timestamp"], keep="first").sort_values("timestamp").reset_index(drop=True)
        return out, {
            "added_rows": int(len(out)),
            "overlap_rows": 0,
            "drift_rows": 0,
            "stitch_gap_detected": False,
            "stitch_missing_bars": 0,
        }

    ex = existing_df.sort_values("timestamp").reset_index(drop=True)
    nw = new_df.drop_duplicates(subset=["timestamp"], keep="first").sort_values("timestamp").reset_index(drop=True)
    if nw.empty:
        return ex, {
            "added_rows": 0,
            "overlap_rows": 0,
            "drift_rows": 0,
            "stitch_gap_detected": False,
            "stitch_missing_bars": 0,
        }

    old_max = int(ex["timestamp"].iloc[-1])
    new_min = int(nw["timestamp"].iloc[0])
    stitch_gap = bool(check_stitch_gap and new_min > (old_max + step_ms))
    stitch_missing = max(0, (new_min - old_max) // step_ms - 1) if stitch_gap else 0

    ex_idx = ex.set_index("timestamp")
    nw_idx = nw.set_index("timestamp")
    common_ts = ex_idx.index.intersection(nw_idx.index)

    drift_rows = 0
    if len(common_ts) > 0:
        a = ex_idx.loc[common_ts, value_cols]
        b = nw_idx.loc[common_ts, value_cols]
        diff_mask = pd.Series(False, index=common_ts)
        for c in value_cols:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                diff_mask |= (a[c] - b[c]).abs() > tol
            else:
                diff_mask |= a[c].astype(str) != b[c].astype(str)
        drift_rows = int(diff_mask.sum())

    new_only = nw[~nw["timestamp"].isin(ex_idx.index)]
    merged = pd.concat([ex, new_only], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return merged, {
        "added_rows": int(len(new_only)),
        "overlap_rows": int(len(common_ts)),
        "drift_rows": drift_rows,
        "stitch_gap_detected": stitch_gap,
        "stitch_missing_bars": int(stitch_missing),
    }


def detect_gaps(df: pd.DataFrame, step_ms: int) -> List[Dict[str, int]]:
    if len(df) < 2:
        return []
    ts_list = df["timestamp"].tolist()
    gaps = []
    for prev_ts, cur_ts in zip(ts_list[:-1], ts_list[1:]):
        diff = int(cur_ts) - int(prev_ts)
        if diff > step_ms:
            gaps.append({"from_ts": int(prev_ts), "to_ts": int(cur_ts), "missing_bars": int(diff // step_ms) - 1})
    return gaps


def validate_15m_30d_warmup(df_15m: pd.DataFrame) -> Dict[str, Any]:
    """
    15m 30 天预热硬校验：
    1. 15m 起点必须 <= 2026-10-30 21:15 HKT（CONFIRM_CUTOFF_TS - 30 天）
    2. 按 FourHourSynthesizer 实算切分线前已闭合 4H 棒数 >= 180（提供 66 根冗余，远超 114 根最低要求）
    3. 统计预热窗内缺口与零成交量棒（仅审计，严禁插补）
    """
    if df_15m.empty:
        return {"passed": False, "reason": "empty_15m_dataframe"}

    pre_cutoff = df_15m[df_15m["timestamp"] < CONFIRM_CUTOFF_TS].sort_values("timestamp")
    if pre_cutoff.empty:
        return {"passed": False, "reason": "no_15m_bars_before_cutoff"}

    first_ts = int(pre_cutoff["timestamp"].iloc[0])
    last_pre_ts = int(pre_cutoff["timestamp"].iloc[-1])
    warmup_days = (CONFIRM_CUTOFF_TS - first_ts) / MS_DAY

    # 用同一 FourHourSynthesizer 实算切分线前已闭合 4H 棒数
    synth = FourHourSynthesizer()
    completed_4h = 0
    for r in pre_cutoff.itertuples(index=False):
        b = Bar(int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
        completed_4h += len(synth.push_15m(b))

    win_30d = pre_cutoff[pre_cutoff["timestamp"] >= WARMUP_30D_TARGET_TS]
    gaps_30d = detect_gaps(win_30d, MS_15M)
    zero_vol_30d = int((win_30d["volume"] <= 0.0).sum())

    covers_30d = first_ts <= WARMUP_30D_TARGET_TS
    enough_4h = completed_4h >= TARGET_4H_BARS_30D
    passed = covers_30d and enough_4h

    return {
        "passed": passed,
        "target_warmup_start_ts": WARMUP_30D_TARGET_TS,
        "target_warmup_start_hkt": ts_to_hkt_str(WARMUP_30D_TARGET_TS),
        "actual_first_15m_ts": first_ts,
        "actual_first_15m_hkt": ts_to_hkt_str(first_ts),
        "last_pre_cutoff_15m_ts": last_pre_ts,
        "actual_warmup_days_before_cutoff": round(warmup_days, 2),
        "completed_4h_bars_before_cutoff": completed_4h,
        "min_4h_bars_required_h1": MIN_4H_BARS_REQUIRED_H1,
        "target_4h_bars_30d": TARGET_4H_BARS_30D,
        "warmup_30d_15m_rows": int(len(win_30d)),
        "warmup_30d_gap_count": len(gaps_30d),
        "warmup_30d_missing_bars": sum(g["missing_bars"] for g in gaps_30d),
        "warmup_30d_zero_vol_bars": zero_vol_30d,
    }


def check_confirm_fold_completeness(
    df_15m: pd.DataFrame, df_1m: pd.DataFrame, df_fund: pd.DataFrame
) -> Dict[str, Any]:
    """纯时间戳闭合状态检查（绝不触碰盈亏或策略信号）"""
    max_15m = int(df_15m["timestamp"].max()) if not df_15m.empty else 0
    max_1m = int(df_1m["timestamp"].max()) if not df_1m.empty else 0
    max_f = int(df_fund["timestamp"].max()) if not df_fund.empty else 0

    status: Dict[str, Any] = {}
    for fid, (start_ts, end_ts) in CONFIRM_FOLDS.items():
        req_15m = end_ts - MS_15M
        req_1m = end_ts - MS_1M
        req_f = ((end_ts - 1) // MS_1H) * MS_1H
        complete = (max_15m >= req_15m) and (max_1m >= req_1m) and (max_f >= req_f)
        status[f"fold_{fid}"] = {
            "window_hkt": [ts_to_hkt_str(start_ts), ts_to_hkt_str(end_ts)],
            "complete": complete,
            "max_15m_ok": max_15m >= req_15m,
            "max_1m_ok": max_1m >= req_1m,
            "max_funding_ok": max_f >= req_f,
        }
    return status


def _seed_archive_if_needed(archive_dir: Path, seed_from: Optional[Path]) -> None:
    if seed_from is None:
        return
    archive_dir.mkdir(parents=True, exist_ok=True)
    for sym in ("btc", "eth"):
        for suffix in ("15m", "1m", "4h_official", "funding_1h"):
            src = seed_from / f"{sym}_{suffix}.parquet"
            dst = archive_dir / f"{sym}_{suffix}.parquet"
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)


def run_incremental_archive(
    archive_dir: Path,
    base_url: str = DEFAULT_BASE_URL,
    seed_from: Optional[Path] = None,
    direction_meaning: str = "payer",
    strict_warmup_30d: bool = True,
) -> Dict[str, Any]:
    """
    只读增量归档主流程：
    - 严禁运行 --mode confirm 或计算任何策略盈亏
    - 出现 1m 拼接断层或 15m 30天预热失败时返回非零退出码供监控告警
    """
    archive_dir.mkdir(parents=True, exist_ok=True)
    hist_dir = archive_dir / "manifest_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    _seed_archive_if_needed(archive_dir, seed_from)

    now_utc = datetime.now(timezone.utc)
    safe_now_ms = int(now_utc.timestamp() * 1000) - SETTLE_BUFFER_MS
    closed_end = {
        "1m": (safe_now_ms // MS_1M) * MS_1M - MS_1M,
        "15m": (safe_now_ms // MS_15M) * MS_15M - MS_15M,
        "4h": (safe_now_ms // MS_4H) * MS_4H - MS_4H,
        "funding_1h": (safe_now_ms // MS_1H) * MS_1H,
    }

    client = LighterArchiveClient(base_url=base_url)
    symbols = ["BTC", "ETH"]
    market_ids = client.resolve_market_ids(symbols)

    manifest: Dict[str, Any] = {
        "mode": "read_only_incremental_archive",
        "updated_at_utc": now_utc.isoformat(),
        "updated_at_hkt": ts_to_hkt_str(int(now_utc.timestamp() * 1000)),
        "base_url": base_url,
        "market_ids_resolved": market_ids,
        "volume_field": "volume",
        "volume_unit": "base_asset",
        "volume_source": "lighter_candle_v",
        "funding_convention": "signed_hourly_rate > 0 means LONG pays SHORT",
        "direction_meaning_assumed": direction_meaning,
        "zero_interpolation_enforced": True,
        "alerts": [],
        "symbols": {},
        "files_sha256": {},
    }

    critical_failure = False

    for sym in symbols:
        sym_l = sym.lower()
        mid = market_ids[sym]
        sym_report: Dict[str, Any] = {"market_id": mid}

        file_specs = [
            ("15m", MS_15M, OHLCV_COLS, f"{sym_l}_15m.parquet", True),
            ("1m", MS_1M, OHLCV_COLS, f"{sym_l}_1m.parquet", False),
            ("4h", MS_4H, OHLCV_COLS, f"{sym_l}_4h_official.parquet", True),
            ("funding_1h", MS_1H, FUNDING_COLS, f"{sym_l}_funding_1h.parquet", True),
        ]

        loaded_dfs: Dict[str, pd.DataFrame] = {}

        for key, step_ms, val_cols, fname, need_30d_backfill in file_specs:
            fpath = archive_dir / fname
            existing = pd.read_parquet(fpath) if fpath.exists() else None
            end_ms = closed_end[key]

            # 1) 前向增量拉取（带重叠窗）
            if existing is not None and not existing.empty:
                old_max = int(existing["timestamp"].max())
                fwd_start = max(0, old_max - OVERLAP_MS[key])
            else:
                fwd_start = WARMUP_BACKFILL_TARGET_TS if need_30d_backfill else (CONFIRM_CUTOFF_TS - 24 * MS_1H)

            if key == "funding_1h":
                new_fwd = client.fetch_fundings_range(mid, fwd_start, end_ms, direction_meaning=direction_meaning)
            else:
                new_fwd = client.fetch_candles_range(mid, key, fwd_start, end_ms)

            merged, fwd_stats = merge_append_only(existing, new_fwd, step_ms, val_cols, check_stitch_gap=True)

            if fwd_stats["stitch_gap_detected"]:
                msg = f"CRITICAL_STITCH_GAP:{sym}:{key}:missing={fwd_stats['stitch_missing_bars']}"
                manifest["alerts"].append(msg)
                critical_failure = True
            if fwd_stats["drift_rows"] > 0:
                manifest["alerts"].append(f"HISTORICAL_DRIFT_PRESERVED:{sym}:{key}:rows={fwd_stats['drift_rows']}")

            # 2) 若需要 30 天预热且现有起点晚于 WARMUP_30D_TARGET_TS，自动向前回补一次
            backfill_stats: Optional[Dict[str, Any]] = None
            if need_30d_backfill and not merged.empty:
                cur_min = int(merged["timestamp"].min())
                if cur_min > WARMUP_30D_TARGET_TS:
                    bf_end = cur_min + step_ms
                    if key == "funding_1h":
                        new_bf = client.fetch_fundings_range(
                            mid, WARMUP_BACKFILL_TARGET_TS, bf_end, direction_meaning=direction_meaning
                        )
                    else:
                        new_bf = client.fetch_candles_range(mid, key, WARMUP_BACKFILL_TARGET_TS, bf_end)
                    merged, backfill_stats = merge_append_only(
                        merged, new_bf, step_ms, val_cols, check_stitch_gap=False
                    )

            digest = _atomic_write_parquet(merged, fpath)
            manifest["files_sha256"][fname] = digest
            loaded_dfs[key] = merged

            gaps = detect_gaps(merged, step_ms)
            sym_report[key] = {
                "rows": int(len(merged)),
                "start_ts": int(merged["timestamp"].iloc[0]) if not merged.empty else None,
                "start_hkt": ts_to_hkt_str(int(merged["timestamp"].iloc[0])) if not merged.empty else None,
                "end_ts": int(merged["timestamp"].iloc[-1]) if not merged.empty else None,
                "end_hkt": ts_to_hkt_str(int(merged["timestamp"].iloc[-1])) if not merged.empty else None,
                "gap_count": len(gaps),
                "total_missing_bars": sum(g["missing_bars"] for g in gaps),
                "forward_merge": fwd_stats,
                "warmup_backfill": backfill_stats,
            }

        # 15m 30 天预热硬校验
        warmup_check = validate_15m_30d_warmup(loaded_dfs["15m"])
        sym_report["warmup_30d_check"] = warmup_check
        if strict_warmup_30d and not warmup_check["passed"]:
            manifest["alerts"].append(f"WARMUP_30D_FAILED:{sym}")
            critical_failure = True

        # 确认折闭合进度（仅时间戳元数据）
        sym_report["confirm_folds_completeness"] = check_confirm_fold_completeness(
            loaded_dfs["15m"], loaded_dfs["1m"], loaded_dfs["funding_1h"]
        )
        manifest["symbols"][sym] = sym_report

    manifest["all_warmup_30d_passed"] = all(
        manifest["symbols"][s]["warmup_30d_check"]["passed"] for s in symbols
    )
    manifest["all_confirm_folds_complete"] = all(
        manifest["symbols"][s]["confirm_folds_completeness"][f"fold_{fid}"]["complete"]
        for s in symbols
        for fid in ("1", "2")
    )
    manifest["critical_failure"] = critical_failure

    # 原子落盘最新 manifest，并保留不可变历史审计副本
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
    tmp_m = archive_dir / "manifest.json.tmp"
    tmp_m.write_text(manifest_text, encoding="utf-8")
    os.replace(tmp_m, archive_dir / "manifest.json")
    hist_name = f"manifest_{now_utc.strftime('%Y%m%dT%H%M%SZ')}.json"
    (hist_dir / hist_name).write_text(manifest_text, encoding="utf-8")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only incremental confirmation archive for Hypothesis 1.")
    parser.add_argument("--archive-dir", type=Path, required=True, help="Persistent incremental archive directory.")
    parser.add_argument("--seed-from", type=Path, default=None, help="Optional initial snapshot dir to seed archive.")
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--direction-meaning", choices=["payer", "receiver"], default="payer")
    args = parser.parse_args()

    manifest = run_incremental_archive(
        archive_dir=args.archive_dir,
        base_url=args.base_url,
        seed_from=args.seed_from,
        direction_meaning=args.direction_meaning,
    )
    print(json.dumps({
        "updated_at_hkt": manifest["updated_at_hkt"],
        "all_warmup_30d_passed": manifest["all_warmup_30d_passed"],
        "all_confirm_folds_complete": manifest["all_confirm_folds_complete"],
        "alerts": manifest["alerts"],
        "btc_1m_rows": manifest["symbols"]["BTC"]["1m"]["rows"],
        "eth_1m_rows": manifest["symbols"]["ETH"]["1m"]["rows"],
        "btc_15m_warmup_days": manifest["symbols"]["BTC"]["warmup_30d_check"]["actual_warmup_days_before_cutoff"],
        "eth_15m_warmup_days": manifest["symbols"]["ETH"]["warmup_30d_check"]["actual_warmup_days_before_cutoff"],
    }, indent=2, ensure_ascii=False))

    if manifest["critical_failure"]:
        sys.exit(2)


if __name__ == "__main__":
    main()