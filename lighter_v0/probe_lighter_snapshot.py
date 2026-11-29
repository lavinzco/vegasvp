from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

DEFAULT_BASE_URL = "https://mainnet.zklighter.elliot.ai"
MS_15M = 15 * 60 * 1000
MS_1H = 60 * 60 * 1000
MS_4H = 4 * 60 * 60 * 1000


def normalize_lighter_funding(
    raw_rate: float | str,
    direction: str,
    direction_meaning: str = "payer",
    rate_is_percent: bool = True,
) -> float:
    """
    将 Lighter /api/v1/fundings 原始字段统一清洗为带符号小时小数 signed_hourly_rate。
    约定：
      - signed_hourly_rate > 0：多头付给空头（LONG 支出，SHORT 收入）
      - signed_hourly_rate < 0：空头付给多头（SHORT 支出，LONG 收入）

    说明：
      Lighter /api/v1/fundings 的 rate 为小时百分比数值（如 "0.0012" 表示 0.0012%），
      direction 为 "long" 或 "short"。若实盘核对发现 direction 表示收款方而非付款方，
      在核对确认后将 direction_meaning 改为 "receiver" 并重落快照。
    """
    mag = abs(float(raw_rate))
    hourly_dec = mag / 100.0 if rate_is_percent else mag
    if hourly_dec == 0.0:
        return 0.0

    d = str(direction).strip().lower()
    if d not in ("long", "short"):
        raise ValueError(f"Unexpected funding direction: {direction!r}")

    if direction_meaning == "payer":
        # direction=="long" => 多头付费 => 正值；direction=="short" => 空头付费 => 负值
        return hourly_dec if d == "long" else -hourly_dec
    if direction_meaning == "receiver":
        return -hourly_dec if d == "long" else hourly_dec
    raise ValueError(f"Unsupported direction_meaning: {direction_meaning!r}")


def _to_ms(ts: Any) -> int:
    v = int(float(ts))
    return v * 1000 if v < 10_000_000_000 else v


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LighterRestClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: int = 20, sleep_sec: float = 0.2):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.sleep_sec = sleep_sec
        self.session = requests.Session()

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def resolve_market_ids(self, symbols: List[str]) -> Dict[str, int]:
        """从 /api/v1/orderBooks 解析 BTC / ETH 的 market_id"""
        data = self._get("/api/v1/orderBooks")
        books = data.get("order_books") or data.get("data") or []
        found: Dict[str, int] = {}
        wanted = {s.upper() for s in symbols}
        for item in books:
            sym = str(item.get("symbol", "")).upper()
            # 兼容 "BTC", "BTC-USD", "BTC-PERP", "BTCUSDC" 等命名
            base = sym.replace("-PERP", "").replace("-USD", "").replace("USDC", "").replace("USDT", "")
            if base in wanted and base not in found:
                found[base] = int(item["market_id"])
        missing = wanted - set(found.keys())
        if missing:
            raise RuntimeError(f"Failed to resolve market_id for {missing}. Raw sample: {books[:3]}")
        return found

    def fetch_live_funding_snapshot(self) -> Dict[str, Any]:
        """拉取 /api/v1/funding-rates 实时 8h 费率快照，用于交叉校验符号与量级"""
        try:
            return self._get("/api/v1/funding-rates")
        except Exception as exc:
            return {"error": str(exc)}

    def fetch_candles_all(
        self,
        market_id: int,
        resolution: str,
        end_ms: int,
        max_pages: int = 200,
        count_back: int = 500,
    ) -> pd.DataFrame:
        """从 end_ms 向前翻页探测全部可用历史 K 线"""
        step_ms = MS_15M if resolution == "15m" else MS_4H
        rows: Dict[int, Dict[str, Any]] = {}
        cursor_end = end_ms

        for _ in range(max_pages):
            cursor_start = max(0, cursor_end - count_back * step_ms)
            payload = self._get(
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
            new_count = 0
            for c in candles:
                ts = _to_ms(c.get("t", c.get("timestamp")))
                if ts not in rows:
                    new_count += 1
                rows[ts] = {
                    "timestamp": ts,
                    "open": float(c.get("o", c.get("open"))),
                    "high": float(c.get("h", c.get("high"))),
                    "low": float(c.get("l", c.get("low"))),
                    "close": float(c.get("c", c.get("close"))),
                    "volume": float(c.get("v", c.get("volume0", c.get("volume", 0.0)))),
                }
                oldest_ts = ts if oldest_ts is None else min(oldest_ts, ts)

            if new_count == 0 or oldest_ts is None or oldest_ts <= 0:
                break
            cursor_end = oldest_ts - step_ms
            time.sleep(self.sleep_sec)

        if not rows:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows.values()).sort_values("timestamp").reset_index(drop=True)
        return df

    def fetch_fundings_all(
        self,
        market_id: int,
        end_ms: int,
        direction_meaning: str = "payer",
        max_pages: int = 100,
        count_back: int = 750,
    ) -> pd.DataFrame:
        """向前翻页探测全部可用 1h 历史资金费，保留原始字段以便核对符号"""
        rows: Dict[int, Dict[str, Any]] = {}
        cursor_end = end_ms

        for _ in range(max_pages):
            cursor_start = max(0, cursor_end - count_back * MS_1H)
            payload = self._get(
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
            new_count = 0
            for item in items:
                ts = _to_ms(item["timestamp"])
                raw_rate = str(item["rate"])
                direction = str(item.get("direction", ""))
                signed_rate = normalize_lighter_funding(
                    raw_rate=raw_rate,
                    direction=direction,
                    direction_meaning=direction_meaning,
                )
                if ts not in rows:
                    new_count += 1
                rows[ts] = {
                    "timestamp": ts,
                    "raw_rate": raw_rate,
                    "direction": direction,
                    "signed_hourly_rate": signed_rate,
                }
                oldest_ts = ts if oldest_ts is None else min(oldest_ts, ts)

            if new_count == 0 or oldest_ts is None or oldest_ts <= 0:
                break
            cursor_end = oldest_ts - MS_1H
            time.sleep(self.sleep_sec)

        if not rows:
            return pd.DataFrame(columns=["timestamp", "raw_rate", "direction", "signed_hourly_rate"])
        return pd.DataFrame(rows.values()).sort_values("timestamp").reset_index(drop=True)


def detect_gaps(df: pd.DataFrame, expected_step_ms: int) -> List[Dict[str, Any]]:
    if len(df) < 2:
        return []
    gaps: List[Dict[str, Any]] = []
    ts_list = df["timestamp"].tolist()
    for prev_ts, cur_ts in zip(ts_list[:-1], ts_list[1:]):
        diff = cur_ts - prev_ts
        if diff > expected_step_ms:
            gaps.append(
                {
                    "from_ts": int(prev_ts),
                    "to_ts": int(cur_ts),
                    "missing_bars": int(diff // expected_step_ms) - 1,
                }
            )
    return gaps


def summarize_funding_samples(df: pd.DataFrame, n_each: int = 5) -> Dict[str, Any]:
    """分别抽取多头付费与空头付费样本写入 manifest，供人工核对 Lighter 页面"""
    if df.empty:
        return {"long_samples": [], "short_samples": [], "counts": {}}
    long_df = df[df["direction"].str.lower() == "long"].tail(n_each)
    short_df = df[df["direction"].str.lower() == "short"].tail(n_each)
    return {
        "counts": df["direction"].str.lower().value_counts().to_dict(),
        "long_samples": long_df.to_dict(orient="records"),
        "short_samples": short_df.to_dict(orient="records"),
    }


def cross_check_4h_synthesis(df_15m: pd.DataFrame, df_4h_official: pd.DataFrame) -> Dict[str, Any]:
    """对比 15m 合成 4h 与官方 4h 的极值差异（仅作诊断，回测一律使用 15m 合成 4h）"""
    if df_15m.empty or df_4h_official.empty:
        return {"compared_bars": 0}
    tmp = df_15m.copy()
    tmp["bucket_4h"] = (tmp["timestamp"] // MS_4H) * MS_4H
    synth = (
        tmp.groupby("bucket_4h")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            count_15m=("timestamp", "count"),
        )
        .reset_index()
        .rename(columns={"bucket_4h": "timestamp"})
    )
    # 仅比对完整的 16 根 15m 合成棒
    synth_full = synth[synth["count_15m"] == 16]
    merged = synth_full.merge(df_4h_official, on="timestamp", suffixes=("_synth", "_off"))
    if merged.empty:
        return {"compared_bars": 0}

    max_high_diff_bps = float(((merged["high_synth"] - merged["high_off"]).abs() / merged["high_off"]).max() * 1e4)
    max_low_diff_bps = float(((merged["low_synth"] - merged["low_off"]).abs() / merged["low_off"]).max() * 1e4)
    max_close_diff_bps = float(((merged["close_synth"] - merged["close_off"]).abs() / merged["close_off"]).max() * 1e4)
    return {
        "compared_bars": int(len(merged)),
        "max_high_diff_bps": round(max_high_diff_bps, 4),
        "max_low_diff_bps": round(max_low_diff_bps, 4),
        "max_close_diff_bps": round(max_close_diff_bps, 4),
    }


def run_probe(
    out_root: Path,
    base_url: str,
    direction_meaning: str,
    symbols: List[str],
) -> Path:
    now_utc = datetime.now(timezone.utc)
    end_ms = (int(now_utc.timestamp() * 1000) // MS_15M) * MS_15M
    snap_dir = out_root / f"lighter_btc_eth_{now_utc.strftime('%Y%m%d')}"
    snap_dir.mkdir(parents=True, exist_ok=True)

    client = LighterRestClient(base_url=base_url)
    market_ids = client.resolve_market_ids(symbols)
    live_funding = client.fetch_live_funding_snapshot()

    manifest: Dict[str, Any] = {
        "created_at_utc": now_utc.isoformat(),
        "base_url": base_url,
        "funding_convention": "signed_hourly_rate > 0 means LONG pays SHORT",
        "direction_meaning_assumed": direction_meaning,
        "funding_sign_verified_by_human": False,
        "live_funding_crosscheck_raw": live_funding,
        "symbols": {},
        "files_sha256": {},
    }

    for sym in symbols:
        sym_l = sym.lower()
        mid = market_ids[sym.upper()]
        df_15m = client.fetch_candles_all(mid, "15m", end_ms)
        df_4h = client.fetch_candles_all(mid, "4h", end_ms)
        df_fund = client.fetch_fundings_all(mid, end_ms, direction_meaning=direction_meaning)

        p_15m = snap_dir / f"{sym_l}_15m.parquet"
        p_4h = snap_dir / f"{sym_l}_4h_official.parquet"
        p_fund = snap_dir / f"{sym_l}_funding_1h.parquet"
        df_15m.to_parquet(p_15m, index=False)
        df_4h.to_parquet(p_4h, index=False)
        df_fund.to_parquet(p_fund, index=False)

        for p in (p_15m, p_4h, p_fund):
            manifest["files_sha256"][p.name] = _sha256_file(p)

        span_15m_days = (
            (int(df_15m["timestamp"].iloc[-1]) - int(df_15m["timestamp"].iloc[0])) / 86_400_000.0
            if len(df_15m) >= 2
            else 0.0
        )
        manifest["symbols"][sym.upper()] = {
            "market_id": mid,
            "candles_15m": {
                "rows": int(len(df_15m)),
                "start_ts": int(df_15m["timestamp"].iloc[0]) if not df_15m.empty else None,
                "end_ts": int(df_15m["timestamp"].iloc[-1]) if not df_15m.empty else None,
                "span_days": round(span_15m_days, 2),
                "gaps": detect_gaps(df_15m, MS_15M),
            },
            "candles_4h_official": {
                "rows": int(len(df_4h)),
                "start_ts": int(df_4h["timestamp"].iloc[0]) if not df_4h.empty else None,
                "end_ts": int(df_4h["timestamp"].iloc[-1]) if not df_4h.empty else None,
                "gaps": detect_gaps(df_4h, MS_4H),
                "vs_15m_synthesis": cross_check_4h_synthesis(df_15m, df_4h),
            },
            "funding_1h": {
                "rows": int(len(df_fund)),
                "start_ts": int(df_fund["timestamp"].iloc[0]) if not df_fund.empty else None,
                "end_ts": int(df_fund["timestamp"].iloc[-1]) if not df_fund.empty else None,
                "gaps": detect_gaps(df_fund, MS_1H),
                "sign_verification_samples": summarize_funding_samples(df_fund),
            },
        }

    manifest_path = snap_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Snapshot frozen at: {snap_dir}")
    print(f"[ACTION REQUIRED] Inspect {manifest_path} -> sign_verification_samples before trusting funding PnL.")
    return snap_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe Lighter BTC/ETH history and freeze dated snapshot.")
    parser.add_argument("--out-root", type=Path, default=Path("snapshots"))
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--direction-meaning", choices=["payer", "receiver"], default="payer")
    args = parser.parse_args()
    run_probe(args.out_root, args.base_url, args.direction_meaning, ["BTC", "ETH"])


if __name__ == "__main__":
    main()