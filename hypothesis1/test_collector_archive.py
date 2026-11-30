import pandas as pd

from hypothesis1.collect_confirmation_snapshot import (
    MS_15M,
    MS_1M,
    MS_DAY,
    CONFIRM_CUTOFF_TS,
    OHLCV_COLS,
    merge_append_only,
    validate_15m_30d_warmup,
)


def test_append_only_preserves_history_and_flags_drift() -> None:
    old = pd.DataFrame({
        "timestamp": [1000, 1000 + MS_1M, 1000 + 2 * MS_1M],
        "open": [10.0, 11.0, 12.0], "high": [10.5, 11.5, 12.5],
        "low": [9.5, 10.5, 11.5], "close": [10.2, 11.2, 12.2], "volume": [1.0, 2.0, 3.0],
    })
    new = pd.DataFrame({
        "timestamp": [1000 + MS_1M, 1000 + 2 * MS_1M, 1000 + 3 * MS_1M],
        "open": [11.0, 12.0, 13.0], "high": [11.5, 12.5, 13.5],
        "low": [10.5, 11.5, 12.5], "close": [11.2, 99.9, 13.2], "volume": [2.0, 3.0, 4.0],
    })
    merged, st = merge_append_only(old, new, MS_1M, OHLCV_COLS)
    assert len(merged) == 4
    assert st["added_rows"] == 1 and st["drift_rows"] == 1 and st["stitch_gap_detected"] is False
    # 历史已归档行保持 12.2，不被 99.9 覆盖
    assert merged.loc[merged["timestamp"] == 1000 + 2 * MS_1M, "close"].iloc[0] == 12.2


def test_stitch_gap_triggers_critical_flag() -> None:
    old = pd.DataFrame({"timestamp": [1000], "open": [10.0], "high": [10.0], "low": [10.0], "close": [10.0], "volume": [1.0]})
    new = pd.DataFrame({"timestamp": [1000 + 10 * MS_1M], "open": [20.0], "high": [20.0], "low": [20.0], "close": [20.0], "volume": [1.0]})
    _, st = merge_append_only(old, new, MS_1M, OHLCV_COLS, check_stitch_gap=True)
    assert st["stitch_gap_detected"] is True and st["stitch_missing_bars"] == 9


def test_15m_30d_warmup_validator_rejects_19d_and_accepts_30d() -> None:
    def _build_15m(days_before_cutoff: int) -> pd.DataFrame:
        start = CONFIRM_CUTOFF_TS - days_before_cutoff * MS_DAY
        n = (CONFIRM_CUTOFF_TS - start) // MS_15M
        return pd.DataFrame({
            "timestamp": [start + i * MS_15M for i in range(n)],
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 50.0,
        })

    res_19d = validate_15m_30d_warmup(_build_15m(19))
    assert res_19d["passed"] is False

    res_30d = validate_15m_30d_warmup(_build_15m(30))
    assert res_30d["passed"] is True
    assert res_30d["completed_4h_bars_before_cutoff"] >= 180