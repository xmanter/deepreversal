"""底部背离反转策略的核心口径测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.reversal import (
    Pivot,
    ReversalConfig,
    TrendInfo,
    _clean_pivots,
    _macd_extreme,
    add_indicators,
    atr_zigzag,
    find_divergences,
    find_prev_top,
)
from src.reversal import find_divergences_macd, find_downtrend, find_macd_troughs
from src.reversal_data import merge_snapshot, trim_frame
from src.zhongshu import find_zhongshu, macd_area
from src.structure import Fractal


def make_frame(closes: list[float]) -> pd.DataFrame:
    close = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=len(close)),
        "code": "000001",
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": 10000,
        "amount": 1e8,
        "amplitude": 2.0,
        "pct_chg": 0.0,
        "change": 0.0,
        "turnover": 1.0,
    })


def test_hist_is_dif_minus_dea():
    frame = make_frame([10 + i * 0.1 for i in range(80)])
    data = add_indicators(frame, ReversalConfig())
    assert np.allclose(data["hist"], data["dif"] - data["dea"])
    assert data["atr"].iloc[-1] > 0


def test_trim_frame_keeps_last_260_bars():
    frame = make_frame([10 + i * 0.01 for i in range(300)])
    trimmed = trim_frame(frame, 260)
    assert len(trimmed) == 260
    assert trimmed["date"].iloc[0] == frame["date"].iloc[40]
    assert trimmed["date"].iloc[-1] == frame["date"].iloc[-1]


def test_merge_snapshot_rescales_history_on_ex_date():
    import tempfile
    from pathlib import Path

    import pandas as pd
    from src.reversal_data import KLINE_SCHEMA

    tmp_path = Path(tempfile.mkdtemp())
    (tmp_path / "daily").mkdir()
    old = pd.DataFrame([
        {"date": "2026-11-26", "code": "000001", "open": 10, "high": 10.2,
         "low": 9.8, "close": 10, "volume": 100, "amount": 1000,
         "amplitude": 4, "pct_chg": 0, "change": 0, "turnover": 1},
        {"date": "2026-11-27", "code": "000001", "open": 10, "high": 10.2,
         "low": 9.8, "close": 10, "volume": 100, "amount": 1000,
         "amplitude": 4, "pct_chg": 0, "change": 0, "turnover": 1},
    ])
    old[KLINE_SCHEMA].to_pickle(tmp_path / "daily" / "000001.pkl")
    snapshot = pd.DataFrame([{
        "date": "2026-11-30", "code": "000001", "open": 9.1, "high": 9.3,
        "low": 9.0, "close": 9.2, "volume": 100, "amount": 920,
        "amplitude": 3, "pct_chg": 2.2, "change": 0.2, "turnover": 1,
        "prev_close": 9.0,
    }])
    stats = merge_snapshot(snapshot, tmp_path, pd.Timestamp("2026-11-27"))
    merged = pd.read_pickle(tmp_path / "daily" / "000001.pkl")
    assert stats["adjusted"] == 1
    assert merged.iloc[-2]["close"] == 9.0
    assert merged.iloc[-1]["close"] == 9.2


def test_macd_troughs_only_below_zero():
    closes = [20 - i * 0.05 for i in range(120)]
    frame = add_indicators(make_frame(closes), ReversalConfig())
    troughs = find_macd_troughs(frame, ReversalConfig())
    assert troughs, "下跌序列里应当能找到 MACD 柱低点"
    assert all(t.hist < 0 for t in troughs)
    assert all(t.price_idx >= 0 for t in troughs)


def test_macd_hybrid_links_divergences_across_false_bounce():
    """三段下台阶、每段跌速递减，MACD 柱低点逐级抬高。

    swing 口径会被中间那段反弹低点打断；混合口径应能连成 2 次背离。
    """
    closes = [20 + i * 0.1 for i in range(100)]        # 20 -> 29.9 上涨
    closes += [29.9 - i * 0.27 for i in range(1, 31)]  # 急跌到约 22
    closes += [22 + i * 0.14 for i in range(1, 16)]    # 反弹到约 24
    closes += [24 - i * 0.10 for i in range(1, 41)]    # 缓跌到 20
    closes += [20 + i * 0.13 for i in range(1, 11)]    # 反弹到约 21.3
    closes += [21.3 - i * 0.075 for i in range(1, 31)] # 更缓跌到约 19
    closes += [19 + i * 0.05 for i in range(1, 6)]
    frame = add_indicators(make_frame(closes), ReversalConfig())
    cfg = ReversalConfig()
    h0_idx = int(np.argmax(frame["high"].to_numpy()[:110]))
    n = len(frame)
    last_idx = h0_idx + int(np.argmin(frame["low"].to_numpy()[h0_idx:]))
    trend = TrendInfo(
        h0=Pivot("H", h0_idx, float(frame["high"].iloc[h0_idx]), None, 0.0),
        highs=[], lows=[],
        last_low=Pivot("L", last_idx, float(frame["low"].iloc[last_idx]), None, 0.0),
        drawdown=0.3,
    )
    pairs, count = find_divergences_macd(frame, trend, cfg)
    assert count >= 1, f"应能连出背离，实际 {count}"
    assert all(p.is_divergence for p in pairs)


def test_find_zhongshu_three_overlapping_segments():
    pivots = [
        Pivot("H", 0, 30.0, None, 0.0),
        Pivot("L", 2, 25.0, None, 0.0),
        Pivot("H", 4, 29.0, None, 0.0),
        Pivot("L", 6, 26.0, None, 0.0),
        Pivot("H", 8, 28.0, None, 0.0),
        Pivot("L", 10, 27.0, None, 0.0),
    ]
    zss = find_zhongshu(pivots)
    assert zss
    assert zss[0].low == 26.0
    assert zss[0].high == 29.0


def test_macd_area_counts_negative_hist():
    frame = make_frame([10.0] * 20)
    frame["hist"] = [0.0] * 10 + [-1.0, -2.0, 1.0] + [0.0] * 7
    assert macd_area(frame, 10, 12, "down") == 3.0
    assert macd_area(frame, 10, 12, "up") == 1.0


def test_log_macd_uses_log_close():
    frame = make_frame([10 + i * 0.15 for i in range(100)])
    data = add_indicators(frame, ReversalConfig(macd_log_price=True))
    price = np.log(frame["close"].astype(float))
    expected = (
        price.ewm(span=12, adjust=False).mean()
        - price.ewm(span=26, adjust=False).mean()
    )
    assert np.allclose(data["dif"], expected)
    plain = add_indicators(frame, ReversalConfig())
    assert not np.allclose(data["dif"], plain["dif"])


def test_zigzag_alternates_and_marks_last_unconfirmed():
    # 一段上涨 + 一段下跌，反向幅度足够触发 zigzag
    closes = (
        [10 + i * 0.35 for i in range(30)]
        + [20.15 - i * 0.45 for i in range(30)]
    )
    frame = make_frame(closes)
    data = add_indicators(frame, ReversalConfig(zigzag_atr=1.0, zigzag_min_pct=0.02))
    pivots = atr_zigzag(data, ReversalConfig(zigzag_atr=1.0, zigzag_min_pct=0.02))
    assert len(pivots) >= 2
    kinds = [p.kind for p in pivots]
    for a, b in zip(kinds, kinds[1:]):
        assert a != b
    assert pivots[-1].confirm_idx is None


def test_clean_pivots_keeps_more_extreme_for_same_kind():
    pivots = [
        Pivot("H", 10, 10.0, 12, 1.0),
        Pivot("H", 11, 11.0, 13, 1.0),
        Pivot("L", 20, 5.0, 22, 1.0),
        Pivot("L", 21, 4.0, 23, 1.0),
    ]
    cleaned = _clean_pivots(pivots)
    assert [(p.kind, p.price) for p in cleaned] == [("H", 11.0), ("L", 4.0)]


def test_macd_extreme_uses_plus_minus_two_bars():
    frame = pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=10),
        "hist": [0.0, -1.0, -5.0, -2.0, -4.0, -0.5, -3.0, -1.5, -2.0, 0.0],
        "dif": [0.0] * 10,
    })
    value, idx, _ = _macd_extreme(frame, 2, 2)
    assert (value, idx) == (-5.0, 2)

    # idx=4 的 ±2 窗口是 2..6，最小值仍是 idx=2 的 -5
    value, idx, _ = _macd_extreme(frame, 4, 2)
    assert (value, idx) == (-5.0, 2)


def make_trend() -> TrendInfo:
    h0 = Pivot("H", 5, 100.0, 8, 2.0)
    highs = [Pivot("H", 15, 90.0, 18, 2.0), Pivot("H", 25, 80.0, 28, 2.0)]
    lows = [
        Pivot("L", 10, 70.0, 12, 2.0),
        Pivot("L", 20, 60.0, 22, 2.0),
        Pivot("L", 30, 50.0, None, 2.0),
    ]
    return TrendInfo(h0=h0, highs=highs, lows=lows, last_low=lows[-1], drawdown=0.5)


def test_consecutive_divergence_requires_two_pairs():
    frame = pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=40),
        "hist": np.zeros(40),
        "dif": np.zeros(40),
    })
    # 三个低点：价格 70 -> 60 -> 50；HIST -5 -> -3 -> -1
    for idx, value in ((10, -5.0), (20, -3.0), (30, -1.0)):
        frame.loc[idx, "hist"] = value

    pairs, count = find_divergences(frame, make_trend(), ReversalConfig())
    assert len(pairs) == 2
    assert all(p.is_divergence for p in pairs)
    assert count == 2

    # 第二对 HIST 反而创新低，连续计数从最新往前断掉
    frame.loc[30, "hist"] = -6.0
    pairs, count = find_divergences(frame, make_trend(), ReversalConfig())
    assert len(pairs) == 2
    assert pairs[0].is_divergence
    assert not pairs[1].is_divergence
    assert count == 0


def test_default_requires_two_divergences():
    assert ReversalConfig().min_divergences == 2


def test_prev_top_uses_last_swing_high_before_low():
    frame = pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=40),
        "atr": [2.0] * 40,
    })
    h0 = Pivot("H", 5, 100.0, 8, 2.0)
    highs = [
        Pivot("H", 15, 90.0, 18, 2.0),
        Pivot("H", 25, 80.0, 28, 2.0),
        # 低点之后才出现的反弹高点，不能拿来当收回线
        Pivot("H", 35, 85.0, None, 2.0),
    ]
    lows = [
        Pivot("L", 10, 70.0, 12, 2.0),
        Pivot("L", 30, 50.0, None, 2.0),
    ]
    trend = TrendInfo(h0=h0, highs=highs, lows=lows, last_low=lows[-1], drawdown=0.5)
    bottom = Fractal("bottom", 50.0, 30, 0)

    top, reason = find_prev_top(frame, trend, bottom, ReversalConfig())
    assert reason == ""
    assert top is not None
    assert top.idx == 25
    assert top.price == 80.0
