"""走势结构识别：包含关系合并、分型、摆动定位、通道拟合。

这是「分型 / 通道 / 斐波那契回踩」买点模型的基础层，只做几何识别，不含任何
买卖判断。所有下标都是**原始 K 线**的下标，方便和价格序列对照。

口径说明（缠论）：

- 先处理包含关系，再找分型；不处理包含会在震荡区识别出成堆的假分型；
- 顶分型要求 ``high`` 严格高于左右邻居，底分型要求 ``low`` 严格低于左右邻居。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "MergedBar",
    "Fractal",
    "Swing",
    "Channel",
    "Structure",
    "merge_step",
    "merge_inclusions",
    "find_fractals",
    "swing_from_fractals",
    "detect_swing",
    "detect_structure",
    "detect_structure_from_fractals",
    "downtrend_break_confirmed",
]


@dataclass(frozen=True)
class MergedBar:
    """包含关系合并后的 K 线。"""

    high: float
    low: float
    high_index: int  # 最高价所在的原始下标
    low_index: int   # 最低价所在的原始下标
    start: int       # 合并区间起始原始下标
    end: int         # 合并区间结束原始下标

    @property
    def span(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class Fractal:
    """分型。"""

    kind: str    # "top" / "bottom"
    price: float
    index: int   # 极值所在的原始下标
    merged_index: int

    @property
    def is_top(self) -> bool:
        return self.kind == "top"


@dataclass(frozen=True)
class Swing:
    """一段上涨结构：起点 P0 → 上个分型 P1 → 最高点 P2。"""

    p0: Fractal
    p1: Fractal
    p2_index: int
    p2_price: float

    @property
    def t0(self) -> int:
        return self.p0.index

    @property
    def t1(self) -> int:
        return self.p1.index

    @property
    def t2(self) -> int:
        return self.p2_index

    @property
    def amplitude(self) -> float:
        """这波上涨的幅度（元）。"""
        return self.p2_price - self.p0.price


@dataclass(frozen=True)
class Channel:
    """上涨通道：斜率由 P1→P2 决定，下沿过 P0。"""

    slope: float
    p0_price: float
    p0_index: int
    p2_price: float
    p2_index: int

    def lower(self, t: float) -> float:
        return self.p0_price + self.slope * (t - self.p0_index)

    def upper(self, t: float) -> float:
        return self.p2_price + self.slope * (t - self.p2_index)

    @classmethod
    def from_swing(cls, swing: Swing) -> "Channel":
        if swing.t2 <= swing.t1:
            raise ValueError("P2 必须在 P1 之后")
        slope = (swing.p2_price - swing.p1.price) / (swing.t2 - swing.t1)
        return cls(
            slope=slope,
            p0_price=swing.p0.price,
            p0_index=swing.t0,
            p2_price=swing.p2_price,
            p2_index=swing.t2,
        )


@dataclass
class Structure:
    """一只股票当前的结构快照。"""

    swing: Swing
    channel: Channel
    tops: List[Fractal] = field(default_factory=list)
    bottoms: List[Fractal] = field(default_factory=list)
    downtrend_break: bool = False


# ---------------------------------------------------------------- 合并 / 分型


def merge_step(merged: List[MergedBar], high: float, low: float, index: int) -> None:
    """把一根新 K 线并入已有的合并序列（原地修改）。

    包含关系合并只影响序列尾部，所以可以逐根推进——回测时每根都重算整段是主要开销。
    """
    cur = MergedBar(
        high=float(high), low=float(low),
        high_index=index, low_index=index, start=index, end=index,
    )
    if not merged:
        merged.append(cur)
        return

    prev = merged[-1]
    contained = (cur.high <= prev.high and cur.low >= prev.low) or (
        cur.high >= prev.high and cur.low <= prev.low
    )
    if not contained:
        merged.append(cur)
        return

    upward = True if len(merged) < 2 else prev.high >= merged[-2].high

    if upward:
        new_high = max(prev.high, cur.high)
        new_low = max(prev.low, cur.low)
        high_index = cur.high_index if cur.high >= prev.high else prev.high_index
        low_index = cur.low_index if cur.low >= prev.low else prev.low_index
    else:
        new_high = min(prev.high, cur.high)
        new_low = min(prev.low, cur.low)
        high_index = cur.high_index if cur.high <= prev.high else prev.high_index
        low_index = cur.low_index if cur.low <= prev.low else prev.low_index

    merged[-1] = MergedBar(
        high=new_high, low=new_low,
        high_index=high_index, low_index=low_index,
        start=prev.start, end=cur.end,
    )


def merge_inclusions(high: Sequence[float], low: Sequence[float]) -> List[MergedBar]:
    """按缠论规则合并包含关系，返回合并后的 K 线序列。"""
    highs = np.asarray(high, dtype=float)
    lows = np.asarray(low, dtype=float)
    if highs.shape != lows.shape:
        raise ValueError("high 与 low 长度不一致")

    merged: List[MergedBar] = []
    for i in range(highs.size):
        merge_step(merged, highs[i], lows[i], i)
    return merged


def find_fractals(merged: Sequence[MergedBar]) -> Tuple[List[Fractal], List[Fractal]]:
    """在合并序列上找顶/底分型，返回 ``(tops, bottoms)``。"""
    tops: List[Fractal] = []
    bottoms: List[Fractal] = []
    for i in range(1, len(merged) - 1):
        cur, left, right = merged[i], merged[i - 1], merged[i + 1]
        if cur.high > left.high and cur.high > right.high:
            tops.append(Fractal("top", cur.high, cur.high_index, i))
        if cur.low < left.low and cur.low < right.low:
            bottoms.append(Fractal("bottom", cur.low, cur.low_index, i))
    return tops, bottoms


# ---------------------------------------------------------------- 摆动结构


def _as_arrays(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    highs = frame["high"].astype(float).to_numpy()
    lows = frame["low"].astype(float).to_numpy()
    closes = frame["close"].astype(float).to_numpy()
    return highs, lows, closes


def swing_from_fractals(
    frame: pd.DataFrame,
    tops: Sequence[Fractal],
    bottoms: Sequence[Fractal],
    lookback: int = 120,
    min_leg_bars: int = 3,
    min_leg_rise: float = 0.0,
) -> Optional[Swing]:
    """用已算好的分型定位 P0/P1/P2（避免重复合并包含关系）。"""
    if frame is None or len(frame) < 10:
        return None

    highs = frame["high"].to_numpy(dtype=float)
    n = len(highs)
    window_start = max(0, n - int(lookback))

    seg = highs[window_start:]
    if seg.size == 0:
        return None
    p2_index = int(window_start + int(np.argmax(seg)))
    p2_price = float(highs[p2_index])

    # P0：P2 之前、窗口内最低的底分型（同价取更晚的那个）
    candidates = [b for b in bottoms if window_start <= b.index < p2_index]
    if not candidates:
        return None
    p0 = min(candidates, key=lambda f: (f.price, -f.index))

    # P1：P0 与 P2 之间、P2 之前最近的顶分型
    between = [t for t in tops if p0.index < t.index < p2_index]
    if not between:
        return None
    p1 = max(between, key=lambda f: f.index)

    if p2_price <= p0.price:
        return None
    if p2_index - p1.index < max(1, int(min_leg_bars)):
        return None
    if p1.price > 0 and (p2_price - p1.price) / p1.price < min_leg_rise:
        return None

    return Swing(p0=p0, p1=p1, p2_index=p2_index, p2_price=p2_price)


def detect_structure_from_fractals(
    frame: pd.DataFrame,
    tops: Sequence[Fractal],
    bottoms: Sequence[Fractal],
    lookback: int = 120,
    require_downtrend_break: bool = True,
    min_leg_bars: int = 3,
    min_leg_rise: float = 0.0,
) -> Optional[Structure]:
    """用已算好的分型识别结构（回测时逐根推进用）。"""
    swing = swing_from_fractals(frame, tops, bottoms, lookback, min_leg_bars, min_leg_rise)
    if swing is None:
        return None

    broken = downtrend_break_confirmed(frame, tops, swing.t0, swing.t2)
    if require_downtrend_break and not broken:
        return None

    return Structure(
        swing=swing,
        channel=Channel.from_swing(swing),
        tops=list(tops),
        bottoms=list(bottoms),
        downtrend_break=broken,
    )


def detect_swing(
    frame: pd.DataFrame,
    lookback: int = 120,
    min_leg_bars: int = 3,
    min_leg_rise: float = 0.0,
) -> Optional[Swing]:
    """在最近 ``lookback`` 根内定位 P0 / P1 / P2。定位不到返回 ``None``。

    ``min_leg_bars`` / ``min_leg_rise`` 用来排除退化通道：若 P1 与 P2 只隔两三根、
    价差不到 1%，连出来的「通道」几乎是水平线，不是真正的上涨通道。
    """
    merged = merge_inclusions(frame["high"].to_numpy(dtype=float), frame["low"].to_numpy(dtype=float))
    tops, bottoms = find_fractals(merged)
    return swing_from_fractals(
        frame, tops, bottoms, lookback, min_leg_bars=min_leg_bars, min_leg_rise=min_leg_rise
    )


def downtrend_break_confirmed(
    frame: pd.DataFrame,
    tops: Sequence[Fractal],
    p0_index: int,
    p2_index: int,
) -> bool:
    """P0 之前的下跌趋势线是否已被向上突破。

    用「P0 之前最近两个递减的顶分型」连成下跌趋势线，要求 P2 之前有收盘价站上该线。
    找不到这样一对顶分型 → 认为下跌结构未确认。
    """
    before = [t for t in tops if t.index < p0_index]
    if len(before) < 2:
        return False

    tb = before[-1]
    ta = next((t for t in reversed(before[:-1]) if t.price > tb.price), None)
    if ta is None or tb.index - ta.index < 2:
        return False

    slope = (tb.price - ta.price) / (tb.index - ta.index)
    _, _, closes = _as_arrays(frame)

    end = min(p2_index, len(closes) - 1)
    for k in range(tb.index, end + 1):
        line = ta.price + slope * (k - ta.index)
        if closes[k] > line:
            return True
    return False


def detect_structure(
    frame: pd.DataFrame,
    lookback: int = 120,
    require_downtrend_break: bool = True,
    min_leg_bars: int = 3,
    min_leg_rise: float = 0.0,
) -> Optional[Structure]:
    """一次算完摆动结构 + 通道 + 下跌结构突破确认。"""
    highs, lows, _ = _as_arrays(frame)
    merged = merge_inclusions(highs, lows)
    tops, bottoms = find_fractals(merged)
    return detect_structure_from_fractals(
        frame,
        tops,
        bottoms,
        lookback=lookback,
        require_downtrend_break=require_downtrend_break,
        min_leg_bars=min_leg_bars,
        min_leg_rise=min_leg_rise,
    )
