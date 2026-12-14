"""简化缠论：中枢 + 力度（MACD 面积）判断。

只用 ATR zigzag 的笔（相邻摆动点之间的连线）：
- 连续三笔有重叠区间 -> 一个中枢（重叠区间 [zd, zg]）；
- 下跌离开中枢的最后一笔，与之前同方向的一笔比较：
  价格新低 + MACD 面积更小 -> 背驰。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from .reversal import Pivot, ReversalConfig


@dataclass
class ZhongShu:
    start: int      # 起始笔在 pivots 里的位置
    end: int        # 结束笔的位置（最后一笔的起点）
    low: float      # zd
    high: float     # zg


@dataclass
class ZhongShuResult:
    ok: bool
    reason: str
    last_low: Optional[Pivot] = None
    prev_low: Optional[Pivot] = None
    last_high: Optional[Pivot] = None
    prev_high: Optional[Pivot] = None
    zhongshus: Optional[List[ZhongShu]] = None
    area_last: float = 0.0
    area_prev: float = 0.0
    price_ll: bool = False
    strength_weaker: bool = False


def _segments(pivots: Sequence[Pivot]):
    """相邻摆动点构成的笔。"""
    out = []
    for i in range(len(pivots) - 1):
        a, b = pivots[i], pivots[i + 1]
        out.append((i, a, b, min(a.price, b.price), max(a.price, b.price)))
    return out


def find_zhongshu(pivots: Sequence[Pivot], min_overlap: float = 0.0) -> List[ZhongShu]:
    """连续三笔重叠区间即中枢；相邻中枢不合并。"""
    segs = _segments(pivots)
    n = len(segs)
    out: List[ZhongShu] = []
    i = 0
    while i + 2 < n:
        lo = max(segs[i][3], segs[i + 1][3], segs[i + 2][3])
        hi = min(segs[i][4], segs[i + 1][4], segs[i + 2][4])
        if hi - lo <= min_overlap:
            i += 1
            continue
        j = i + 2
        # 后续笔仍与 [lo, hi] 有重叠则延伸
        while j + 1 < n and segs[j + 1][4] > lo and segs[j + 1][3] < hi:
            j += 1
        out.append(ZhongShu(start=i, end=j, low=lo, high=hi))
        i = j + 1
    return out


def macd_area(frame: pd.DataFrame, start_idx: int, end_idx: int, direction: str) -> float:
    """一笔的 MACD 力度：区间内 HIST 的面积（下跌取负柱绝对值，上涨取正柱）。"""
    lo, hi = max(0, min(start_idx, end_idx)), min(len(frame) - 1, max(start_idx, end_idx))
    hist = frame["hist"].to_numpy(dtype=float)[lo:hi + 1]
    hist = hist[np.isfinite(hist)]
    if hist.size == 0:
        return 0.0
    if direction == "down":
        return float(np.abs(hist[hist < 0]).sum())
    return float(hist[hist > 0].sum())


def zhongshu_bottom_divergence(
    frame: pd.DataFrame,
    pivots: Sequence[Pivot],
    cfg: ReversalConfig | None = None,
) -> ZhongShuResult:
    """判断最新一笔下跌是否对前一笔下跌构成背驰（价格新低 + 力度更弱）。"""
    cfg = cfg or ReversalConfig()
    lows = [p for p in pivots if p.kind == "L"]
    highs = [p for p in pivots if p.kind == "H"]
    if len(lows) < 2 or len(highs) < 2:
        return ZhongShuResult(False, "摆动点不足")

    # 背驰低点 = 最近一段下跌里的最低摆动低点；之后更高的低点才是买2/底分型
    recent = lows[-cfg.zhongshu_max_lows:] if cfg.zhongshu_max_lows > 0 else lows
    last_low = min(recent, key=lambda p: p.price)
    if lows.index(last_low) == 0:
        return ZhongShuResult(False, "低点不足")
    last_candidates = [p for p in highs if p.idx < last_low.idx]
    if not last_candidates:
        return ZhongShuResult(False, "高点不足", last_low=last_low)
    last_high = last_candidates[-1]

    downs = []
    for i in range(len(pivots) - 1):
        a, b = pivots[i], pivots[i + 1]
        if a.kind == "H" and b.kind == "L":
            downs.append((a, b, macd_area(frame, a.idx, b.idx, "down")))

    last_leg = next((leg for leg in downs if leg[1].idx == last_low.idx), None)
    if last_leg is None:
        return ZhongShuResult(False, "最新低点不是下跌笔终点", last_low=last_low)
    prevs = [leg for leg in downs
             if leg[1].idx < last_low.idx and leg[2] > 0 and leg[1].price > last_low.price]
    if not prevs:
        return ZhongShuResult(False, "没有可比较的前一笔下跌", last_low=last_low)
    prev_high, prev_low, area_prev = prevs[-1]
    area_last = last_leg[2]

    zss = find_zhongshu(pivots)
    if not zss:
        return ZhongShuResult(False, "没有中枢", last_low=last_low, prev_low=prev_low,
                          last_high=last_high, prev_high=prev_high)

    price_ll = last_low.price < prev_low.price
    weaker = area_last < area_prev * (1.0 - cfg.zhongshu_weaker_tol) if area_prev > 0 else False
    low_pos = pivots.index(last_low)
    last_zs = [z for z in zss if z.end < low_pos]
    leave = bool(last_zs and last_low.price < last_zs[-1].low)
    ok = bool(price_ll and weaker and leave)

    if not price_ll:
        reason = "最新低点没有创新低"
    elif not weaker:
        reason = f"力度没有减弱（{area_last:.2f} vs {area_prev:.2f}）"
    elif not leave:
        reason = "没有向下离开中枢"
    else:
        reason = "下跌背驰"

    return ZhongShuResult(
        ok, reason, last_low, prev_low, last_high, prev_high, zss,
        area_last, area_prev, price_ll, weaker,
    )
