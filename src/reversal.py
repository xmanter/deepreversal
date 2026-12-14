"""底部背离反转策略：结构识别 + MACD 背离 + 分型确认。

策略链条（日线）：

1. 用 ATR 自适应 zigzag 识别最近一年的摆动高点/低点；
2. 找到一个「最近的局部高点」H0：H0 之后到最新低点，摆动高点依次降低、
   摆动低点依次降低（下降趋势）；
3. 从 H0 开始看 MACD：每个摆动低点取前后 ±2 天的 HIST(DIF-DEA) 最小值，
   价格创新低（LL）而 HIST 不创新低，记为一次底背离；
4. 最新低点出现底分型（缠论包含处理后）；
5. 收盘价收回该低点之前、下跌趋势中的上一个顶分型的高点，且当前仍站在其上，
   视为回调结束，输出候选。

所有判断只依赖 OHLC，不引入未来数据：分型要右侧 K 线确认，zigzag 要反向
幅度达到阈值才确认，信号只使用最后一根已收盘 K 线。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .structure import Fractal, merge_inclusions, find_fractals

__all__ = [
    "ReversalConfig",
    "Pivot",
    "TrendInfo",
    "Divergence",
    "Signal",
    "add_indicators",
    "atr_zigzag",
    "find_macd_troughs",
    "find_divergences_macd",
    "find_downtrend",
    "evaluate",
    "scan_frame",
]


@dataclass(frozen=True)
class ReversalConfig:
    # 数据窗口
    lookback_days: int = 250          # 最近一年交易日
    recent_days: int = 60             # 最新低点必须落在最近 N 个交易日内
    min_bars: int = 260               # 少于此数量不分析（新股/长期停牌）

    # ATR zigzag
    zigzag_atr: float = 1.8           # 反向幅度 >= 1.8 * ATR
    zigzag_min_pct: float = 0.035     # 且 >= 3.5%（低波动股票兜底）
    atr_period: int = 14

    # 下跌结构
    min_lower_highs: int = 2          # H0 之后至少几个更低的高点
    min_lower_lows: int = 2           # H0 之后至少几个更低的低点
    swing_step_atr: float = 0.2       # 相邻摆动点至少下移 0.2 ATR
    swing_step_pct: float = 0.002     # 且至少 0.2%
    min_drawdown: float = 0.08        # H0 到最新低点至少回撤 8%
    min_bars_from_high: int = 20      # H0 到最新低点至少间隔 20 根

    # MACD 背离
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    macd_log_price: bool = False     # True: 用 log(close) 算 MACD，而不是 close
    macd_half_window: int = 2         # 摆动低点前后 ±2 天取 HIST 最小值
    min_divergences: int = 2          # 连续背离次数下限：至少两次背离
    min_divergence_hist: float = 0.0  # HIST 抬升的最小绝对值，0=严格大于

    # 背离取点方式：
    #   swing       —— 只在 ATR zigzag 摆动低点上比较（旧口径）
    #   macd_hybrid —— 最后一段用 zigzag 低点，之前各段直接在 MACD 柱上找低点
    divergence_mode: str = "swing"
    macd_trough_half: int = 3         # MACD 柱局部低点的左右窗口
    macd_trough_price_half: int = 2   # 取该低点前后 ±2 天的最低价作为对应价格
    macd_trough_neg_only: bool = True # 只认 0 轴下方的柱低点
    macd_trough_tol: float = 0.10     # 允许“柱低点基本持平”的相对容差
    macd_last_rise_min: float = 0.15  # 最后一段必须真实抬高：HIST 改善 >= 前值绝对值的这个比例
    min_chain_drawdown: float = 0.05  # 整条背离链（首个低点 → 最后低点）至少要跌这么多
    min_total_drawdown: float = 0.20  # 放宽结构时，区间最高点 → 最新低点至少要跌这么多
    zhongshu_weaker_tol: float = 0.0      # 背驰力度至少弱多少，0=只要小于前一笔
    zhongshu_max_lows: int = 8            # 回溯最近多少个摆动低点找背驰低点
    zhongshu_filter: bool = False         # 额外要求：中枢 + MACD 面积力度背驰
    macd_min_gap: int = 3             # 相邻柱低点的最小间隔

    # 底分型
    bottom_fractal_window: int = 6    # 低点之后多少根内出现底分型
    bottom_fractal_tol_atr: float = 0.6  # 分型低点允许比 zigzag 低点高多少 ATR

    # 上一个顶分型 / 收回
    top_min_prom_atr: float = 0.5     # 顶分型必须比底部高 0.5 ATR
    top_min_prom_pct: float = 0.02    # 且至少高 2%
    max_signal_age: int = 10          # 收回后最多几天内仍算有效
    max_days_low_to_reclaim: int = 30  # 低点到首次收回最多隔多少交易日
    require_first_reclaim: bool = True  # 底分型后第一次收回才算（避免二次收回）

    # 其他过滤
    min_price: float = 1.0
    min_amount: float = 0.0           # 最新成交额下限（元），0=不过滤
    exclude_st: bool = True


@dataclass(frozen=True)
class Pivot:
    kind: str                 # "H" / "L"
    idx: int                  # 原始 K 线下标
    price: float
    confirm_idx: Optional[int]  # 反向确认的 K 线下标；未确认为 None
    atr: float

    @property
    def confirmed(self) -> bool:
        return self.confirm_idx is not None


@dataclass
class TrendInfo:
    h0: Pivot
    highs: List[Pivot]
    lows: List[Pivot]
    last_low: Pivot
    drawdown: float


@dataclass
class MacdLow:
    """MACD 柱的一个局部低点，以及它对应的价格低点。"""
    idx: int              # HIST 柱低点下标
    hist: float
    dif: float
    price: float          # 附近 K 线的最低价
    price_idx: int        # 该最低价所在下标


@dataclass
class Divergence:
    low: Pivot
    prev_low: Pivot
    hist: float
    hist_idx: int
    dif: float
    prev_hist: float
    prev_hist_idx: int
    prev_dif: float
    is_divergence: bool
    price_ll: bool


@dataclass
class Signal:
    code: str
    name: str
    date: pd.Timestamp
    close: float
    pct_chg: float
    amount: float

    h0_date: pd.Timestamp
    h0_price: float
    drawdown: float
    swing_highs: int
    swing_lows: int

    low_date: pd.Timestamp
    low_price: float
    low_age: int

    hist: float
    hist_date: pd.Timestamp
    dif: float
    prev_hist: float
    prev_hist_date: pd.Timestamp
    divergence_count: int

    bottom_date: pd.Timestamp
    bottom_confirm_date: pd.Timestamp
    top_date: pd.Timestamp
    top_price: float
    reclaim_date: pd.Timestamp
    reclaim_age: int
    low_to_reclaim: int
    rebound_from_low: float
    stop_price: float
    divergences: List[Divergence] = field(default_factory=list)

# ------------------------------------------------------------------ 指标


def add_indicators(frame: pd.DataFrame, cfg: ReversalConfig | None = None) -> pd.DataFrame:
    """补 MACD(12,26,9)、ATR、HIST。HIST 按用户口径 = DIF - DEA。"""
    cfg = cfg or ReversalConfig()
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    close = data["close"].astype(float)
    # MACD 可以用 close，也可以用 log(close)。后者把“同百分比涨跌”变成可加的
    # 价格变化，避免高价股/低价股因绝对价位不同导致 MACD 尺度差异。
    macd_price = close
    if cfg.macd_log_price:
        macd_price = np.log(close.where(close > 0))
    ema_fast = macd_price.ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_slow = macd_price.ewm(span=cfg.macd_slow, adjust=False).mean()
    data["dif"] = ema_fast - ema_slow
    data["dea"] = data["dif"].ewm(span=cfg.macd_signal, adjust=False).mean()
    data["hist"] = data["dif"] - data["dea"]

    high = data["high"].astype(float)
    low = data["low"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    data["tr"] = tr
    data["atr"] = tr.ewm(alpha=1.0 / cfg.atr_period, adjust=False).mean()
    return data


# ------------------------------------------------------------------ zigzag


def _step(atr_value: float, price: float, cfg: ReversalConfig) -> float:
    atr_value = float(atr_value) if np.isfinite(atr_value) else 0.0
    return max(cfg.zigzag_atr * atr_value, cfg.zigzag_min_pct * price)


def atr_zigzag(frame: pd.DataFrame, cfg: ReversalConfig | None = None) -> List[Pivot]:
    """ATR 自适应 zigzag。

    确认规则：上涨段从最高点回落 ``max(k*ATR, min_pct*price)`` 才确认一个
    摆动高点；下跌段从最低点反弹同样幅度才确认一个摆动低点。
    阈值取极值那根 K 线的 ATR，避免波动放大后阈值漂移。
    最后一根未确认的极值也返回（``confirm_idx=None``），供背离判断使用。
    """
    cfg = cfg or ReversalConfig()
    n = len(frame)
    if n < 30:
        return []

    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    close = frame["close"].to_numpy(dtype=float)
    atr = frame["atr"].to_numpy(dtype=float)

    start = max(0, n - cfg.lookback_days)
    # 预留 5 根给窗口左侧的上下文，避免 H0 落在窗口第一根
    trend = 1
    hi_idx = lo_idx = start
    hi = high[start]
    lo = low[start]
    pivots: List[Pivot] = []

    for i in range(start + 1, n):
        if trend == 1:
            if high[i] >= hi:
                hi = high[i]
                hi_idx = i
            thr = _step(atr[hi_idx], hi, cfg)
            # 至少隔一根才确认，保证摆动高点右侧有 K 线
            if i > hi_idx and low[i] <= hi - thr:
                pivots.append(Pivot("H", hi_idx, hi, i, float(atr[hi_idx])))
                trend = -1
                seg = low[hi_idx:i + 1]
                lo_idx = hi_idx + int(np.argmin(seg))
                lo = low[lo_idx]
        else:
            if low[i] <= lo:
                lo = low[i]
                lo_idx = i
            thr = _step(atr[lo_idx], lo, cfg)
            if i > lo_idx and high[i] >= lo + thr:
                pivots.append(Pivot("L", lo_idx, lo, i, float(atr[lo_idx])))
                trend = 1
                seg = high[lo_idx:i + 1]
                hi_idx = lo_idx + int(np.argmax(seg))
                hi = high[hi_idx]

    # 当前未确认的极值
    if trend == -1:
        pivots.append(Pivot("L", lo_idx, lo, None, float(atr[lo_idx])))
    else:
        pivots.append(Pivot("H", hi_idx, hi, None, float(atr[hi_idx])))

    return _clean_pivots(pivots)


def _clean_pivots(pivots: Sequence[Pivot]) -> List[Pivot]:
    """按时间排序，合并同向连续极值（保留更极端的一个）。"""
    ordered = sorted(pivots, key=lambda p: p.idx)
    out: List[Pivot] = []
    for pivot in ordered:
        if out and out[-1].kind == pivot.kind:
            prev = out[-1]
            if pivot.kind == "H":
                keep = pivot if pivot.price >= prev.price else prev
            else:
                keep = pivot if pivot.price <= prev.price else prev
            out[-1] = keep
        else:
            out.append(pivot)
    return out


# ------------------------------------------------------------------ 趋势


def _lower_step(prev: Pivot, cur: Pivot, frame: pd.DataFrame, cfg: ReversalConfig) -> float:
    atr_value = float(frame["atr"].iloc[cur.idx])
    return max(cfg.swing_step_atr * atr_value, cfg.swing_step_pct * prev.price)


def find_downtrend(
    frame: pd.DataFrame,
    pivots: Sequence[Pivot],
    cfg: ReversalConfig | None = None,
    relaxed: bool = False,
) -> Tuple[Optional[TrendInfo], str]:
    """找最近的局部高点 H0，并验证 H0 之后到最新低点的 H/L 依次下移。

    ``relaxed=True`` 时不再要求 zigzag 高点/低点严格依次下移，只要求
    H0 到最低点有足够回撤、最低点足够新且未被跌破。用于 macd_hybrid 口径：
    下跌结构由 MACD 柱的低点序列自己证明，避免中继反弹的假 swing low 把结构打断。
    """
    cfg = cfg or ReversalConfig()
    n = len(frame)
    if n < cfg.min_bars:
        return None, "K线不足"
    if relaxed:
        return _find_downtrend_relaxed(frame, pivots, cfg)

    # 只看最近一年；H0 至少要比最新低点早 min_bars_from_high 根
    recent_start = max(0, n - cfg.lookback_days)
    candidates = [
        p for p in pivots
        if p.kind == "H" and p.idx >= recent_start and p.idx <= n - 1 - cfg.min_bars_from_high
    ]

    last_reason = "没有满足条件的局部高点"
    for h0 in reversed(candidates):
        post = [p for p in pivots if p.idx > h0.idx]
        if not post:
            continue

        # 从 H0 往后逐段验证：高点、低点都必须依次下移。
        # 一旦出现更高的高点或更高的低点，说明下跌结构结束（可能已反转），
        # 就以结束前的最后一个低点作为「背离低点」。
        seq: List[Pivot] = []
        prev_h = h0
        prev_l: Optional[Pivot] = None
        for pivot in post:
            if pivot.kind == "H":
                step = _lower_step(prev_h, pivot, frame, cfg)
                if pivot.price > prev_h.price - step:
                    break
                prev_h = pivot
            else:
                if prev_l is None:
                    if pivot.price >= h0.price:
                        break
                else:
                    step = _lower_step(prev_l, pivot, frame, cfg)
                    if pivot.price > prev_l.price - step:
                        break
                prev_l = pivot
            seq.append(pivot)

        lows = [p for p in seq if p.kind == "L"]
        highs = [p for p in seq if p.kind == "H"]
        if len(lows) < max(2, cfg.min_lower_lows):
            last_reason = "H0 之后没有足够的更低低点"
            continue
        if len(highs) < cfg.min_lower_highs:
            last_reason = "H0 之后没有足够的更低高点"
            continue

        last_low = lows[-1]
        if n - 1 - last_low.idx > cfg.recent_days:
            last_reason = f"最新低点不在最近{cfg.recent_days}个交易日内"
            continue
        if last_low.idx - h0.idx < cfg.min_bars_from_high:
            continue

        # 最新低点必须是这段下跌的最低点，且之后没被跌破
        if last_low.price > min(p.price for p in lows) + 1e-9:
            last_reason = "最新低点不是最低点"
            continue
        future_low = float(frame["low"].iloc[last_low.idx:].min())
        if future_low < last_low.price * 0.999:
            last_reason = "最新低点之后又创新低"
            continue

        drawdown = (h0.price - last_low.price) / h0.price if h0.price > 0 else 0.0
        if drawdown < cfg.min_drawdown:
            last_reason = f"回撤不足 {cfg.min_drawdown:.0%}"
            continue

        # 现价不能已经跌破最新低点（跌破则底部失败）
        if float(frame["close"].iloc[-1]) < last_low.price:
            last_reason = "现价跌破最新低点"
            continue

        return TrendInfo(
            h0=h0, highs=highs, lows=lows, last_low=last_low, drawdown=drawdown
        ), ""

    return None, last_reason


def _find_downtrend_relaxed(
    frame: pd.DataFrame,
    pivots: Sequence[Pivot],
    cfg: ReversalConfig,
) -> Tuple[Optional[TrendInfo], str]:
    n = len(frame)
    recent_start = max(0, n - cfg.lookback_days)
    closes = frame["close"].to_numpy(dtype=float)
    low_arr = frame["low"].to_numpy(dtype=float)

    candidates = [
        p for p in pivots
        if p.kind == "H" and p.idx >= recent_start and p.idx <= n - 1 - cfg.min_bars_from_high
    ]
    last_reason = "没有满足条件的局部高点"
    for h0 in reversed(candidates):
        lows = [p for p in pivots if p.kind == "L" and p.idx > h0.idx]
        if not lows:
            last_reason = "H0 之后没有摆动低点"
            continue
        last_low = min(lows, key=lambda p: p.price)
        if n - 1 - last_low.idx > cfg.recent_days:
            last_reason = f"最新低点不在最近{cfg.recent_days}个交易日内"
            continue
        if last_low.idx - h0.idx < cfg.min_bars_from_high:
            continue
        if float(low_arr[last_low.idx:].min()) < last_low.price * 0.999:
            last_reason = "最新低点之后又创新低"
            continue
        drawdown = (h0.price - last_low.price) / h0.price if h0.price > 0 else 0.0
        if drawdown < cfg.min_drawdown:
            last_reason = f"回撤不足 {cfg.min_drawdown:.0%}"
            continue
        # 只在真正的熊市结构里找底背离：区间最高点必须已经跌够，
        # 否则上涨趋势中的一次浅回调也会被当成底部。
        peak = float(frame["high"].to_numpy(dtype=float)[recent_start:].max())
        total = (peak - last_low.price) / peak if peak > 0 else 0.0
        if total < cfg.min_total_drawdown:
            last_reason = f"区间总跌幅不足 {cfg.min_total_drawdown:.0%}"
            continue
        if float(closes[-1]) < last_low.price:
            last_reason = "现价跌破最新低点"
            continue
        highs = [h0] + [
            p for p in pivots if p.kind == "H" and h0.idx < p.idx <= last_low.idx
        ]
        lows_used = [p for p in lows if p.idx <= last_low.idx]
        return TrendInfo(
            h0=h0, highs=highs, lows=lows_used,
            last_low=last_low, drawdown=drawdown,
        ), ""
    return None, last_reason


# ------------------------------------------------------------------ 背离


def _macd_extreme(
    frame: pd.DataFrame, idx: int, half: int
) -> Tuple[float, int, float]:
    n = len(frame)
    lo = max(0, idx - half)
    hi = min(n - 1, idx + half)
    seg = frame["hist"].to_numpy(dtype=float)[lo:hi + 1]
    if seg.size == 0 or not np.isfinite(seg).any():
        return np.nan, idx, np.nan
    k = int(np.nanargmin(seg))
    j = lo + k
    return float(frame["hist"].iloc[j]), j, float(frame["dif"].iloc[j])


def find_divergences(
    frame: pd.DataFrame,
    trend: TrendInfo,
    cfg: ReversalConfig | None = None,
) -> Tuple[List[Divergence], int]:
    """逐对比较相邻摆动低点：价格 LL 且 HIST 低点抬高。"""
    cfg = cfg or ReversalConfig()
    lows = list(trend.lows)
    if len(lows) < 2:
        return [], 0

    pairs: List[Divergence] = []
    for prev, cur in zip(lows[:-1], lows[1:]):
        hist, hist_idx, dif = _macd_extreme(frame, cur.idx, cfg.macd_half_window)
        prev_hist, prev_hist_idx, prev_dif = _macd_extreme(
            frame, prev.idx, cfg.macd_half_window
        )
        price_ll = cur.price < prev.price
        hist_higher = (
            np.isfinite(hist) and np.isfinite(prev_hist)
            and hist > prev_hist + cfg.min_divergence_hist
        )
        pairs.append(
            Divergence(
                low=cur, prev_low=prev,
                hist=hist, hist_idx=hist_idx, dif=dif,
                prev_hist=prev_hist, prev_hist_idx=prev_hist_idx, prev_dif=prev_dif,
                is_divergence=bool(price_ll and hist_higher),
                price_ll=bool(price_ll),
            )
        )

    # 从最新一次往前数连续背离
    count = 0
    for pair in reversed(pairs):
        if pair.is_divergence:
            count += 1
        else:
            break
    return pairs, count


def find_macd_troughs(
    frame: pd.DataFrame,
    cfg: ReversalConfig | None = None,
) -> List[MacdLow]:
    """找出 MACD 柱（HIST）的局部低点。

    只在 0 轴下方找：0 轴上方的浅回踩不是“动能低点”，把它算进来会让
    背离计数虚高。相邻很近的候选合并，保留更低的那一个。
    """
    cfg = cfg or ReversalConfig()
    hist = frame["hist"].to_numpy(dtype=float)
    dif = frame["dif"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    n = len(hist)
    half = max(1, cfg.macd_trough_half)
    price_half = max(1, cfg.macd_trough_price_half)

    candidates: List[int] = []
    for j in range(half, n - half):
        seg = hist[j - half:j + half + 1]
        if not np.isfinite(seg).all():
            continue
        if hist[j] > seg.min() + 1e-12:
            continue
        if cfg.macd_trough_neg_only and hist[j] >= 0:
            continue
        candidates.append(j)

    merged: List[int] = []
    for j in candidates:
        if merged and j - merged[-1] < cfg.macd_min_gap:
            if hist[j] < hist[merged[-1]]:
                merged[-1] = j
            continue
        merged.append(j)

    out: List[MacdLow] = []
    for j in merged:
        lo = max(0, j - price_half)
        hi = min(n - 1, j + price_half)
        window = low[lo:hi + 1]
        if not np.isfinite(window).all() or window.size == 0:
            continue
        k = int(np.argmin(window))
        out.append(
            MacdLow(
                idx=j,
                hist=float(hist[j]),
                dif=float(dif[j]),
                price=float(window[k]),
                price_idx=lo + k,
            )
        )
    return out


def find_divergences_macd(
    frame: pd.DataFrame,
    trend: TrendInfo,
    cfg: ReversalConfig | None = None,
) -> Tuple[List[Divergence], int]:
    """混合口径：最后一段锚定 zigzag 低点，之前的低点直接在 MACD 柱上找。

    从最后一个低点往前回溯：只接受「价格更高、且与当前低点构成背离」的
    MACD 柱低点，不构成背离的低点直接跳过。这样既不会漏掉不是 zigzag
    摆动低点、但 MACD 柱确实创出低点的背离，也不会被中继反弹的假 swing low
    打断整条链。
    """
    cfg = cfg or ReversalConfig()
    last = trend.last_low
    troughs = find_macd_troughs(frame, cfg)
    last_hist, last_hist_idx, last_dif = _macd_extreme(frame, last.idx, cfg.macd_half_window)

    def hist_rises(prev_hist: float, cur_hist: float, strict: bool) -> bool:
        if strict:
            return cur_hist > prev_hist + cfg.macd_last_rise_min * abs(prev_hist)
        return cur_hist > prev_hist - cfg.macd_trough_tol * abs(prev_hist)

    chain: List[MacdLow] = []
    cur_price, cur_hist, cur_idx = last.price, last_hist, last.idx
    for t in reversed(troughs):
        if t.idx >= cur_idx - cfg.macd_min_gap:
            continue
        if t.idx <= trend.h0.idx:
            continue
        if len(frame) - 1 - t.idx > cfg.lookback_days:
            continue
        if t.price <= cur_price * 1.001:
            continue
        strict = not chain  # 第一条（最后一对）必须真实抬高
        if not hist_rises(t.hist, cur_hist, strict):
            continue
        chain.append(t)
        cur_price, cur_hist, cur_idx = t.price, t.hist, t.idx
        if len(chain) >= 6:
            break

    if not chain:
        return [], 0
    span = (chain[-1].price - last.price) / chain[-1].price if chain[-1].price > 0 else 0.0
    if span < cfg.min_chain_drawdown:
        return [], 0

    ordered = list(reversed(chain))
    pairs: List[Divergence] = []
    for prev, cur in zip(ordered[:-1], ordered[1:]):
        pairs.append(Divergence(
            low=Pivot("L", cur.price_idx, cur.price, None, 0.0),
            prev_low=Pivot("L", prev.price_idx, prev.price, None, 0.0),
            hist=cur.hist, hist_idx=cur.idx, dif=cur.dif,
            prev_hist=prev.hist, prev_hist_idx=prev.idx, prev_dif=prev.dif,
            is_divergence=True, price_ll=True,
        ))
    tail = ordered[-1]
    pairs.append(Divergence(
        low=last,
        prev_low=Pivot("L", tail.price_idx, tail.price, None, 0.0),
        hist=float(last_hist), hist_idx=int(last_hist_idx), dif=float(last_dif),
        prev_hist=tail.hist, prev_hist_idx=tail.idx, prev_dif=tail.dif,
        is_divergence=True, price_ll=True,
    ))

    count = 0
    for pair in reversed(pairs):
        if pair.is_divergence:
            count += 1
        else:
            break
    return pairs, count


# ------------------------------------------------------------------ 分型


def _confirm_index(merged, merged_idx: int) -> Optional[int]:
    """分型右侧合并 K 线结束的原始下标（即分型被确认的那根）。"""
    if merged_idx + 1 >= len(merged):
        return None
    return int(merged[merged_idx + 1].end)


def find_bottom_fractal(
    frame: pd.DataFrame,
    low: Pivot,
    cfg: ReversalConfig | None = None,
    merged=None,
    bottoms: Optional[Sequence[Fractal]] = None,
) -> Tuple[Optional[Fractal], Optional[int], str]:
    cfg = cfg or ReversalConfig()
    n = len(frame)
    if merged is None:
        merged = merge_inclusions(
            frame["high"].to_numpy(dtype=float), frame["low"].to_numpy(dtype=float)
        )
    if bottoms is None:
        _, bottoms = find_fractals(merged)
    atr_low = float(frame["atr"].iloc[low.idx])
    tol = max(cfg.bottom_fractal_tol_atr * atr_low, 0.005 * low.price)

    candidates = []
    for bottom in bottoms:
        if not (low.idx - 2 <= bottom.index <= low.idx + cfg.bottom_fractal_window):
            continue
        if bottom.price > low.price + tol:
            continue
        confirm = _confirm_index(merged, bottom.merged_index)
        if confirm is None or confirm < low.idx or confirm > n - 1:
            continue
        candidates.append((bottom, confirm))

    if not candidates:
        return None, None, "最新低点后没有确认的底分型"

    # 优先离低点最近、且低点最接近的
    bottom, confirm = min(
        candidates,
        key=lambda item: (abs(item[0].index - low.idx), item[0].price),
    )
    return bottom, confirm, ""


def find_prev_top(
    frame: pd.DataFrame,
    trend: TrendInfo,
    bottom: Fractal,
    cfg: ReversalConfig | None = None,
) -> Tuple[Optional[Pivot], str]:
    """找背离低点之前、H0 之后的最后一个 zigzag 摆动高点。

    注意：不能用「底部之前最近的三根 K 线顶分型」。下跌末端经常出现一个
    很小的反弹高点（例如 003041 在 2026-11-19 的 32.50），它只是最后一段
    下跌里的中继，不是上一段下跌的顶。这里取 ``trend.highs`` 中位于背离
    低点之前的最后一个 H（003041 对应 2026-11-12 的 34.98），用它作为收回线。
    """
    cfg = cfg or ReversalConfig()
    before = [high for high in trend.highs if high.idx < trend.last_low.idx]
    if not before:
        return None, "下跌段没有可用的摆动高点"

    swing = before[-1]
    atr_bottom = float(frame["atr"].iloc[bottom.index])
    prom = max(
        cfg.top_min_prom_atr * atr_bottom,
        cfg.top_min_prom_pct * bottom.price,
    )
    if swing.price < bottom.price + prom:
        return None, "最后一个摆动高点离底部太近"
    if swing.price > trend.h0.price:
        return None, "摆动高点高于 H0"

    return swing, ""


# ------------------------------------------------------------------ 信号


def evaluate(
    frame: pd.DataFrame,
    cfg: ReversalConfig | None = None,
    code: str = "",
    name: str = "",
) -> Tuple[Optional[Signal], Dict[str, object]]:
    """对单只股票做完整判断。返回 ``(signal, diagnostics)``。"""
    cfg = cfg or ReversalConfig()
    diag: Dict[str, object] = {"code": code, "name": name, "stage": "init", "reason": ""}

    if frame is None or len(frame) < cfg.min_bars:
        diag.update(stage="bars", reason=f"K线不足 {cfg.min_bars}")
        return None, diag
    if not np.isfinite(frame[["open", "high", "low", "close"]].to_numpy()).all():
        diag.update(stage="data", reason="OHLC 含空值")
        return None, diag
    if float(frame["close"].iloc[-1]) < cfg.min_price:
        diag.update(stage="price", reason="股价过低")
        return None, diag
    if cfg.min_amount and float(frame["amount"].iloc[-1]) < cfg.min_amount:
        diag.update(stage="amount", reason="成交额不足")
        return None, diag

    data = add_indicators(frame, cfg)
    last = data.iloc[-1]
    diag.update(
        date=last["date"], close=float(last["close"]),
        pct_chg=float(last["pct_chg"]) if "pct_chg" in data.columns else np.nan,
        amount=float(last["amount"]) if "amount" in data.columns else np.nan,
        n_bars=len(data),
    )

    merged = merge_inclusions(
        data["high"].to_numpy(dtype=float), data["low"].to_numpy(dtype=float)
    )
    _, bottoms = find_fractals(merged)

    pivots = atr_zigzag(data, cfg)
    diag["pivots"] = pivots
    hybrid = cfg.divergence_mode == "macd_hybrid"

    # 主判定：严格下跌结构 + swing 低点背离
    trend, reason = find_downtrend(data, pivots, cfg)
    pairs: List[Divergence] = []
    count = 0
    if trend is not None:
        pairs, count = find_divergences(data, trend, cfg)

    # 混合判定：放宽结构 + 直接在 MACD 柱上找低点。
    # 只在主判定不成立时启用，两条判定取并集，保证不会比旧口径更少。
    if hybrid and count < cfg.min_divergences:
        trend2, reason2 = find_downtrend(data, pivots, cfg, relaxed=True)
        if trend2 is not None:
            pairs2, count2 = find_divergences_macd(data, trend2, cfg)
            if count2 > count:
                trend, pairs, count, reason = trend2, pairs2, count2, ""

    if trend is None:
        diag.update(stage="trend", reason=reason)
        return None, diag

    diag.update(
        stage="trend_ok",
        h0_date=data["date"].iloc[trend.h0.idx],
        h0_price=trend.h0.price,
        drawdown=trend.drawdown,
        swing_highs=len(trend.highs),
        swing_lows=len(trend.lows),
        low_date=data["date"].iloc[trend.last_low.idx],
        low_price=trend.last_low.price,
        low_idx=trend.last_low.idx,
        low_age=len(data) - 1 - trend.last_low.idx,
        divergence_mode=cfg.divergence_mode,
    )
    diag.update(divergences=pairs, divergence_count=count)
    if not pairs or not pairs[-1].price_ll:
        diag.update(stage="ll", reason="最新低点没有创新低")
        return None, diag
    if count < cfg.min_divergences:
        diag.update(stage="divergence", reason=f"连续底背离次数不足（{count}）")
        return None, diag

    if cfg.zhongshu_filter:
        from .zhongshu import zhongshu_bottom_divergence
        cr = zhongshu_bottom_divergence(data, pivots, cfg)
        diag.update(
            zhongshu_ok=cr.ok, zhongshu_reason=cr.reason,
            zhongshu_count=len(cr.zhongshus or []),
            zhongshu_area_last=cr.area_last, zhongshu_area_prev=cr.area_prev,
        )
        if not cr.ok:
            diag.update(stage="chan", reason=cr.reason)
            return None, diag

    bottom, confirm, reason = find_bottom_fractal(
        data, trend.last_low, cfg, merged=merged, bottoms=bottoms
    )
    if bottom is None or confirm is None:
        diag.update(stage="fractal", reason=reason)
        return None, diag
    diag.update(
        stage="fractal_ok",
        bottom_date=data["date"].iloc[bottom.index],
        bottom_confirm_date=data["date"].iloc[confirm],
    )

    # 底分型确认后不能跌破底分型低点
    if float(data["low"].iloc[confirm:].min()) < bottom.price * 0.999:
        diag.update(stage="fractal_break", reason="底分型确认后又跌破")
        return None, diag

    top, reason = find_prev_top(data, trend, bottom, cfg)
    if top is None:
        diag.update(stage="top", reason=reason)
        return None, diag
    diag.update(
        stage="top_ok",
        top_date=data["date"].iloc[top.idx],
        top_price=top.price,
    )

    closes = data["close"].to_numpy(dtype=float)
    above = closes > top.price

    # 底分型确认后第一次收盘站上顶分型的位置。即使当前又跌回顶分型下方，
    # 也要保留这个日期，观察池需要知道“已经收回过”。
    first_reclaim = None
    for j in range(confirm, len(closes)):
        if above[j]:
            first_reclaim = j
            break

    diag.update(
        bottom_idx=bottom.index,
        bottom_confirm_idx=confirm,
        top_idx=top.idx,
        last_low_idx=trend.last_low.idx,
        distance_to_top=(top.price - float(last["close"])) / float(last["close"]),
    )

    if first_reclaim is None:
        diag.update(
            stage="reclaim_pending",
            reason=f"底分型已确认，尚未收回顶分型 {top.price:.2f}",
            reclaim_date=None,
            reclaim_idx=None,
            reclaim_age=None,
            low_to_reclaim=None,
        )
        return None, diag

    reclaim_date = data["date"].iloc[first_reclaim]
    age = len(closes) - 1 - first_reclaim
    low_to_reclaim = first_reclaim - trend.last_low.idx
    diag.update(
        reclaim_date=reclaim_date,
        reclaim_idx=first_reclaim,
        reclaim_age=age,
        low_to_reclaim=low_to_reclaim,
    )

    if not above[-1]:
        diag.update(
            stage="reclaim",
            reason=f"收回后跌回顶分型 {top.price:.2f} 下方",
        )
        return None, diag

    # 当前连续站上顶分型的第一根
    run_start = len(closes) - 1
    while run_start > 0 and above[run_start - 1]:
        run_start -= 1
    if cfg.require_first_reclaim and run_start != first_reclaim:
        diag.update(
            stage="reclaim",
            reason=f"底分型后已于 {reclaim_date:%m-%d} 收回过，当前是再次收回",
        )
        return None, diag

    if age > cfg.max_signal_age:
        diag.update(stage="reclaim_age", reason=f"收回已 {age} 天，信号偏旧")
        return None, diag

    if low_to_reclaim > cfg.max_days_low_to_reclaim:
        diag.update(
            stage="reclaim_age",
            reason=f"低点到收回隔了 {low_to_reclaim} 个交易日，底部已偏旧",
        )
        return None, diag

    latest_pair = pairs[-1]
    signal = Signal(
        code=code,
        name=name,
        date=last["date"],
        close=float(last["close"]),
        pct_chg=float(last.get("pct_chg", np.nan)),
        amount=float(last.get("amount", np.nan)),
        h0_date=data["date"].iloc[trend.h0.idx],
        h0_price=trend.h0.price,
        drawdown=trend.drawdown,
        swing_highs=len(trend.highs),
        swing_lows=len(trend.lows),
        low_date=data["date"].iloc[trend.last_low.idx],
        low_price=trend.last_low.price,
        low_age=len(data) - 1 - trend.last_low.idx,
        hist=latest_pair.hist,
        hist_date=data["date"].iloc[latest_pair.hist_idx],
        dif=latest_pair.dif,
        prev_hist=latest_pair.prev_hist,
        prev_hist_date=data["date"].iloc[latest_pair.prev_hist_idx],
        divergence_count=count,
        divergences=pairs,
        bottom_date=data["date"].iloc[bottom.index],
        bottom_confirm_date=data["date"].iloc[confirm],
        top_date=data["date"].iloc[top.idx],
        top_price=top.price,
        reclaim_date=data["date"].iloc[first_reclaim],
        reclaim_age=age,
        low_to_reclaim=low_to_reclaim,
        rebound_from_low=(float(last["close"]) - trend.last_low.price) / trend.last_low.price,
        stop_price=trend.last_low.price,
    )
    diag.update(stage="pass", reason="", signal=signal)
    return signal, diag


def scan_frame(
    frame: pd.DataFrame,
    cfg: ReversalConfig | None = None,
    code: str = "",
    name: str = "",
) -> Tuple[Optional[Signal], Dict[str, object]]:
    return evaluate(frame, cfg, code=code, name=name)
