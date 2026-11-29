"""候选股走势图（Pillow 直接画 PNG，不依赖 matplotlib）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .reversal import Pivot, ReversalConfig, Signal, add_indicators

__all__ = ["render_chart", "FONT_PATH"]

FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
_FALLBACK = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"

UP = (198, 40, 40)
DOWN = (0, 138, 82)
GRID = (226, 230, 235)
TEXT = (40, 44, 52)
MUTED = (120, 126, 136)
BLUE = (38, 92, 180)
ORANGE = (220, 130, 20)
PURPLE = (135, 70, 170)


def _font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:  # noqa: BLE001
        return ImageFont.truetype(_FALLBACK, size)


def _dashed(draw, xy, fill, dash=6, gap=4, width=1):
    x1, y1, x2, y2 = xy
    if y1 == y2:
        x = x1
        while x < x2:
            draw.line([(x, y1), (min(x + dash, x2), y2)], fill=fill, width=width)
            x += dash + gap
    else:
        y = y1
        while y < y2:
            draw.line([(x1, y), (x2, min(y + dash, y2))], fill=fill, width=width)
            y += dash + gap


def _fmt(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) >= 100:
        return f"{value:.1f}"
    return f"{value:.2f}"


def render_chart(
    frame: pd.DataFrame,
    signal: Signal,
    cfg: ReversalConfig | None = None,
    path: str | Path = "chart.png",
    pivots: Optional[Sequence[Pivot]] = None,
    bars: int = 170,
) -> Path:
    cfg = cfg or ReversalConfig()
    data = add_indicators(frame, cfg)
    n = len(data)
    dates = pd.to_datetime(data["date"])
    h0_idx = int(dates[dates == signal.h0_date].index[0])
    start = max(0, min(h0_idx - 10, n - bars))
    seg = data.iloc[start:].reset_index(drop=True)
    m = len(seg)

    width, height = 1500, 900
    left, right = 64, width - 112
    price_top, price_bottom = 122, 560
    macd_top, macd_bottom = 640, 850

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    f_title = _font(27)
    f_sub = _font(16)
    f_small = _font(13)
    f_tiny = _font(11)

    draw.text((40, 22), f"{signal.code}  {signal.name}", font=f_title, fill=TEXT)
    draw.text(
        (40, 62),
        f"H0 {signal.h0_date:%Y-%m-%d} {signal.h0_price:.2f}  →  低点 "
        f"{signal.low_date:%Y-%m-%d} {signal.low_price:.2f}  (回撤 {signal.drawdown:.1%})",
        font=f_sub, fill=MUTED,
    )
    draw.text(
        (40, 86),
        f"连续背离 {signal.divergence_count} 次   "
        f"顶分型 {signal.top_date:%m-%d} {signal.top_price:.2f}   "
        f"收回 {signal.reclaim_date:%m-%d}",
        font=f_sub, fill=MUTED,
    )
    draw.text(
        (width - 40, 26),
        f"{signal.date:%Y-%m-%d}",
        font=f_title, fill=TEXT, anchor="ra",
    )
    draw.text(
        (width - 40, 62),
        f"收盘 {signal.close:.2f}   {signal.pct_chg:+.2f}%   "
        f"低点反弹 {signal.rebound_from_low:.1%}",
        font=f_sub, fill=UP if signal.pct_chg >= 0 else DOWN, anchor="ra",
    )

    pmin = float(seg["low"].min())
    pmax = float(seg["high"].max())
    pad = (pmax - pmin) * 0.06 or 1.0
    pmin -= pad
    pmax += pad

    def x_at(i: int) -> float:
        return left + (i + 0.5) * (right - left) / m

    def y_price(p: float) -> float:
        return price_top + (pmax - p) / (pmax - pmin) * (price_bottom - price_top)

    # 价格网格
    for k in range(5):
        p = pmin + (pmax - pmin) * k / 4
        y = y_price(p)
        draw.line([(left, y), (right, y)], fill=GRID, width=1)
        draw.text((right + 8, y), _fmt(p), font=f_small, fill=MUTED, anchor="lm")

    # K 线
    step = (right - left) / m
    body = max(1.5, step * 0.62)
    for i, row in seg.iterrows():
        x = x_at(i)
        color = UP if row["close"] >= row["open"] else DOWN
        draw.line([(x, y_price(row["high"])), (x, y_price(row["low"]))], fill=color, width=1)
        y1 = y_price(max(row["open"], row["close"]))
        y2 = y_price(min(row["open"], row["close"]))
        if abs(y2 - y1) < 1:
            y2 = y1 + 1
        draw.rectangle([x - body / 2, y1, x + body / 2, y2], fill=color)

    # H0 / 低点 / 顶分型水平线
    h0_x = x_at(h0_idx - start)
    low_idx = int(dates[dates == signal.low_date].index[0])
    low_x = x_at(low_idx - start)
    top_x = x_at(int(dates[dates == signal.top_date].index[0]) - start)
    claim_x = x_at(int(dates[dates == signal.reclaim_date].index[0]) - start)

    _dashed(draw, (h0_x, y_price(signal.h0_price), right, y_price(signal.h0_price)), ORANGE, 7, 5, 2)
    draw.text((h0_x + 6, y_price(signal.h0_price) - 16), f"H0 {signal.h0_price:.2f}",
              font=f_small, fill=ORANGE)
    _dashed(draw, (low_x, y_price(signal.low_price), right, y_price(signal.low_price)), DOWN, 7, 5, 2)
    draw.text((low_x + 6, y_price(signal.low_price) + 4), f"低 {signal.low_price:.2f}",
              font=f_small, fill=DOWN)
    _dashed(draw, (top_x, y_price(signal.top_price), claim_x, y_price(signal.top_price)), BLUE, 5, 4, 2)
    draw.text((top_x + 6, y_price(signal.top_price) - 16), f"顶 {signal.top_price:.2f}",
              font=f_small, fill=BLUE)

    # 收回位置
    _dashed(draw, (claim_x, price_top, claim_x, price_bottom), PURPLE, 3, 4, 1)
    if claim_x > right - 50:
        draw.text((claim_x - 4, price_top + 2), "收回", font=f_tiny, fill=PURPLE, anchor="ra")
    else:
        draw.text((claim_x + 4, price_top + 2), "收回", font=f_tiny, fill=PURPLE)

    # 摆动点
    if pivots:
        shown = [p for p in pivots if p.idx >= start]
        for p in shown:
            px = x_at(p.idx - start)
            py = y_price(p.price)
            if p.kind == "H":
                draw.polygon([(px, py - 9), (px - 5, py - 18), (px + 5, py - 18)], fill=UP)
                if p.idx != h0_idx and p.idx >= h0_idx:
                    draw.text((px, py - 20), f"H {p.price:.2f}", font=f_tiny,
                              fill=UP, anchor="ms")
            else:
                draw.polygon([(px, py + 9), (px - 5, py + 18), (px + 5, py + 18)], fill=DOWN)
                if p.idx >= h0_idx and p.idx != low_idx:
                    draw.text((px, py + 20), f"L {p.price:.2f}", font=f_tiny,
                              fill=DOWN, anchor="mt")

    # 底分型 / 顶分型标记
    bx = x_at(int(dates[dates == signal.bottom_date].index[0]) - start)
    draw.text((bx, price_bottom - 18), "底分型", font=f_tiny, fill=DOWN, anchor="mt")
    tx = x_at(int(dates[dates == signal.top_date].index[0]) - start)
    draw.text((tx, price_top - 4), "顶分型", font=f_tiny, fill=BLUE, anchor="mb")

    # 日期轴
    label_every = max(1, m // 8)
    for i in range(0, m, label_every):
        draw.text((x_at(i), price_bottom + 8), f"{dates.iloc[start + i]:%m-%d}",
                  font=f_tiny, fill=MUTED, anchor="mt")
    draw.line([(left, price_bottom), (right, price_bottom)], fill=(180, 185, 192), width=1)

    # ---------------- MACD 面板
    draw.text((left, macd_top - 26), "MACD(12,26,9)  HIST = DIF - DEA",
              font=f_small, fill=TEXT)
    hist = seg["hist"].to_numpy(dtype=float)
    dif = seg["dif"].to_numpy(dtype=float)
    dea = seg["dea"].to_numpy(dtype=float)
    allv = [0.0, *hist, *dif, *dea]
    vmin, vmax = min(allv), max(allv)
    vpad = (vmax - vmin) * 0.08 or 1e-6
    vmin -= vpad
    vmax += vpad

    def y_macd(v: float) -> float:
        return macd_top + (vmax - v) / (vmax - vmin) * (macd_bottom - macd_top)

    draw.line([(left, y_macd(0)), (right, y_macd(0))], fill=(160, 165, 175), width=1)
    for k in range(4):
        v = vmin + (vmax - vmin) * k / 3
        y = y_macd(v)
        draw.line([(left, y), (right, y)], fill=GRID, width=1)
        draw.text((right + 8, y), f"{v:.2f}", font=f_tiny, fill=MUTED, anchor="lm")

    for i, v in enumerate(hist):
        x = x_at(i)
        y0 = y_macd(0)
        y1 = y_macd(v)
        color = UP if v >= 0 else DOWN
        draw.rectangle([x - body / 2, min(y0, y1), x + body / 2, max(y0, y1)], fill=color)

    def polyline(values):
        pts = [(x_at(i), y_macd(v)) for i, v in enumerate(values)]
        draw.line(pts, fill=BLUE, width=2)

    polyline(dif)
    pts = [(x_at(i), y_macd(v)) for i, v in enumerate(dea)]
    draw.line(pts, fill=ORANGE, width=2)

    # 背离低点的 HIST 极值
    for pair in signal.divergences:
        for low, h, color in (
            (pair.prev_low, pair.prev_hist, MUTED),
            (pair.low, pair.hist, PURPLE if pair.is_divergence else MUTED),
        ):
            if low.idx < start:
                continue
            px = x_at(low.idx - start)
            py = y_macd(h)
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color, outline="white")
            draw.text((px, py - 8 if h < 0 else py + 8), f"{h:.2f}",
                      font=f_tiny, fill=color, anchor="ms" if h < 0 else "mt")

    # 图例
    lx, ly = left, macd_bottom + 18
    draw.line([(lx, ly + 6), (lx + 18, ly + 6)], fill=BLUE, width=2)
    draw.text((lx + 22, ly), "DIF", font=f_tiny, fill=MUTED)
    draw.line([(lx + 70, ly + 6), (lx + 88, ly + 6)], fill=ORANGE, width=2)
    draw.text((lx + 92, ly), "DEA", font=f_tiny, fill=MUTED)
    draw.rectangle([lx + 140, ly + 1, lx + 152, ly + 11], fill=UP)
    draw.text((lx + 156, ly), "HIST>0", font=f_tiny, fill=MUTED)
    draw.rectangle([lx + 220, ly + 1, lx + 232, ly + 11], fill=DOWN)
    draw.text((lx + 236, ly), "HIST<0", font=f_tiny, fill=MUTED)
    draw.text((width - 40, macd_bottom + 24),
              "前复权日线 · 仅形态筛选，不构成投资建议",
              font=f_tiny, fill=MUTED, anchor="ra")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
