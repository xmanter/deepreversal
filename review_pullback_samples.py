#!/usr/bin/env python3
"""回踩顶分型买入策略：随机样本复盘图。

从 30 日 / 1:1.5 回测里按出场类型分层抽 3 个盈利、3 个亏损，
为每笔画 K 线 + 成交量 + MACD，并标记信号、成交、止损、止盈、出场。
"""

from __future__ import annotations

import html
import random
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.reversal import ReversalConfig, add_indicators

ROOT = Path(__file__).resolve().parent
TRADES = ROOT / "out" / "pullback_backtest_30_15" / "pullback_trades.csv"
DATA = ROOT / "data" / "reversal_3y" / "daily"
OUT = ROOT / "out" / "pullback_samples"

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FALLBACK = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
UP = (198, 40, 40)
DOWN = (0, 138, 82)
GRID = (32, 39, 52)
TEXT = (231, 233, 239)
MUTED = (138, 147, 166)
GOLD = (240, 185, 11)
BLUE = (91, 140, 255)
GREEN = (46, 189, 133)
RED = (224, 90, 90)
PURPLE = (167, 139, 250)


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except Exception:  # noqa: BLE001
        return ImageFont.truetype(FALLBACK, size)


def _dashed(draw, x1, y1, x2, y2, color, dash=6, gap=4, width=1):
    if y1 == y2:
        x = x1
        while x < x2:
            draw.line([(x, y1), (min(x + dash, x2), y2)], fill=color, width=width)
            x += dash + gap
    else:
        y = y1
        while y < y2:
            draw.line([(x1, y), (x2, min(y + dash, y2))], fill=color, width=width)
            y += dash + gap


def _fmt(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.2f}"
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.2f}"


def _reason_cn(reason: str) -> str:
    return {
        "target": "止盈",
        "target_gap": "跳空止盈",
        "stop": "止损",
        "stop_gap": "跳空止损",
        "time": "时间退出",
    }.get(reason, reason)


def chart(trade: pd.Series, path: Path, idx: int) -> None:
    code = str(trade["code"]).zfill(6)
    frame = pd.read_pickle(DATA / f"{code}.pkl")
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").reset_index(drop=True)
    data = add_indicators(frame, ReversalConfig())
    for w in (5, 10, 20):
        data[f"ma{w}"] = data["close"].rolling(w).mean()

    dates = pd.to_datetime(data["date"])
    def idx_of(value):
        hits = np.flatnonzero(dates.to_numpy() == pd.Timestamp(value))
        return int(hits[0]) if hits.size else None

    sig_idx = idx_of(trade["signal_date"])
    entry_idx = idx_of(trade["entry_date"])
    exit_idx = idx_of(trade["exit_date"])
    if sig_idx is None or entry_idx is None or exit_idx is None:
        return
    start = max(0, sig_idx - 80)
    end = min(len(data) - 1, exit_idx + 30)
    if end - start < 80:
        start = max(0, end - 120)
    seg = data.iloc[start:end + 1].reset_index(drop=True)
    n = len(seg)
    off = start

    width, height = 1500, 900
    left, right = 64, width - 108
    price_top, price_bottom = 122, 552
    vol_top, vol_bottom = 596, 664
    macd_top, macd_bottom = 716, 854
    img = Image.new("RGB", (width, height), (11, 14, 19))
    draw = ImageDraw.Draw(img)
    f_title, f_sub, f_small, f_tiny = _font(26), _font(15), _font(12), _font(10)

    win = bool(trade["r_multiple"] > 0)
    accent = GREEN if win else RED
    outcome = "盈利" if win else "亏损"
    draw.text((40, 22), f"样本 {idx} · {outcome} · {code} {trade['name']}", font=f_title, fill=TEXT)
    draw.text(
        (40, 62),
        f"信号 {trade['signal_date']}   买入 {trade['entry']:.3f} @ {trade['entry_date']}   "
        f"止损 {trade['stop']:.3f}   止盈 {trade['target']:.3f}   "
        f"出场 {trade['exit']:.3f} @ {trade['exit_date']}（{_reason_cn(trade['reason'])}）   "
        f"{trade['r_multiple']:+.2f}R / {int(trade['days_held'])} 天",
        font=f_sub, fill=MUTED,
    )
    draw.text((width - 40, 26), f"{trade['r_multiple']:+.2f}R", font=f_title, fill=accent, anchor="ra")

    entry = float(trade["entry"])
    stop = float(trade["stop"])
    target = float(trade["target"])
    exit_price = float(trade["exit"])

    pmin = min(float(seg["low"].min()), stop, entry, exit_price)
    pmax = max(float(seg["high"].max()), target, entry, exit_price)
    pad = (pmax - pmin) * 0.07 or 1.0
    pmin -= pad
    pmax += pad
    def x_at(i): return left + (i + 0.5) * (right - left) / n
    def y_at(p): return price_top + (pmax - p) / (pmax - pmin) * (price_bottom - price_top)

    for k in range(5):
        p = pmin + (pmax - pmin) * k / 4
        y = y_at(p)
        draw.line([(left, y), (right, y)], fill=GRID, width=1)
        draw.text((right + 8, y), _fmt(p), font=f_small, fill=MUTED, anchor="lm")

    # 持仓区间底色
    bx1 = x_at(max(0, entry_idx - off))
    bx2 = x_at(max(0, exit_idx - off))
    draw.rectangle([bx1, price_top, bx2, macd_bottom], fill=(19, 24, 31))

    step = (right - left) / n
    bw = max(1, min(9, step * 0.64))
    for i, row in seg.iterrows():
        x = x_at(i)
        up = row["close"] >= row["open"]
        color = UP if up else DOWN
        draw.line([(x, y_at(row["high"])), (x, y_at(row["low"]))], fill=color, width=1)
        y1, y2 = y_at(max(row["open"], row["close"])), y_at(min(row["open"], row["close"]))
        draw.rectangle([x - bw / 2, y1, x + bw / 2, max(y1 + 1, y2)], fill=color)

    for key, color in (("ma5", GOLD), ("ma10", BLUE), ("ma20", PURPLE)):
        pts = [(x_at(i), y_at(v)) for i, v in enumerate(seg[key]) if pd.notna(v)]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=1)

    # 成交量
    draw.line([(left, vol_top), (right, vol_top)], fill=GRID, width=1)
    vmax = max(float(seg["volume"].max()), 1)
    for i, row in seg.iterrows():
        h = float(row["volume"]) / vmax * (vol_bottom - vol_top - 2)
        color = (224, 90, 90) if row["close"] >= row["open"] else (46, 189, 133)
        draw.rectangle([x_at(i) - bw / 2, vol_bottom - h, x_at(i) + bw / 2, vol_bottom], fill=color)
    draw.text((left, vol_top - 7), "VOL", font=f_tiny, fill=MUTED)

    # MACD
    draw.line([(left, macd_top), (right, macd_top)], fill=GRID, width=1)
    allv = [0.0]
    for key in ("hist", "dif", "dea"):
        allv.extend(float(v) for v in seg[key] if pd.notna(v))
    mmin, mmax = min(allv), max(allv)
    mpad = (mmax - mmin) * 0.08 or 0.01
    mmin -= mpad
    mmax += mpad
    def ym(v): return macd_top + (mmax - v) / (mmax - mmin) * (macd_bottom - macd_top)
    draw.line([(left, ym(0)), (right, ym(0))], fill=(70, 78, 92), width=1)
    for k in range(3):
        v = mmin + (mmax - mmin) * k / 2
        draw.text((right + 8, ym(v)), f"{v:.2f}", font=f_tiny, fill=MUTED, anchor="lm")
    for i, row in seg.iterrows():
        v = float(row["hist"])
        draw.rectangle(
            [x_at(i) - bw / 2, min(ym(0), ym(v)), x_at(i) + bw / 2, max(ym(0), ym(v))],
            fill=(224, 90, 90) if v >= 0 else (46, 189, 133),
        )
    for key, color in (("dif", BLUE), ("dea", GOLD)):
        pts = [(x_at(i), ym(v)) for i, v in enumerate(seg[key]) if pd.notna(v)]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=1)
    draw.text((left, macd_top - 7), "MACD(12,26,9) HIST=DIF-DEA", font=f_tiny, fill=MUTED)

    # 价格水平线
    def hlabel(text, y, color, align="left"):
        tw = draw.textlength(text, font=f_small) + 8
        bx = left + 4 if align == "left" else right - tw - 4
        draw.rectangle([bx, y - 11, bx + tw, y - 1], fill=(11, 14, 19))
        draw.text((bx + 4, y - 6), text, font=f_small, fill=color, anchor="lm")

    for value, color, label, align in (
        (entry, BLUE, f"买 {entry:.3f}", "left"),
        (stop, RED, f"止损 {stop:.3f}", "left"),
        (target, GREEN, f"止盈 {target:.3f}", "right"),
    ):
        y = y_at(value)
        _dashed(draw, left, y, right, y, color, 7, 4, 1)
        hlabel(label, y, color, align)

    # 时间标线（错开高度，信号/成交经常只差一天）
    for k, (value, color, label) in enumerate((
        (trade["signal_date"], GOLD, "信号"),
        (trade["entry_date"], BLUE, "成交"),
        (trade["exit_date"], accent, _reason_cn(trade["reason"])),
    )):
        i = idx_of(value) - off
        if i is None or i < 0 or i >= n:
            continue
        x = x_at(i)
        _dashed(draw, x, price_top, x, macd_bottom, color, 3, 4, 1)
        y = price_top + 5 + k * 17
        tw = draw.textlength(label, font=f_tiny) + 8
        bx = x + 3 if x < right - tw - 4 else x - tw - 3
        draw.rectangle([bx, y - 1, bx + tw, y + 12], fill=(11, 14, 19))
        draw.text((bx + 4, y + 5), label, font=f_tiny, fill=color, anchor="lm")

    # 成交/出场点
    ex = x_at(entry_idx - off)
    ey = y_at(entry)
    draw.polygon([(ex, ey - 8), (ex - 6, ey - 18), (ex + 6, ey - 18)], fill=BLUE)
    xx = x_at(exit_idx - off)
    xy = y_at(exit_price)
    draw.ellipse([xx - 5, xy - 5, xx + 5, xy + 5], fill=accent, outline="white")

    # 日期轴
    ticks = 7
    for k in range(ticks):
        i = round(k * (n - 1) / (ticks - 1))
        x = x_at(i)
        anchor = "lt" if k == 0 else ("rt" if k == ticks - 1 else "mt")
        draw.text((x, macd_bottom + 12), seg["date"].iloc[i].strftime("%Y-%m-%d"),
                  font=f_tiny, fill=MUTED, anchor=anchor)
    draw.text((left, height - 18), "蓝色三角=买入；圆点=出场；红色/绿色虚线=止损/止盈", font=f_tiny, fill=MUTED)

    # 结果小卡
    box = [width - 330, 70, width - 40, 138]
    draw.rectangle(box, fill=(17, 22, 30), outline=(45, 54, 70))
    draw.text((box[0] + 12, box[1] + 10), f"{outcome}  {trade['r_multiple']:+.2f}R", font=f_small, fill=accent)
    draw.text((box[0] + 12, box[1] + 32), f"入场 {entry:.3f}  止损 {stop:.3f}", font=f_tiny, fill=MUTED)
    draw.text((box[0] + 12, box[1] + 48), f"止盈 {target:.3f}  出场 {exit_price:.3f}", font=f_tiny, fill=MUTED)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> int:
    trades = pd.read_csv(TRADES, dtype={"code": str})
    closed = trades[trades["status"] == "closed"].copy()
    rng = random.Random(20261129)
    picks: List[tuple[str, pd.Series]] = []
    pools = [
        ("WIN_target", closed[(closed["r_multiple"] > 0) & (closed["reason"] == "target")]),
        ("WIN_target_gap", closed[(closed["r_multiple"] > 0) & (closed["reason"] == "target_gap")]),
        ("WIN_time", closed[(closed["r_multiple"] > 0) & (closed["reason"] == "time")]),
        ("LOSS_stop", closed[(closed["r_multiple"] <= 0) & (closed["reason"] == "stop")]),
        ("LOSS_stop_gap", closed[(closed["r_multiple"] <= 0) & (closed["reason"] == "stop_gap")]),
        ("LOSS_time", closed[(closed["r_multiple"] <= 0) & (closed["reason"] == "time")]),
    ]
    for label, pool in pools:
        row = pool.sample(1, random_state=rng.randrange(10**9)).iloc[0]
        picks.append((label, row))

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (label, trade) in enumerate(picks, 1):
        code = str(trade["code"]).zfill(6)
        name = str(trade["name"]).replace("/", "_")
        path = OUT / f"{i:02d}_{label}_{code}.png"
        chart(trade, path, i)
        rows.append({
            "序号": i,
            "类型": "盈利" if trade["r_multiple"] > 0 else "亏损",
            "出场": _reason_cn(trade["reason"]),
            "代码": code,
            "名称": name,
            "信号日": trade["signal_date"],
            "买入日": trade["entry_date"],
            "买入价": round(float(trade["entry"]), 3),
            "止损": round(float(trade["stop"]), 3),
            "止盈": round(float(trade["target"]), 3),
            "出场日": trade["exit_date"],
            "出场价": round(float(trade["exit"]), 3),
            "R": round(float(trade["r_multiple"]), 2),
            "天数": int(trade["days_held"]),
            "图": path.name,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "samples.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# 回踩顶分型买入 · 随机样本",
        "",
        "从 30 日 / 1:1.5 回测的已平仓交易中按出场类型分层随机抽取 3 个盈利、3 个亏损（seed=20261129）。",
        "",
        "| # | 类型 | 出场 | 代码 | 名称 | 信号日 | 买入 | 止损 | 止盈 | 出场 | R |",
        "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['序号']} | {r['类型']} | {r['出场']} | {r['代码']} | {r['名称']} | "
            f"{r['信号日']} | {r['买入价']} | {r['止损']} | {r['止盈']} | {r['出场价']} | {r['R']:+.2f} |"
        )
    for _, r in df.iterrows():
        lines.extend([
            "",
            f"## {r['序号']}. {r['代码']} {r['名称']} · {r['类型']} · {r['R']:+.2f}R",
            "",
            f"![{r['代码']}]({r['图']})",
        ])
    (OUT / "samples.md").write_text("\n".join(lines), encoding="utf-8")

    html_lines = [
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<title>回踩顶分型样本复盘</title>",
        "<style>body{background:#0b0e13;color:#e7e9ef;font-family:-apple-system,'PingFang SC',sans-serif;margin:24px}"
        "h1{font-size:22px}h2{font-size:16px;margin-top:26px}img{max-width:100%;border:1px solid #222a37;border-radius:8px}"
        "table{border-collapse:collapse;margin:14px 0 26px;font-size:13px}td,th{border:1px solid #2a3343;padding:6px 8px}"
        "th{background:#151a23}.win{color:#2ebd85}.loss{color:#e05a5a}</style></head><body>",
        "<h1>回踩顶分型买入 · 3 胜 3 负样本</h1>",
        "<p>30 日持有 / 止盈 1:1.5 / 5 日有效限价单</p>",
        "<table><tr><th>#</th><th>类型</th><th>出场</th><th>代码</th><th>名称</th>"
        "<th>信号日</th><th>买入</th><th>止损</th><th>止盈</th><th>出场</th><th>R</th></tr>",
    ]
    for _, r in df.iterrows():
        cls = "win" if r["类型"] == "盈利" else "loss"
        html_lines.append(
            f"<tr><td>{r['序号']}</td><td class='{cls}'>{r['类型']}</td><td>{r['出场']}</td>"
            f"<td>{r['代码']}</td><td>{html.escape(str(r['名称']))}</td><td>{r['信号日']}</td>"
            f"<td>{r['买入价']}</td><td>{r['止损']}</td><td>{r['止盈']}</td><td>{r['出场价']}</td>"
            f"<td class='{cls}'>{r['R']:+.2f}</td></tr>"
        )
    html_lines.append("</table>")
    for _, r in df.iterrows():
        html_lines.append(f"<h2>{r['序号']}. {r['代码']} {html.escape(str(r['名称']))} · {r['R']:+.2f}R</h2>")
        html_lines.append(f"<img src='{r['图']}' alt='{r['代码']}'>")
    html_lines.append("</body></html>")
    (OUT / "index.html").write_text("\n".join(html_lines), encoding="utf-8")
    print(f"输出: {OUT}")
    print(df[["序号", "类型", "出场", "代码", "名称", "R"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
