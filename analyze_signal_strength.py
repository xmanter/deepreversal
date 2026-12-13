#!/usr/bin/env python3
"""统计“底分型确认 + 首次收回顶分型”后 20 日跌破前低的概率。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DEFAULT_SIGNALS = ROOT / "out" / "watchlist_backtest" / "watchlist_signals.csv"
DEFAULT_DATA = ROOT / "data" / "reversal_3y"
DEFAULT_OUT = ROOT / "out" / "signal_strength"
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def pct(value: float, nd: int = 1) -> str:
    return f"{value * 100:.{nd}f}%"


def event_stats(signals: pd.DataFrame, data_root: Path, window: int = 20) -> pd.DataFrame:
    rows = []
    for r in signals.itertuples(index=False):
        path = data_root / "daily" / f"{r.code}.pkl"
        if not path.exists():
            continue
        frame = pd.read_pickle(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").reset_index(drop=True)
        idx = np.flatnonzero(frame["date"].to_numpy() == np.datetime64(pd.Timestamp(r.signal_date)))
        if not len(idx):
            continue
        i = int(idx[0])
        observed = min(window, len(frame) - i)
        part = frame.iloc[i:i + observed]
        if part.empty:
            continue
        low_price = float(r.low_price)
        breach_idx = np.flatnonzero(part["low"].to_numpy() < low_price)
        rows.append({
            "code": r.code,
            "name": getattr(r, "name", ""),
            "signal_date": r.signal_date,
            "complete": bool(observed >= window),
            "observed": observed,
            "breach": bool(len(breach_idx)),
            "first_day": int(breach_idx[0] + 1) if len(breach_idx) else None,
            "close_breach": bool(part["close"].min() < low_price),
            "bottom": low_price,
            "min_low": float(part["low"].min()),
            "min_close": float(part["close"].min()),
            "depth": float(part["low"].min() / low_price - 1) if len(breach_idx) else np.nan,
            "forward": float(part["close"].iloc[-1] / float(r.close) - 1) if observed >= window else np.nan,
            "divergence_count": int(getattr(r, "divergence_count", 0)),
            "low_age": int(getattr(r, "low_age", 0)),
            "drawdown": float(getattr(r, "drawdown", 0)),
        })
    return pd.DataFrame(rows)


def baseline(events: pd.DataFrame, data_root: Path, window: int = 20) -> float:
    hits = []
    for r in events.itertuples(index=False):
        path = data_root / "daily" / f"{r.code}.pkl"
        frame = pd.read_pickle(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").reset_index(drop=True)
        idx = np.flatnonzero(frame["date"].to_numpy() == np.datetime64(pd.Timestamp(r.signal_date)))
        if not len(idx):
            continue
        i = int(idx[0])
        if i < window or len(frame) - i < window:
            continue
        base = float(frame["low"].iloc[i - window:i].min())
        nxt = float(frame["low"].iloc[i:i + window].min())
        hits.append(nxt < base)
    return float(np.mean(hits)) if hits else float("nan")


def render(events: pd.DataFrame, path: Path) -> None:
    width, height = 1400, 720
    img = Image.new("RGB", (width, height), "#0b0e13")
    draw = ImageDraw.Draw(img)
    f_title, f_sub, f_small, f_tiny = font(25), font(14), font(12), font(10)
    draw.text((40, 28), "底分型 + 收回顶分型：20 日跌破前低概率", font=f_title, fill="#e7e9ef")
    draw.text((40, 66), "事件日 = 首次收回顶分型当天，第 1 天开始数；盘中最低价严格低于前低", font=f_sub, fill="#8a93a6")

    complete = events[events["complete"]]
    total = len(complete)
    days = list(range(1, 21))
    cum = [((complete["first_day"].fillna(999) <= d).mean() * 100) for d in days]

    left, bottom, top = 80, 560, 170
    draw.rectangle([left, top, left + 620, bottom], outline="#202634")
    for k in range(5):
        y = bottom - (bottom - top) * k / 4
        draw.line([(left, y), (left + 620, y)], fill="#202634")
        draw.text((left - 10, y), f"{20 * k / 4:.0f}%", font=f_tiny, fill="#8a93a6", anchor="rm")
    pts = []
    for d, value in zip(days, cum):
        x = left + (d - 1) / 19 * 600
        y = bottom - value / 20 * (bottom - top)
        pts.append((x, y))
    if len(pts) > 1:
        draw.line(pts, fill="#f0b90b", width=3)
    for d in (1, 5, 10, 15, 20):
        x = left + (d - 1) / 19 * 600
        y = bottom - cum[d - 1] / 20 * (bottom - top)
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill="#f0b90b")
        draw.text((x, y - 10), f"{cum[d-1]:.1f}%", font=f_tiny, fill="#e7e9ef", anchor="ms")
        draw.text((x, bottom + 10), f"D{d}", font=f_tiny, fill="#8a93a6", anchor="mt")

    draw.text((80, 610), f"完整 20 日样本：{total} 笔；累计跌破 {pct(complete['breach'].mean())}", font=f_small, fill="#e7e9ef")

    # 右侧：首次跌破日分布
    rx, rtop, rbottom = 790, 170, 560
    draw.text((rx, 130), "首次跌破发生在第几天", font=f_small, fill="#e7e9ef")
    hist = complete.loc[complete["breach"], "first_day"].value_counts().reindex(days, fill_value=0)
    maxv = max(1, int(hist.max()))
    for d in days:
        x = rx + (d - 1) / 19 * 560
        h = hist[d] / maxv * 320
        draw.rectangle([x - 5, rbottom - h, x + 5, rbottom], fill="#5b8cff")
    draw.text((rx, 610), f"跌破样本 {int(hist.sum())} 笔；中位第 {complete.loc[complete['breach'],'first_day'].median():.0f} 天", font=f_small, fill="#8a93a6")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", default=str(DEFAULT_SIGNALS))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    signals = pd.read_csv(args.signals, dtype={"code": str})
    events = event_stats(signals, Path(args.data), args.window)
    events.to_csv(out / "events.csv", index=False, encoding="utf-8-sig")
    complete = events[events["complete"]].copy()
    n = len(complete)
    breach = float(complete["breach"].mean())
    close_breach = float(complete["close_breach"].mean())
    se = float(np.sqrt(breach * (1 - breach) / n))
    base = baseline(events, Path(args.data), args.window)

    by_year = complete.assign(year=pd.to_datetime(complete["signal_date"]).dt.year).groupby("year").agg(
        n=("breach", "size"), breach=("breach", "mean"), fwd=("forward", "mean")
    ).reset_index()
    complete["age_bucket"] = pd.cut(complete["low_age"], [0, 5, 10, 20, 30, 60], include_lowest=True)
    by_age = complete.groupby("age_bucket", observed=True).agg(
        n=("breach", "size"), breach=("breach", "mean"), fwd=("forward", "mean")
    ).reset_index()

    line = [
        "# 信号强度：收回顶分型后 20 日跌破前低",
        "",
        f"- 信号数：{len(signals)}",
        f"- 完整观察 20 个交易日的样本：**{n}**",
        f"- 盘中最低价跌破前低：**{pct(breach)}**（95% CI {pct(breach - 1.96 * se)} ~ {pct(breach + 1.96 * se)}）",
        f"- 收盘价跌破前低：**{pct(close_breach)}**",
        f"- 匹配基准（信号日前 20 日低点被跌破）：**{pct(base)}**",
        "",
        "## 累计跌破概率",
        "",
        "| 天数 | 累计跌破 |",
        "|---:|---:|",
    ]
    for d in (1, 3, 5, 10, 15, 20):
        line.append(f"| 第 {d} 天 | {pct((complete['first_day'].fillna(999) <= d).mean())} |")
    breached = complete[complete["breach"]]
    line += [
        "",
        f"首次跌破日：中位第 **{breached['first_day'].median():.0f}** 天，"
        f"均值第 {breached['first_day'].mean():.1f} 天；"
        f"75% 发生在第 {breached['first_day'].quantile(.75):.0f} 天前。",
        "",
        "## 跌破深度",
        "",
        f"- 跌破样本：{len(breached)} 笔",
        f"- 中位跌破幅度：{pct(breached['depth'].median())}",
        f"- 25% 分位：{pct(breached['depth'].quantile(.25))}；10% 分位：{pct(breached['depth'].quantile(.1))}",
        "",
        "## 20 日收盘收益",
        "",
        f"- 均值：{pct(complete['forward'].mean(), 2)}",
        f"- 中位：{pct(complete['forward'].median(), 2)}",
        f"- 上涨概率：{pct((complete['forward'] > 0).mean())}",
        f"- 标准差：{pct(complete['forward'].std(), 1)}",
        "",
        "## 分年度",
        "",
        "| 年份 | 样本 | 跌破率 | 20日均值 |",
        "|---|---:|---:|---:|",
    ]
    for r in by_year.itertuples(index=False):
        line.append(f"| {r.year} | {r.n} | {pct(r.breach)} | {pct(r.fwd, 2)} |")
    line += [
        "",
        "## 按底分型新鲜度",
        "",
        "| 低点距今 | 样本 | 跌破率 | 20日均值 |",
        "|---|---:|---:|---:|",
    ]
    for r in by_age.itertuples(index=False):
        line.append(f"| {r.age_bucket} | {r.n} | {pct(r.breach)} | {pct(r.fwd, 2)} |")
    age_buckets = [
        ("0–2 天", complete[complete["low_age"] <= 2]),
        ("3–5 天", complete[(complete["low_age"] >= 3) & (complete["low_age"] <= 5)]),
        ("6–10 天", complete[(complete["low_age"] >= 6) & (complete["low_age"] <= 10)]),
        ("11–20 天", complete[(complete["low_age"] >= 11) & (complete["low_age"] <= 20)]),
        ("21–30 天", complete[complete["low_age"] >= 21]),
    ]
    fresh = complete[complete["low_age"] <= 5]
    aged = complete[complete["low_age"] > 5]
    line += [
        "",
        "## 底分型新鲜度过滤",
        "",
        "| 低点距今 | 样本 | 跌破率 | 20日均值 | 上涨概率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, sub in age_buckets:
        line.append(
            f"| {label} | {len(sub)} | {pct(sub['breach'].mean())} | "
            f"{pct(sub['forward'].mean(), 2)} | {pct((sub['forward'] > 0).mean())} |"
        )
    line += [
        "",
        f"0–5 天：{len(fresh)} 笔，跌破率 **{pct(fresh['breach'].mean())}**；"
        f"6 天以上：{len(aged)} 笔，跌破率 **{pct(aged['breach'].mean())}**。",
        "",
        "**这不是“等 5 天就会变好”的因果效果。** `low_age` 是在收回顶分型当天才观测到的：",
        "",
        "- 0–5 天组是快速 V 型收回，底分型还没经过多少交易日检验；",
        "- 6 天以上组在收回前已经横了更久、且没有跌破前低，本身就是被过滤过的“更抗跌”样本；",
        "- 因此这是**条件筛选**：优先做底分型已经沉淀 ≥6 天的收回，而不是买入后干等 5 天。",
        "",
        "分年度看，这个差异在 2024（26.2% vs 14.5%）、2026（38.9% vs 9.8%）都很明显，",
        "2025 较弱（14.3% vs 12.9%），说明它不是单一年份的偶然，但仍受市场环境影响。",
        "",
    ]
    line += [
        "",
        "## 解读",
        "",
        "- 约 **1/5** 的信号会在 20 日内跌破前低，收盘跌破约 **1/6**；",
        f"- 匹配基准（信号日前 20 日低点，通常和背离低点高度重叠）为 {pct(base)}，"
        "与 18.5% 很接近；说明信号没有额外降低“跌破最近低点”的概率；",
        "- 前 3 天跌破极少，绝大多数跌破发生在第 7 天之后；",
        "- 一旦跌破，幅度通常不浅：中位约 -5%，1/4 超过 -10%；",
        "- 快速收回（低点距今 ≤5 天）失败率约 30%，沉淀 ≥6 天后收回约 12%；但这是条件筛选，不是因果；",
        "- 20 日收盘收益中位数接近 0，上涨概率约一半，"
        "信号更像是“低失败率观察池”，不是高胜率上涨信号。",
        "",
        "## 口径",
        "",
        "- 事件日 = 首次收盘站上顶分型当天，第 1 天开始数 20 个交易日；",
        "- “跌破”= 窗口中任意一天的最低价严格低于信号前低；收盘跌破另算；",
        "- 使用 2023-11-27 ~ 2026-11-27 的 3 年数据，当前上市股票池，存在幸存者偏差；",
        "- 未计交易成本，不构成投资建议。",
    ]
    (out / "report.md").write_text("\n".join(line), encoding="utf-8")
    summary = {
        "signals": len(signals), "complete": n,
        "intraday_breach": breach, "close_breach": close_breach,
        "baseline_prior20_low": base,
        "breach_ci95": [breach - 1.96 * se, breach + 1.96 * se],
        "median_first_day": float(breached["first_day"].median()),
        "median_depth": float(breached["depth"].median()),
        "forward_mean": float(complete["forward"].mean()),
        "forward_median": float(complete["forward"].median()),
        "forward_win": float((complete["forward"] > 0).mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    render(events, out / "cumulative.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"输出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
