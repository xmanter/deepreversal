#!/usr/bin/env python3
"""观察池 size 回测：底背离确认 + 收回顶分型后，保留 15 个交易日。

口径：
- 信号日：底分型确认后，第一次收盘价站上“背离低点之前最后一个 zigzag 摆动高点”；
- 观察期：信号日起 15 个交易日（含信号日），第 16 个交易日移除；
- 同一股票在观察期内再次出信号，不重复计数，但把到期日顺延到新信号 + 15；
- 每日 size = 当天处于观察期的唯一股票数。

历史回测用当前仍在交易的 A 股，未纳入已退市/历史 ST，存在幸存者偏差。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.reversal import (  # noqa: E402
    ReversalConfig,
    add_indicators,
    atr_zigzag,
    evaluate,
)
from src.reversal_data import load_cache  # noqa: E402
from src.structure import find_fractals, merge_inclusions  # noqa: E402

DEFAULT_ROOT = ROOT / "data" / "reversal_3y"
DEFAULT_OUT = ROOT / "out" / "watchlist_backtest"
WINDOW = 320
HOLD_DAYS = 15

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FALLBACK_FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
INK = "#e7e9ef"
MUTED = "#8a93a6"
GRID = "#202634"
GOLD = "#f0b90b"
BLUE = "#5b8cff"
GREEN = "#2ebd85"
RED = "#e05a5a"
BG = "#0b0e13"


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except Exception:  # noqa: BLE001
        return ImageFont.truetype(FALLBACK_FONT, size)


def _calendar(root: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """用几只流动性最好的票取交易日并集，避免单只停牌缺点。"""
    dates = set()
    for code in ("600519", "000001", "601318", "000858"):
        frame = load_cache(code, root)
        if frame.empty:
            continue
        values = pd.to_datetime(frame["date"])
        values = values[(values >= start) & (values <= end)]
        dates.update(values.tolist())
    if not dates:
        raise SystemExit("没有可用于构建交易日历的数据")
    return pd.DatetimeIndex(sorted(dates))


def _last_high_before(
    highs: List, index: int, known_by: int
):
    last = None
    for high in highs:
        if high.idx >= index:
            break
        if high.confirm_idx is not None and high.confirm_idx <= known_by:
            last = high
    return last


def stock_signals(
    code: str,
    name: str,
    root: Path,
    cfg: ReversalConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Tuple[str, List[dict]]:
    """单只股票：先找候选收回日，再用 evaluate 做完整校验。"""
    frame = load_cache(code, root)
    if frame.empty or len(frame) < cfg.min_bars:
        return code, []
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    data = add_indicators(frame, cfg)

    merged = merge_inclusions(
        data["high"].to_numpy(dtype=float), data["low"].to_numpy(dtype=float)
    )
    _, bottoms = find_fractals(merged)
    full_cfg = replace(cfg, lookback_days=len(data))
    pivots = atr_zigzag(data, full_cfg)
    highs = [p for p in pivots if p.kind == "H" and p.confirm_idx is not None]

    candidates = set()
    for bottom in bottoms:
        if bottom.merged_index + 1 >= len(merged):
            continue
        confirm = int(merged[bottom.merged_index + 1].end)
        if confirm >= len(data):
            continue
        last_high = _last_high_before(highs, bottom.index, confirm)
        if last_high is None:
            continue
        stop = min(confirm + cfg.max_days_low_to_reclaim, len(data) - 1)
        for j in range(confirm, stop + 1):
            if float(data["close"].iloc[j]) > last_high.price:
                candidates.add(j)
                break

    signals: List[dict] = []
    seen = set()
    for j in sorted(candidates):
        current = pd.Timestamp(data["date"].iloc[j])
        if current < start or current > end:
            continue
        window = data.iloc[max(0, j - WINDOW + 1): j + 1].reset_index(drop=True)
        signal, _ = evaluate(window, cfg, code=code, name=name)
        if signal is None:
            continue
        reclaim = pd.Timestamp(signal.reclaim_date)
        if reclaim < start or reclaim > end:
            continue
        if reclaim in seen:
            continue
        # 候选日可能只是“收回后的持续日”。为了严格无未来数据，
        # 回到首次收回日再跑一次 evaluate，只用那一天之前的数据。
        ridx = int(np.flatnonzero(data["date"].to_numpy() == reclaim)[0])
        window2 = data.iloc[max(0, ridx - WINDOW + 1): ridx + 1].reset_index(drop=True)
        signal2, _ = evaluate(window2, cfg, code=code, name=name)
        if signal2 is None or pd.Timestamp(signal2.reclaim_date) != reclaim:
            continue
        seen.add(reclaim)
        signals.append({
            "code": code,
            "name": name,
            "signal_date": reclaim.strftime("%Y-%m-%d"),
            "close": round(signal2.close, 3),
            "h0_date": signal2.h0_date.strftime("%Y-%m-%d"),
            "h0_price": round(signal2.h0_price, 2),
            "drawdown": round(signal2.drawdown * 100, 1),
            "low_date": signal2.low_date.strftime("%Y-%m-%d"),
            "low_price": round(signal2.low_price, 2),
            "low_age": signal2.low_age,
            "top_date": signal2.top_date.strftime("%Y-%m-%d"),
            "top_price": round(signal2.top_price, 2),
            "divergence_count": signal2.divergence_count,
            "rebound": round(signal2.rebound_from_low * 100, 1),
            "stop_dist": round((signal2.close - signal2.stop_price) / signal2.close * 100, 1),
        })
    return code, signals


def _worker(args):
    code, name, root, cfg, start, end = args
    try:
        return stock_signals(code, name, root, cfg, start, end)
    except Exception as exc:  # noqa: BLE001
        return code, [{"code": code, "name": name, "error": str(exc)}]


def run_backtest(
    root: Path,
    out: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    workers: int,
    limit: Optional[int] = None,
    macd_log: bool = False,
    divergence_mode: str = "swing",
    last_rise_min: float = 0.30,
) -> dict:
    universe = pd.read_pickle(root / "universe.pkl")
    universe["code"] = universe["code"].astype(str).str.zfill(6)
    names = dict(zip(universe["code"], universe["name"]))
    codes = [
        c for c in universe["code"].tolist()
        if (root / "daily" / f"{c}.pkl").exists()
        and "ST" not in str(names.get(c, "")).upper()
        and "退" not in str(names.get(c, ""))
    ]
    if limit:
        codes = codes[:limit]
    cfg = ReversalConfig(
        macd_log_price=macd_log,
        divergence_mode=divergence_mode,
        macd_last_rise_min=last_rise_min,
    )

    calendar = _calendar(root, start, end)
    print(
        f"股票 {len(codes)} 只，交易日 {len(calendar)} 天："
        f"{calendar[0]:%Y-%m-%d} ~ {calendar[-1]:%Y-%m-%d}  "
        f"MACD={'log(close)' if macd_log else 'close'}",
        flush=True,
    )

    tasks = [(code, str(names.get(code, "")), root, cfg, start, end) for code in codes]
    all_signals: List[dict] = []
    failures: List[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_worker, task): task[0] for task in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            code, signals = future.result()
            for item in signals:
                if "error" in item:
                    failures.append(item)
                else:
                    all_signals.append(item)
            if i % 300 == 0 or i == len(futures):
                print(
                    f"  回测 {i}/{len(futures)}  信号 {len(all_signals)}  "
                    f"失败 {len(failures)}  {time.time() - t0:.1f}s",
                    flush=True,
                )

    signals = pd.DataFrame(all_signals)
    if not signals.empty:
        signals = signals.sort_values(["signal_date", "code"]).reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    signals.to_csv(out / "watchlist_signals.csv", index=False, encoding="utf-8-sig")
    if failures:
        pd.DataFrame(failures).to_csv(out / "failures.csv", index=False, encoding="utf-8-sig")

    date_to_idx = {d: i for i, d in enumerate(calendar)}
    diff = np.zeros(len(calendar) + 1, dtype=np.int64)
    new_signals = np.zeros(len(calendar), dtype=np.int64)

    if not signals.empty:
        for date, group in signals.groupby("signal_date"):
            stamp = pd.Timestamp(date)
            if stamp in date_to_idx:
                new_signals[date_to_idx[stamp]] = len(group)
        for code, group in signals.groupby("code"):
            idxs = sorted({
                date_to_idx[pd.Timestamp(d)]
                for d in group["signal_date"]
                if pd.Timestamp(d) in date_to_idx
            })
            intervals: List[List[int]] = []
            for s in idxs:
                if intervals and s <= intervals[-1][1] + 1:
                    intervals[-1][1] = s + HOLD_DAYS - 1
                else:
                    intervals.append([s, s + HOLD_DAYS - 1])
            for a, b in intervals:
                b = min(b, len(calendar) - 1)
                diff[a] += 1
                diff[b + 1] -= 1

    counts = np.cumsum(diff[:-1]).astype(int)
    ma20 = pd.Series(counts).rolling(20, min_periods=1).mean().to_numpy()

    daily = pd.DataFrame({
        "date": calendar.strftime("%Y-%m-%d"),
        "count": counts,
        "new_signals": new_signals,
        "ma20": np.round(ma20, 2),
    })
    daily.to_csv(out / "watchlist_size.csv", index=False, encoding="utf-8-sig")
    periods = period_stats(calendar, counts)
    periods.to_csv(out / "watchlist_periods.csv", index=False, encoding="utf-8-sig")

    max_idx = int(np.argmax(counts))
    min_idx = int(np.argmin(counts))
    stats = {
        "start": calendar[0].strftime("%Y-%m-%d"),
        "end": calendar[-1].strftime("%Y-%m-%d"),
        "trading_days": len(calendar),
        "universe": len(codes),
        "unique_signal_stocks": int(signals["code"].nunique()) if not signals.empty else 0,
        "total_signals": int(len(signals)),
        "mean": round(float(counts.mean()), 2),
        "median": float(np.median(counts)),
        "p10": int(np.percentile(counts, 10)),
        "p90": int(np.percentile(counts, 90)),
        "max": int(counts[max_idx]),
        "max_date": calendar[max_idx].strftime("%Y-%m-%d"),
        "min": int(counts[min_idx]),
        "min_date": calendar[min_idx].strftime("%Y-%m-%d"),
        "current": int(counts[-1]),
        "zero_days": int((counts == 0).sum()),
        "hold_days": HOLD_DAYS,
        "macd_log": macd_log,
        "failures": len(failures),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    render_chart(calendar, counts, ma20, daily, stats, out / "watchlist_size.png")
    write_report(out, stats, daily, signals, periods)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"输出: {out}", flush=True)
    return stats


def period_stats(calendar: pd.DatetimeIndex, counts: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"date": calendar, "count": counts})
    rows = []
    for freq, label in (("Y", "年度"), ("Q", "季度")):
        frame["p"] = frame["date"].dt.to_period(freq)
        for period, group in frame.groupby("p"):
            peak = group["count"].idxmax()
            rows.append({
                "类型": label,
                "期间": str(period),
                "交易日": len(group),
                "均值": round(float(group["count"].mean()), 1),
                "中位": float(group["count"].median()),
                "最高": int(group["count"].max()),
                "最高日期": group.loc[peak, "date"].strftime("%Y-%m-%d"),
                "最低": int(group["count"].min()),
                "0只天数": int((group["count"] == 0).sum()),
            })
    return pd.DataFrame(rows)


def render_chart(
    calendar: pd.DatetimeIndex,
    counts: np.ndarray,
    ma20: np.ndarray,
    daily: pd.DataFrame,
    stats: dict,
    path: Path,
) -> None:
    width, height = 1600, 840
    left, right, top, bottom = 78, width - 48, 112, height - 84
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    f_title = _font(27)
    f_sub = _font(15)
    f_small = _font(12)
    f_tiny = _font(10)

    draw.text((40, 28), "观察池 size · 最近 3 年", font=f_title, fill=INK)
    draw.text(
        (40, 68),
        f"{stats['start']} ~ {stats['end']}   "
        f"信号后观察 {stats['hold_days']} 个交易日   "
        f"均值 {stats['mean']:.1f}   中位 {stats['median']:.0f}   "
        f"最高 {stats['max']}   当前 {stats['current']}",
        font=f_sub, fill=MUTED,
    )
    draw.text(
        (width - 40, 30),
        f"{stats['unique_signal_stocks']} 只股票 · {stats['total_signals']} 次信号",
        font=f_sub, fill=MUTED, anchor="ra",
    )

    ymax = max(int(counts.max()), 5)
    ymax = int(math.ceil(ymax / 5.0) * 5)
    for k in range(6):
        value = ymax * k / 5
        y = bottom - (bottom - top) * k / 5
        draw.line([(left, y), (right, y)], fill=GRID, width=1)
        draw.text((left - 10, y), f"{value:.0f}", font=f_small, fill=MUTED, anchor="rm")

    n = len(calendar)
    step = (right - left) / max(1, n - 1)
    x_at = lambda i: left + i * step
    y_at = lambda v: bottom - (bottom - top) * v / ymax

    # 面积
    area = [(x_at(i), y_at(counts[i])) for i in range(n)]
    draw.polygon(area + [(x_at(n - 1), bottom), (x_at(0), bottom)], fill=(38, 33, 16))
    draw.line(area, fill=GOLD, width=2)
    draw.line(
        [(x_at(i), y_at(ma20[i])) for i in range(n)],
        fill=BLUE, width=2,
    )
    mean_y = y_at(stats["mean"])
    draw.line([(left, mean_y), (right, mean_y)], fill="#4a5365", width=1)
    draw.text((right - 6, mean_y - 8), f"均值 {stats['mean']:.1f}", font=f_tiny, fill=MUTED, anchor="rs")

    max_i = int(np.argmax(counts))
    mx, my = x_at(max_i), y_at(counts[max_i])
    draw.ellipse([mx - 4, my - 4, mx + 4, my + 4], fill=RED)
    draw.text(
        (mx, my - 12),
        f"{stats['max_date']}  {stats['max']}",
        font=f_tiny, fill=RED, anchor="ms",
    )

    # x 轴
    ticks = 7
    for k in range(ticks):
        i = round(k * (n - 1) / (ticks - 1))
        x = x_at(i)
        draw.line([(x, bottom), (x, bottom + 4)], fill="#4a5365", width=1)
        anchor = "lt" if k == 0 else ("rt" if k == ticks - 1 else "mt")
        draw.text((x, bottom + 9), calendar[i].strftime("%Y-%m"), font=f_tiny, fill=MUTED, anchor=anchor)

    draw.line([(left, bottom), (right, bottom)], fill="#3a4352", width=1)
    draw.text((left, top - 18), "只", font=f_small, fill=MUTED)
    draw.text((left, height - 14), "观察池 = 过去 15 个交易日内出现过信号、且未满 15 天的唯一股票数", font=f_tiny, fill=MUTED)
    draw.text((width - 40, height - 14), "底背离确认 + 首次收回最后一个 zigzag 高点", font=f_tiny, fill=MUTED, anchor="ra")

    # 图例
    lx, ly = left, height - 38
    draw.line([(lx, ly), (lx + 18, ly)], fill=GOLD, width=2)
    draw.text((lx + 24, ly - 6), "每日 size", font=f_tiny, fill=MUTED)
    draw.line([(lx + 108, ly), (lx + 126, ly)], fill=BLUE, width=2)
    draw.text((lx + 132, ly - 6), "20日均线", font=f_tiny, fill=MUTED)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def write_report(out: Path, stats: dict, daily: pd.DataFrame, signals: pd.DataFrame, periods: pd.DataFrame) -> None:
    lines = [
        "# 观察池 size 回测",
        "",
        f"- 区间：{stats['start']} ~ {stats['end']}（{stats['trading_days']} 个交易日）",
        f"- 规则：底背离确认 + 首次收回最后一个 zigzag 高点后，观察 **{stats['hold_days']} 个交易日**；"
        "同一股票在观察期内再次出信号，不重复计数但顺延到期日。",
        f"- 股票池：当前仍在交易的 A 股 {stats['universe']} 只（未纳入已退市/历史 ST，存在幸存者偏差）。",
        f"- MACD 输入：{'log(close)' if stats.get('macd_log') else 'close'}。",
        "",
        "## 统计",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        f"| 均值 | {stats['mean']} |",
        f"| 中位数 | {stats['median']:.0f} |",
        f"| P10 / P90 | {stats['p10']} / {stats['p90']} |",
        f"| 最高 | {stats['max']}（{stats['max_date']}） |",
        f"| 最低 | {stats['min']}（{stats['min_date']}） |",
        f"| 当前 | {stats['current']} |",
        f"| 0 只的天数 | {stats['zero_days']} / {stats['trading_days']} |",
        f"| 出过信号的股票 | {stats['unique_signal_stocks']} |",
        f"| 信号总数 | {stats['total_signals']} |",
        "",
        "> 当前观察池 24 只，而 11-27 当日扫描只有 9 只：观察池会保留信号后 15 个交易日，"
        "11-09~11-17 的部分信号虽已跌破收回线，但仍在观察期内。",
        "",
        "## 分年度",
        "",
        "| 年份 | 均值 | 中位 | 最高 | 最高日期 | 最低 | 0只天数 |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for _, row in periods[periods["类型"] == "年度"].iterrows():
        lines.append(
            f"| {row['期间']} | {row['均值']} | {row['中位']:.0f} | {row['最高']} | "
            f"{row['最高日期']} | {row['最低']} | {row['0只天数']} |"
        )
    lines.extend([
        "",
        "## 分季度",
        "",
        "| 季度 | 均值 | 中位 | 最高 | 最高日期 | 最低 | 0只天数 |",
        "|---|---:|---:|---:|---|---:|---:|",
    ])
    for _, row in periods[periods["类型"] == "季度"].iterrows():
        lines.append(
            f"| {row['期间']} | {row['均值']} | {row['中位']:.0f} | {row['最高']} | "
            f"{row['最高日期']} | {row['最低']} | {row['0只天数']} |"
        )
    lines.extend([
        "",
        "## 输出",
        "",
        "- `watchlist_size.csv`：每日 size、当日新信号数、20 日均线",
        "- `watchlist_signals.csv`：所有历史信号明细",
        "- `watchlist_size.png`：每日 size 曲线",
        "",
        "## 口径与限制",
        "",
        "- 信号日取底分型确认后的**第一次**收盘站上顶分型；候选日先用历史底分型 + 最后 zigzag 高点预筛，"
        "再用当前 `evaluate` 在 320 根窗口上完整校验，避免未来数据。",
        "- 观察期按市场交易日计算，含信号日共 15 天，第 16 天移除。",
        "- 历史股票池用当前仍上市的股票，已退市/长期停牌/历史 ST 未纳入，size 会偏低，不能当成当时真实全市场宽度。",
        "- 回测只统计观察池数量，不含收益、止盈止损和仓位，不代表策略收益。",
    ])
    (out / "watchlist_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="观察池 size 3 年回测")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--start", default="2023-11-27")
    parser.add_argument("--end", default="2026-11-27")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fetch", action="store_true", help="先下载 5 年全市场日线")
    parser.add_argument("--macd-log", action="store_true", help="MACD 使用 log(close)")
    parser.add_argument("--divergence-mode", choices=["swing", "macd_hybrid"], default="swing")
    parser.add_argument("--last-rise-min", type=float, default=0.30)
    args = parser.parse_args()

    if args.fetch:
        from src.reversal_data import download_all, fetch_universe

        root = Path(args.root)
        root.mkdir(parents=True, exist_ok=True)
        universe = fetch_universe()
        universe.to_pickle(root / "universe.pkl")
        universe.to_csv(root / "universe.csv", index=False, encoding="utf-8-sig")
        stats = download_all(
            universe["code"].tolist(), root, "20220101", args.end.replace("-", ""),
            markets=dict(zip(universe["code"], universe["market"])),
            workers=args.workers, interval=0.03, min_bars=200,
        )
        print(stats)
        return 0

    run_backtest(
        Path(args.root),
        Path(args.out),
        pd.Timestamp(args.start),
        pd.Timestamp(args.end),
        args.workers,
        args.limit,
        args.macd_log,
        args.divergence_mode,
        args.last_rise_min,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
