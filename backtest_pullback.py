#!/usr/bin/env python3
"""回踩顶分型买入策略：5 日有效限价单，止损前低，止盈按 R 倍数。

信号来自 `out/watchlist_backtest/watchlist_signals.csv`：
- 信号日 = 底背离确认后第一次收盘站上最后一个 zigzag 高点；
- 信号日收盘后，在顶分型价位挂买单；
- 信号后第 1~5 个交易日有效，未成交撤单；
- 成交后止损 = 背离前低，止盈 = 入场价 + reward_ratio × (入场价 - 止损)；
- 默认最长持有 30 个交易日，到期按收盘平仓；
- 同一天止损和止盈都触及时，按止损先成交（保守）。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SIGNALS = ROOT / "out" / "watchlist_backtest" / "watchlist_signals.csv"
DATA_ROOT = ROOT / "data" / "reversal_3y"
OUT = ROOT / "out" / "pullback_backtest"

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FALLBACK = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
BG = "#0b0e13"
INK = "#e7e9ef"
MUTED = "#8a93a6"
GRID = "#202634"
GOLD = "#f0b90b"
RED = "#e05a5a"
GREEN = "#2ebd85"
BLUE = "#5b8cff"


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except Exception:  # noqa: BLE001
        return ImageFont.truetype(FALLBACK, size)


def _idx_of(dates: pd.Series, value) -> Optional[int]:
    hits = np.flatnonzero(dates.to_numpy() == pd.Timestamp(value))
    return int(hits[0]) if hits.size else None


def simulate(
    frame: pd.DataFrame,
    signal: pd.Series,
    entry_window: int = 5,
    max_hold: int = 30,
    reward_ratio: float = 1.5,
) -> dict:
    """单条信号模拟。返回 status: unfilled / invalid / open / closed。"""
    dates = pd.to_datetime(frame["date"])
    s = _idx_of(dates, signal["signal_date"])
    if s is None:
        return {"status": "no_data", "reason": "no_signal_bar"}
    n = len(frame)
    if s + entry_window >= n:
        return {"status": "no_data", "reason": "not_enough_forward_bars"}

    top = float(signal["top_price"])
    stop = float(signal["low_price"])
    if not (top > stop > 0):
        return {"status": "invalid", "reason": "bad_prices"}

    fill_idx = None
    for j in range(s + 1, s + entry_window + 1):
        if float(frame["low"].iloc[j]) <= top:
            fill_idx = j
            break
    if fill_idx is None:
        return {
            "status": "unfilled",
            "reason": "limit_not_touched",
            "expire_idx": s + entry_window,
            "expire_date": dates.iloc[s + entry_window].strftime("%Y-%m-%d"),
        }

    entry = min(float(frame["open"].iloc[fill_idx]), top)
    if entry <= stop:
        return {
            "status": "invalid",
            "reason": "gap_below_stop",
            "entry_date": dates.iloc[fill_idx].strftime("%Y-%m-%d"),
            "entry": entry,
        }

    target = entry + (entry - stop) * reward_ratio
    risk = entry - stop
    exit_idx = None
    exit_price = None
    reason = ""

    # 成交当天：先看止损，再看止盈（保守）
    if float(frame["low"].iloc[fill_idx]) <= stop:
        exit_idx = fill_idx
        exit_price = stop
        reason = "stop"
    elif float(frame["high"].iloc[fill_idx]) >= target:
        exit_idx = fill_idx
        exit_price = target
        reason = "target"

    if exit_idx is None:
        last = min(fill_idx + max_hold, n - 1)
        for j in range(fill_idx + 1, last + 1):
            op = float(frame["open"].iloc[j])
            low = float(frame["low"].iloc[j])
            high = float(frame["high"].iloc[j])
            if op <= stop:
                exit_idx, exit_price, reason = j, op, "stop_gap"
                break
            if low <= stop:
                exit_idx, exit_price, reason = j, stop, "stop"
                break
            if op >= target:
                exit_idx, exit_price, reason = j, op, "target_gap"
                break
            if high >= target:
                exit_idx, exit_price, reason = j, target, "target"
                break
        if exit_idx is None:
            if fill_idx + max_hold <= n - 1:
                exit_idx = fill_idx + max_hold
                exit_price = float(frame["close"].iloc[exit_idx])
                reason = "time"
            else:
                return {
                    "status": "open",
                    "reason": "no_exit_before_data_end",
                    "signal_date": signal["signal_date"],
                    "code": signal["code"],
                    "entry_date": dates.iloc[fill_idx].strftime("%Y-%m-%d"),
                    "entry": entry,
                    "stop": stop,
                    "target": target,
                }

    pnl = exit_price - entry
    r_multiple = pnl / risk if risk > 0 else np.nan
    return {
        "status": "closed",
        "reason": reason,
        "signal_date": signal["signal_date"],
        "code": signal["code"],
        "name": signal["name"],
        "entry_date": dates.iloc[fill_idx].strftime("%Y-%m-%d"),
        "exit_date": dates.iloc[exit_idx].strftime("%Y-%m-%d"),
        "entry": round(entry, 3),
        "stop": round(stop, 3),
        "target": round(target, 3),
        "exit": round(exit_price, 3),
        "risk_pct": round(risk / entry * 100, 2),
        "pnl_pct": round(pnl / entry * 100, 2),
        "r_multiple": round(float(r_multiple), 3),
        "days_held": int(exit_idx - fill_idx),
        "win": bool(pnl > 0),
        "fill_idx": fill_idx,
        "exit_idx": exit_idx,
    }


def run(
    signals_path: Path,
    data_root: Path,
    out: Path,
    entry_window: int = 5,
    max_hold: int = 30,
    reward_ratio: float = 1.5,
) -> dict:
    signals = pd.read_csv(signals_path, dtype={"code": str})
    signals["code"] = signals["code"].str.zfill(6)
    signals["signal_date"] = pd.to_datetime(signals["signal_date"])
    signals = signals.sort_values(["code", "signal_date"]).reset_index(drop=True)

    trades: list[dict] = []
    skipped = 0
    for code, group in signals.groupby("code"):
        path = data_root / "daily" / f"{code}.pkl"
        if not path.exists():
            for _, sig in group.iterrows():
                trades.append({
                    "status": "no_data", "reason": "no_cache",
                    "code": code, "name": sig["name"],
                    "signal_date": sig["signal_date"].strftime("%Y-%m-%d"),
                })
            continue
        frame = pd.read_pickle(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").reset_index(drop=True)
        busy_until = -1
        for _, sig in group.iterrows():
            s = _idx_of(frame["date"], sig["signal_date"])
            if s is None:
                continue
            if s <= busy_until:
                skipped += 1
                continue
            result = simulate(frame, sig, entry_window, max_hold, reward_ratio)
            result["code"] = code
            result["name"] = sig["name"]
            result["signal_date"] = sig["signal_date"].strftime("%Y-%m-%d")
            trades.append(result)
            if result["status"] == "unfilled":
                busy_until = int(result.get("expire_idx", s + entry_window))
            elif result["status"] in ("closed", "open"):
                busy_until = int(result.get("exit_idx", len(frame) - 1))

    df = pd.DataFrame(trades)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pullback_trades.csv", index=False, encoding="utf-8-sig")

    closed = df[df["status"] == "closed"].copy()
    valid = df[df["status"].isin(["closed", "unfilled", "invalid", "open"])].copy()
    filled = df[df["status"].isin(["closed", "open"])].copy()
    unfilled = int((df["status"] == "unfilled").sum())
    invalid = int((df["status"] == "invalid").sum())
    open_trades = int((df["status"] == "open").sum())
    no_data = int((df["status"] == "no_data").sum())

    wins = int((closed["r_multiple"] > 0).sum()) if len(closed) else 0
    losses = int((closed["r_multiple"] <= 0).sum()) if len(closed) else 0
    win_rate = wins / len(closed) if len(closed) else 0.0
    avg_r = float(closed["r_multiple"].mean()) if len(closed) else 0.0
    median_r = float(closed["r_multiple"].median()) if len(closed) else 0.0
    gross_win = float(closed.loc[closed["r_multiple"] > 0, "r_multiple"].sum())
    gross_loss = abs(float(closed.loc[closed["r_multiple"] <= 0, "r_multiple"].sum()))
    profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")
    fill_rate = len(filled) / len(valid) if len(valid) else 0.0

    by_year = []
    if len(closed):
        closed["year"] = pd.to_datetime(closed["signal_date"]).dt.year
        for year, group in closed.groupby("year"):
            by_year.append({
                "year": int(year),
                "trades": len(group),
                "wins": int((group["r_multiple"] > 0).sum()),
                "win_rate": round(float((group["r_multiple"] > 0).mean() * 100), 1),
                "avg_r": round(float(group["r_multiple"].mean()), 2),
            })

    stats = {
        "entry_window": entry_window,
        "max_hold": max_hold,
        "reward_ratio": reward_ratio,
        "signals": len(signals),
        "valid_signals": len(valid),
        "filled": len(filled),
        "unfilled": unfilled,
        "invalid": invalid,
        "open": open_trades,
        "no_data": no_data,
        "skipped_overlap": skipped,
        "fill_rate": round(fill_rate * 100, 1),
        "closed_trades": len(closed),
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate * 100, 1),
        "avg_r": round(avg_r, 3),
        "median_r": round(median_r, 3),
        "profit_factor": round(profit_factor, 2) if math.isfinite(profit_factor) else None,
        "target_hits": int((closed["reason"].isin(["target", "target_gap"])).sum()) if len(closed) else 0,
        "stop_hits": int((closed["reason"].isin(["stop", "stop_gap"])).sum()) if len(closed) else 0,
        "time_exits": int((closed["reason"] == "time").sum()) if len(closed) else 0,
        "avg_days_held": round(float(closed["days_held"].mean()), 1) if len(closed) else 0,
        "by_year": by_year,
    }
    (out / "pullback_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    render_chart(closed, by_year, stats, out / "pullback_winrate.png")
    write_report(out, stats, closed)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"输出: {out}")
    return stats


def render_chart(closed: pd.DataFrame, by_year: list, stats: dict, path: Path) -> None:
    width, height = 1500, 820
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    f_title, f_sub, f_small, f_tiny = _font(27), _font(15), _font(12), _font(10)
    draw.text((40, 28), "回踩顶分型买入 · 胜率回测", font=f_title, fill=INK)
    draw.text(
        (40, 68),
        f"5 日限价单 · 止损前低 · 止盈 1:{stats['reward_ratio']:g} · 最长 {stats['max_hold']} 日   "
        f"成交 {stats['filled']} / 有效信号 {stats['valid_signals']}   "
        f"胜率 {stats['win_rate']}%   平均 {stats['avg_r']:+.2f}R",
        font=f_sub, fill=MUTED,
    )

    # 左侧 R 分布
    left, right, top, bottom = 64, 760, 130, 700
    draw.text((left, 96), "R 分布（已平仓）", font=f_sub, fill=INK)
    if len(closed):
        bins = np.linspace(-2, 2, 33)
        values, edges = np.histogram(closed["r_multiple"].clip(-2, 2), bins=bins)
        vmax = max(1, int(values.max()))
        for i, value in enumerate(values):
            x1 = left + (right - left) * i / len(values)
            x2 = left + (right - left) * (i + 1) / len(values)
            h = (bottom - top) * value / vmax
            color = GREEN if edges[i] >= 0 else RED
            draw.rectangle([x1 + 1, bottom - h, x2 - 1, bottom], fill=color)
        draw.text((left, bottom + 10), "-2R", font=f_tiny, fill=MUTED)
        draw.text((right, bottom + 10), "+2R", font=f_tiny, fill=MUTED, anchor="ra")
        for line in (-1, 0, 1):
            x = left + (right - left) * (line + 2) / 4
            draw.line([(x, top), (x, bottom)], fill=GRID, width=1)
            draw.text((x, top - 6), f"{line:+d}R", font=f_tiny, fill=MUTED, anchor="ms")
    else:
        draw.text((left, top + 30), "没有已平仓交易", font=f_sub, fill=MUTED)

    # 右侧年度胜率
    bx, by, bw, bh = 860, 180, 560, 430
    draw.text((bx, 96), "分年度胜率", font=f_sub, fill=INK)
    if by_year:
        max_n = max(item["trades"] for item in by_year)
        slot = bw / max(1, len(by_year))
        for i, item in enumerate(by_year):
            x = bx + i * slot + slot * 0.15
            bar_w = slot * 0.7
            h = bh * item["win_rate"] / 100
            draw.rectangle([x, by + bh - h, x + bar_w, by + bh], fill=GOLD)
            draw.text((x + bar_w / 2, by + bh - h - 8), f"{item['win_rate']:.0f}%",
                      font=f_small, fill=INK, anchor="ms")
            draw.text((x + bar_w / 2, by + bh + 8), f"{item['year']}",
                      font=f_small, fill=MUTED, anchor="mt")
            draw.text((x + bar_w / 2, by + bh + 26), f"{item['trades']} 笔",
                      font=f_tiny, fill=MUTED, anchor="mt")
        for k in range(5):
            y = by + bh * (1 - k / 4)
            draw.line([(bx, y), (bx + bw, y)], fill=GRID, width=1)
            draw.text((bx - 8, y), f"{k * 25}%", font=f_tiny, fill=MUTED, anchor="rm")
    else:
        draw.text((bx, by + 40), "没有已平仓交易", font=f_sub, fill=MUTED)

    # 底部摘要
    summary = (
        f"目标止盈 {stats['target_hits']} 笔 · 止损 {stats['stop_hits']} 笔 · "
        f"时间退出 {stats['time_exits']} 笔 · 未成交 {stats['unfilled']} 笔 · "
        f"盈亏比 {stats['profit_factor'] if stats['profit_factor'] is not None else '∞'}"
    )
    draw.text((40, height - 38), summary, font=f_small, fill=MUTED)
    draw.text((width - 40, height - 38), "仅统计已平仓；同日止损优先", font=f_tiny, fill=MUTED, anchor="ra")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def write_report(out: Path, stats: dict, closed: pd.DataFrame) -> None:
    lines = [
        "# 回踩顶分型买入 · 胜率回测",
        "",
        "## 规则",
        "",
        "- 信号日收盘后，在顶分型价位挂限价买单；",
        f"- 信号后第 1~{stats['entry_window']} 个交易日有效，未成交撤单；",
        f"- 止损 = 背离前低；止盈 = 入场价 + {stats['reward_ratio']:g} × (入场价 - 止损)，即 1:{stats['reward_ratio']:g}；",
        f"- 最长持有 {stats['max_hold']} 个交易日，到期按收盘平仓；",
        "- 同一天止损和止盈都触及时，按止损先成交（保守）；跳空用开盘价成交。",
        "",
        "## 结果",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        f"| 有效信号 | {stats['valid_signals']} |",
        f"| 成交 | {stats['filled']}（成交率 {stats['fill_rate']}%） |",
        f"| 未成交撤单 | {stats['unfilled']} |",
        f"| 已平仓 | {stats['closed_trades']} |",
        f"| 胜 / 负 | {stats['wins']} / {stats['losses']} |",
        f"| **胜率** | **{stats['win_rate']}%** |",
        f"| 平均 R | {stats['avg_r']:+.2f} |",
        f"| 中位 R | {stats['median_r']:+.2f} |",
        f"| 盈亏比 | {stats['profit_factor'] if stats['profit_factor'] is not None else '∞'} |",
        f"| 止盈 / 止损 / 时间退出 | {stats['target_hits']} / {stats['stop_hits']} / {stats['time_exits']} |",
        f"| 平均持有天数 | {stats['avg_days_held']} |",
        "",
        "## 分年度",
        "",
        "| 年份 | 笔数 | 胜率 | 平均 R |",
        "|---|---:|---:|---:|",
    ]
    for item in stats["by_year"]:
        lines.append(f"| {item['year']} | {item['trades']} | {item['win_rate']}% | {item['avg_r']:+.2f} |")
    lines.extend([
        "",
        "## 口径与限制",
        "",
        "- 信号来自 `out/watchlist_backtest/watchlist_signals.csv`，只统计有足够后续数据的信号；",
        "- 同一股票在持仓/挂单期间不重复开仓，重叠信号跳过；",
        "- 未计交易成本、印花税、滑点；实际胜率和 R 会更低；",
        f"- 1:{stats['reward_ratio']:g} 止盈是固定 R 规则，时间退出可能产生小幅盈利/亏损。",
    ])
    (out / "pullback_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="回踩顶分型买入胜率回测")
    parser.add_argument("--signals", default=str(SIGNALS))
    parser.add_argument("--data", default=str(DATA_ROOT))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--entry-window", type=int, default=5)
    parser.add_argument("--max-hold", type=int, default=30)
    parser.add_argument("--reward-ratio", type=float, default=1.5)
    args = parser.parse_args()
    run(
        Path(args.signals), Path(args.data), Path(args.out),
        args.entry_window, args.max_hold, args.reward_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
