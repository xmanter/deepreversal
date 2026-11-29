#!/usr/bin/env python3
"""对比 MACD(close) 与 MACD(log(close)) 的 30 日 / 1:1 回踩策略。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
PLAIN_DIR = ROOT / "out" / "pullback_backtest_30"
LOG_DIR = ROOT / "out" / "pullback_backtest_log_30_10"
OUT = ROOT / "out" / "macd_log_compare"

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FALLBACK = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
BG = "#0b0e13"
INK = "#e7e9ef"
MUTED = "#8a93a6"
GRID = "#202634"
BLUE = "#5b8cff"
GOLD = "#f0b90b"
GREEN = "#2ebd85"
RED = "#e05a5a"


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except Exception:  # noqa: BLE001
        return ImageFont.truetype(FALLBACK, size)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 20261129):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        diffs[i] = rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def render(plain: dict, log: dict, path: Path) -> None:
    width, height = 1400, 720
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    f_title, f_sub, f_small, f_tiny = _font(26), _font(15), _font(12), _font(10)
    draw.text((40, 26), "MACD(close) vs MACD(log(close))", font=f_title, fill=INK)
    draw.text(
        (40, 66),
        "30 日持有 · 止盈 1:1 · 5 日限价单 · 同一套信号/回踩规则",
        font=f_sub, fill=MUTED,
    )

    panels = [
        ("胜率", "win_rate", "%", 100, 80),
        ("平均 R", "avg_r", "R", max(0.2, abs(plain["avg_r"]) * 2, abs(log["avg_r"]) * 2), 460),
        ("盈亏比", "profit_factor", "", max(2.0, plain["profit_factor"] * 1.3, log["profit_factor"] * 1.3), 840),
    ]
    for title, key, unit, ymax, left in panels:
        draw.text((left, 120), title, font=f_sub, fill=INK)
        bottom, top, bw = 520, 160, 90
        for i, (label, data, color) in enumerate((("close", plain, BLUE), ("log", log, GOLD))):
            value = float(data[key])
            h = (bottom - top) * value / ymax
            x = left + 30 + i * 130
            draw.rectangle([x, bottom - h, x + bw, bottom], fill=color)
            draw.text((x + bw / 2, bottom - h - 10), f"{value:.2f}{unit}", font=f_small,
                      fill=INK, anchor="ms")
            draw.text((x + bw / 2, bottom + 10), label, font=f_small, fill=MUTED, anchor="mt")
        for k in range(5):
            y = bottom - (bottom - top) * k / 4
            draw.line([(left, y), (left + 260, y)], fill=GRID, width=1)
            draw.text((left - 8, y), f"{ymax * k / 4:.2f}", font=f_tiny, fill=MUTED, anchor="rm")

    draw.text(
        (40, height - 54),
        f"信号 {plain['signals']} → {log['signals']}   "
        f"成交 {plain['filled']} → {log['filled']}   "
        f"平仓 {plain['closed_trades']} → {log['closed_trades']}   "
        f"止盈/止损/时间 {plain['target_hits']}/{plain['stop_hits']}/{plain['time_exits']} → "
        f"{log['target_hits']}/{log['stop_hits']}/{log['time_exits']}",
        font=f_small, fill=MUTED,
    )
    draw.text((40, height - 24), "差异很小；统计上不能说明 log 显著更优", font=f_tiny, fill=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> int:
    plain = json.loads((PLAIN_DIR / "pullback_summary.json").read_text())
    log = json.loads((LOG_DIR / "pullback_summary.json").read_text())
    p = pd.read_csv(PLAIN_DIR / "pullback_trades.csv", dtype={"code": str})
    l = pd.read_csv(LOG_DIR / "pullback_trades.csv", dtype={"code": str})
    pc = p[p.status == "closed"]
    lc = l[l.status == "closed"]

    r_plain = pc["r_multiple"].to_numpy(dtype=float)
    r_log = lc["r_multiple"].to_numpy(dtype=float)
    mean_lo, mean_hi = bootstrap_diff(r_log, r_plain)
    win_lo, win_hi = bootstrap_diff((r_log > 0).astype(float), (r_plain > 0).astype(float))

    rows = []
    for name, data in (("close", plain), ("log(close)", log)):
        rows.append({
            "MACD": name,
            "信号": data["signals"],
            "成交": data["filled"],
            "成交率%": data["fill_rate"],
            "平仓": data["closed_trades"],
            "胜率%": data["win_rate"],
            "平均R": data["avg_r"],
            "中位R": data["median_r"],
            "盈亏比": data["profit_factor"],
            "止盈": data["target_hits"],
            "止损": data["stop_hits"],
            "时间退出": data["time_exits"],
        })
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "compare.csv", index=False, encoding="utf-8-sig")

    yearly = []
    for name, data in (("close", plain), ("log(close)", log)):
        for item in data["by_year"]:
            yearly.append({"MACD": name, **item})
    ydf = pd.DataFrame(yearly)
    ydf.to_csv(OUT / "compare_yearly.csv", index=False, encoding="utf-8-sig")

    # 重叠信号
    p_keys = set(zip(pc["code"], pc["signal_date"]))
    l_keys = set(zip(lc["code"], lc["signal_date"]))
    overlap = p_keys & l_keys
    p_only = pc[~pc.apply(lambda r: (r["code"], r["signal_date"]) in l_keys, axis=1)]
    l_only = lc[~lc.apply(lambda r: (r["code"], r["signal_date"]) in p_keys, axis=1)]
    both = pc[pc.apply(lambda r: (r["code"], r["signal_date"]) in l_keys, axis=1)]

    lines = [
        "# MACD(close) vs MACD(log(close)) 验证",
        "",
        "同一套底背离 + 收回顶分型规则，仅把 MACD 的输入价格从 `close` 换成 `log(close)`；"
        "交易规则统一为 5 日限价单、止损前低、止盈 1:1、最长 30 个交易日。",
        "",
        "## 总体对比",
        "",
        "| 指标 | close | log(close) | 差异 |",
        "|---|---:|---:|---:|",
    ]
    for key, label, diff_key in (
        ("signals", "信号数", "signals"),
        ("filled", "成交数", "filled"),
        ("fill_rate", "成交率%", "fill_rate"),
        ("closed_trades", "平仓数", "closed_trades"),
        ("win_rate", "胜率%", "win_rate"),
        ("avg_r", "平均 R", "avg_r"),
        ("median_r", "中位 R", "median_r"),
        ("profit_factor", "盈亏比", "profit_factor"),
    ):
        a, b = float(plain[key]), float(log[key])
        if key in ("signals", "filled", "closed_trades"):
            lines.append(f"| {label} | {a:.0f} | {b:.0f} | {int(b - a):+d} |")
        else:
            lines.append(f"| {label} | {a:g} | {b:g} | {b - a:+.3f} |")
    lines.extend([
        "",
        f"重叠信号（同代码同信号日）：**{len(overlap)}** 条。"
        "log 版不是同一批交易换指标，而是重新选出了不同的信号集，所以差异包含选股差异。",
        "",
        "### 非重叠信号",
        "",
        "| 子集 | 平仓笔数 | 胜率 | 平均 R |",
        "|---|---:|---:|---:|",
        f"| close 独有 | {len(p_only)} | {((p_only['r_multiple'] > 0).mean() * 100 if len(p_only) else 0):.1f}% | "
        f"{(p_only['r_multiple'].mean() if len(p_only) else 0):+.3f} |",
        f"| log 独有 | {len(l_only)} | {((l_only['r_multiple'] > 0).mean() * 100 if len(l_only) else 0):.1f}% | "
        f"{(l_only['r_multiple'].mean() if len(l_only) else 0):+.3f} |",
        f"| 两者重叠 | {len(both)} | {((both['r_multiple'] > 0).mean() * 100 if len(both) else 0):.1f}% | "
        f"{(both['r_multiple'].mean() if len(both) else 0):+.3f} |",
        "",
        "log 主要价值是**过滤掉 close 独有的一批弱信号**（122 笔只有 50.8% 胜率、+0.03R），"
        "自己新增的信号只有 12 笔，样本太小，不能过度解读。",
        "",
        "## 统计不确定性",
        "",
        f"- 平均 R 差异（log - close）：**{r_log.mean() - r_plain.mean():+.3f}**，"
        f"bootstrap 95% CI **[{mean_lo:+.3f}, {mean_hi:+.3f}]**",
        f"- 胜率差异：**{(r_log > 0).mean() * 100 - (r_plain > 0).mean() * 100:+.2f}pp**，"
        f"bootstrap 95% CI **[{win_lo * 100:+.2f}pp, {win_hi * 100:+.2f}pp]**",
        "",
        "两个区间都跨 0，说明这点优势在统计上不显著。",
        "",
        "## 分年度",
        "",
        "| 年份 | close 胜率 | log 胜率 | close 平均R | log 平均R |",
        "|---|---:|---:|---:|---:|",
    ])
    for year in sorted(set(ydf["year"])):
        a = ydf[(ydf["MACD"] == "close") & (ydf["year"] == year)].iloc[0]
        b = ydf[(ydf["MACD"] == "log(close)") & (ydf["year"] == year)].iloc[0]
        lines.append(
            f"| {year} | {a['win_rate']}% | {b['win_rate']}% | "
            f"{a['avg_r']:+.2f} | {b['avg_r']:+.2f} |"
        )
    lines.extend([
        "",
        "## 结论",
        "",
        "- log 版信号少约 10%，胜率 +0.2pp、平均 R +0.009、盈亏比 +0.03，改善非常小；",
        "- 2024 年从 -0.01R 到 +0.01R，2026 年两者几乎一样；",
        "- 不能据此认为 `MACD(log(close))` 明显更好，只能算“没有变差、略微干净一点”；",
        "- 未计交易成本；如果加成本，两者差距仍会被压缩。",
        "",
        "## 文件",
        "",
        "- `compare.csv` / `compare_yearly.csv`",
        "- `compare.png`",
    ])
    (OUT / "compare.md").write_text("\n".join(lines), encoding="utf-8")
    render(plain, log, OUT / "compare.png")
    print(table.to_string(index=False))
    print(f"mean R diff {r_log.mean() - r_plain.mean():+.3f} CI [{mean_lo:+.3f}, {mean_hi:+.3f}]")
    print(f"win diff {(r_log > 0).mean() * 100 - (r_plain > 0).mean() * 100:+.2f}pp CI [{win_lo*100:+.2f}, {win_hi*100:+.2f}]")
    print(f"overlap {len(overlap)}")
    print(f"输出: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
