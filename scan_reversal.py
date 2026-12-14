#!/usr/bin/env python3
"""底部背离反转策略：全市场扫描 CLI。

用法：
    python scan_reversal.py fetch          # 更新全 A 股日线缓存
    python scan_reversal.py scan           # 扫描并输出报告
    python scan_reversal.py show 000050    # 单只股票明细
    python scan_reversal.py chart 000050   # 生成 SVG 图

策略定义见 docs/models/底部背离反转.md。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.reversal import (  # noqa: E402
    ReversalConfig,
    Signal,
    TrendInfo,
    add_indicators,
    atr_zigzag,
    evaluate,
)
from src.reversal_chart import render_chart  # noqa: E402
from src.reversal_data import (  # noqa: E402
    download_all,
    fetch_universe,
    load_cache,
)

DATA = ROOT / "data" / "reversal"
OUT = ROOT / "out" / "reversal"

STAGE_ORDER = [
    "bars", "data", "price", "amount",
    "trend", "ll", "divergence",
    "fractal", "fractal_break", "top",
    "reclaim_pending", "reclaim", "reclaim_age", "pass",
]

STAGE_LABEL = {
    "trend": "H0 之后的摆动高低点依次下移",
    "ll": "最新低点创新低（LL）",
    "divergence": "连续 MACD 底背离",
    "fractal": "最新低点出现底分型",
    "fractal_break": "底分型后未再破低",
    "top": "找到上一个有效顶分型",
    "reclaim_pending": "底分型已确认、尚未收回（观察池）",
    "reclaim": "收盘收回顶分型且为首次收回",
    "reclaim_age": "收回时间不过久",
    "pass": "输出",
}


# ------------------------------------------------------------------ 数据


def build_meta(root: Path = DATA) -> pd.DataFrame:
    """扫描缓存，生成每只股票的元信息（日期范围/根数/最新价）。"""
    rows = []
    for path in sorted((root / "daily").glob("*.pkl")):
        code = path.stem
        try:
            frame = pd.read_pickle(path)
        except Exception:  # noqa: BLE001
            continue
        if frame.empty:
            continue
        dates = pd.to_datetime(frame["date"])
        rows.append({
            "code": code,
            "name": "",
            "first_date": dates.min(),
            "last_date": dates.max(),
            "bars": len(frame),
            "last_close": float(frame["close"].iloc[-1]),
            "last_amount": float(frame["amount"].iloc[-1]) if "amount" in frame else 0.0,
            "last_volume": float(frame["volume"].iloc[-1]) if "volume" in frame else 0.0,
        })
    meta = pd.DataFrame(rows)
    if not meta.empty:
        meta = meta.sort_values("code").reset_index(drop=True)
        meta.to_csv(root / "meta.csv", index=False, encoding="utf-8-sig")
    return meta


def load_meta(root: Path = DATA) -> pd.DataFrame:
    path = root / "meta.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"code": str})
    return build_meta(root)


def load_universe(root: Path = DATA) -> pd.DataFrame:
    path = root / "universe.pkl"
    if path.exists():
        frame = pd.read_pickle(path)
    else:
        frame = fetch_universe()
        frame.to_pickle(path)
        frame.to_csv(root / "universe.csv", index=False, encoding="utf-8-sig")
    frame["code"] = frame["code"].astype(str).str.zfill(6)
    return frame


def market_date(meta: pd.DataFrame) -> pd.Timestamp:
    counts = meta["last_date"].value_counts()
    return pd.Timestamp(counts.index[0])


# ------------------------------------------------------------------ 扫描


def _stage_at_least(stage: str, threshold: str) -> bool:
    try:
        return STAGE_ORDER.index(stage) >= STAGE_ORDER.index(threshold)
    except ValueError:
        return False


def scan(
    cfg: ReversalConfig,
    root: Path = DATA,
    out_dir: Path = OUT,
    limit: Optional[int] = None,
    include_st: bool = False,
    progress: bool = True,
) -> tuple[List[Signal], List[dict], dict]:
    universe = load_universe(root).set_index("code")
    meta = load_meta(root)
    mdate = market_date(meta)
    meta = meta.set_index("code")

    # 先按元信息过滤，避免读 5000 个文件后再淘汰
    eligible: List[str] = []
    filtered = Counter()
    for code, row in meta.iterrows():
        name = str(universe.loc[code, "name"]) if code in universe.index else ""
        if not include_st and ("ST" in name.upper() or "退" in name):
            filtered["st"] += 1
            continue
        if pd.Timestamp(row["last_date"]) < mdate - pd.Timedelta(days=4):
            filtered["suspended"] += 1
            continue
        if int(row["bars"]) < cfg.min_bars:
            filtered["bars"] += 1
            continue
        if float(row["last_close"]) < cfg.min_price:
            filtered["price"] += 1
            continue
        if float(row.get("last_volume", 0)) <= 0:
            filtered["suspended"] += 1
            continue
        eligible.append(code)
    if limit:
        eligible = eligible[:limit]

    signals: List[Signal] = []
    diags: List[dict] = []
    stage_counts: Counter = Counter()
    t0 = time.time()
    for i, code in enumerate(eligible, 1):
        frame = load_cache(code, root)
        name = str(universe.loc[code, "name"]) if code in universe.index else ""
        signal, diag = evaluate(frame, cfg, code=code, name=name)
        diag["name"] = name
        diags.append(diag)
        stage_counts[diag["stage"]] += 1
        if signal:
            signals.append(signal)
        if progress and (i % 1000 == 0 or i == len(eligible)):
            print(
                f"  扫描 {i}/{len(eligible)}  "
                f"趋势={stage_counts.get('trend', 0)}  "
                f"背离={stage_counts.get('divergence', 0)}  "
                f"信号={len(signals)}  "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )

    signals.sort(key=lambda s: (-s.divergence_count, s.reclaim_age, s.low_age, -s.drawdown))
    stats = {
        "market_date": mdate,
        "universe": len(universe),
        "cached": len(meta),
        "eligible": len(eligible),
        "filtered": dict(filtered),
        "stage_counts": dict(stage_counts),
        "seconds": round(time.time() - t0, 1),
    }
    return signals, diags, stats


# ------------------------------------------------------------------ 输出


def signal_row(s: Signal) -> dict:
    return {
        "代码": s.code,
        "名称": s.name,
        "日期": s.date.strftime("%Y-%m-%d"),
        "收盘": round(s.close, 3),
        "涨跌幅%": round(s.pct_chg, 2) if pd.notna(s.pct_chg) else None,
        "成交额亿": round(s.amount / 1e8, 2) if pd.notna(s.amount) else None,
        "背离档": "A" if s.divergence_count >= 2 else "B",
        "连续背离次数": s.divergence_count,
        "H0日期": s.h0_date.strftime("%Y-%m-%d"),
        "H0价格": round(s.h0_price, 2),
        "H0回撤%": round(s.drawdown * 100, 1),
        "摆动高点数": s.swing_highs,
        "摆动低点数": s.swing_lows,
        "最新低点日期": s.low_date.strftime("%Y-%m-%d"),
        "最新低点": round(s.low_price, 2),
        "低点距今": s.low_age,
        "HIST低点": round(s.hist, 4),
        "HIST日期": s.hist_date.strftime("%Y-%m-%d"),
        "前次HIST": round(s.prev_hist, 4),
        "DIF": round(s.dif, 4),
        "底分型日期": s.bottom_date.strftime("%Y-%m-%d"),
        "底分型确认": s.bottom_confirm_date.strftime("%Y-%m-%d"),
        "顶分型日期": s.top_date.strftime("%Y-%m-%d"),
        "顶分型价格": round(s.top_price, 2),
        "收回日期": s.reclaim_date.strftime("%Y-%m-%d"),
        "收回距今": s.reclaim_age,
        "低点到收回": s.low_to_reclaim,
        "低点反弹%": round(s.rebound_from_low * 100, 1),
        "止损参考": round(s.stop_price, 2),
        "距止损%": round((s.close - s.stop_price) / s.close * 100, 1) if s.close else None,
    }


def funnel_rows(stats: dict) -> List[dict]:
    counts = stats["stage_counts"]
    filtered = stats["filtered"]

    after_cache = stats["cached"]
    after_st = after_cache - filtered.get("st", 0)
    after_susp = after_st - filtered.get("suspended", 0)
    eligible = stats["eligible"]

    after_trend = eligible - counts.get("trend", 0) - counts.get("bars", 0) \
        - counts.get("data", 0) - counts.get("price", 0) - counts.get("amount", 0)
    after_ll = after_trend - counts.get("ll", 0)
    after_div = after_ll - counts.get("divergence", 0)
    after_fractal = after_div - counts.get("fractal", 0) - counts.get("fractal_break", 0)
    after_top = after_fractal - counts.get("top", 0)
    after_reclaim = after_top - counts.get("reclaim", 0) - counts.get("reclaim_age", 0) - counts.get("reclaim_pending", 0)

    return [
        {"阶段": "全 A 股列表", "数量": stats["universe"], "淘汰": None},
        {"阶段": "有本地日线缓存", "数量": after_cache,
         "淘汰": stats["universe"] - after_cache},
        {"阶段": "排除 ST / 退市", "数量": after_st,
         "淘汰": filtered.get("st", 0)},
        {"阶段": "排除停牌 / 数据过期", "数量": after_susp,
         "淘汰": filtered.get("suspended", 0)},
        {"阶段": "K 线≥min_bars 且价格有效", "数量": eligible,
         "淘汰": filtered.get("bars", 0) + filtered.get("price", 0)},
        {"阶段": "① 最近一年存在下跌结构 H0", "数量": after_trend,
         "淘汰": counts.get("trend", 0)},
        {"阶段": "② 最新低点创 LL", "数量": after_ll,
         "淘汰": counts.get("ll", 0)},
        {"阶段": "③ 连续 MACD 底背离", "数量": after_div,
         "淘汰": counts.get("divergence", 0)},
        {"阶段": "④ 低点出现底分型", "数量": after_fractal,
         "淘汰": counts.get("fractal", 0) + counts.get("fractal_break", 0)},
        {"阶段": "⑤ 找到上一个顶分型", "数量": after_top,
         "淘汰": counts.get("top", 0)},
        {"阶段": "⑥ 首次收回且不过旧", "数量": after_reclaim,
         "淘汰": counts.get("reclaim", 0) + counts.get("reclaim_age", 0)},
        {"阶段": "其中：底分型已确认、尚未收回", "数量": counts.get("reclaim_pending", 0),
         "淘汰": None},
        {"阶段": "✅ 输出", "数量": counts.get("pass", 0), "淘汰": None},
    ]


def write_outputs(
    signals: List[Signal],
    diags: List[dict],
    stats: dict,
    cfg: ReversalConfig,
    out_dir: Path = OUT,
    charts: str = "a",
) -> Path:
    mdate = pd.Timestamp(stats["market_date"]).strftime("%Y-%m-%d")
    target = out_dir / mdate
    target.mkdir(parents=True, exist_ok=True)

    rows = [signal_row(s) for s in signals]
    frame = pd.DataFrame(rows)
    frame.to_csv(target / "signals.csv", index=False, encoding="utf-8-sig")

    # 图表：A 档默认全部画，B 档可选
    chart_dir = target / "charts"
    pivots_map = {d.get("code"): d.get("pivots") for d in diags}
    charted: List[Signal] = []
    if charts != "none":
        selected = [
            s for s in signals
            if charts == "all" or s.divergence_count >= 2
        ]
        for s in selected:
            source = load_cache(s.code)
            if source.empty:
                continue
            try:
                render_chart(
                    source, s, cfg, chart_dir / f"{s.code}.png",
                    pivots=pivots_map.get(s.code),
                )
                charted.append(s)
            except Exception as exc:  # noqa: BLE001
                print(f"  图表失败 {s.code}: {exc}")

    if charted:
        keep = {s.code for s in charted}
        for old in chart_dir.glob("*.png"):
            if old.stem not in keep:
                old.unlink()
        html = [
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>",
            f"<title>底部背离反转 · {mdate}</title>",
            "<style>body{font-family:-apple-system,'PingFang SC',sans-serif;"
            "margin:24px;background:#fafafa;color:#222}h1{font-size:22px}"
            "table{border-collapse:collapse;margin:12px 0 24px;font-size:13px}"
            "td,th{border:1px solid #ddd;padding:5px 8px;text-align:left}"
            "th{background:#f0f2f5}.card{background:white;border:1px solid #e5e7eb;"
            "margin:18px 0;padding:12px;border-radius:8px}img{max-width:100%;height:auto}"
            "</style></head><body>",
            f"<h1>底部背离反转 · {mdate} · {len(charted)} 张图</h1>",
            "<table><tr><th>代码</th><th>名称</th><th>收盘</th><th>背离</th>"
            "<th>H0</th><th>低点</th><th>顶分型</th><th>收回</th></tr>",
        ]
        for s in charted:
            html.append(
                f"<tr><td>{s.code}</td><td>{s.name}</td><td>{s.close:.2f}</td>"
                f"<td>{s.divergence_count}</td><td>{s.h0_date:%m-%d}</td>"
                f"<td>{s.low_date:%m-%d} {s.low_price:.2f}</td>"
                f"<td>{s.top_date:%m-%d} {s.top_price:.2f}</td>"
                f"<td>{s.reclaim_date:%m-%d}</td></tr>"
            )
        html.append("</table>")
        for s in charted:
            html.append(
                f"<div class='card'><h2>{s.code} {s.name}</h2>"
                f"<img src='{s.code}.png' alt='{s.code}'></div>"
            )
        html.append("</body></html>")
        (chart_dir / "index.html").write_text("\n".join(html), encoding="utf-8")

    # 全部诊断（不含 dataclass 对象）
    diag_rows = []
    for d in diags:
        diag_rows.append({
            "code": d.get("code"),
            "name": d.get("name"),
            "stage": d.get("stage"),
            "reason": d.get("reason"),
            "h0_date": d.get("h0_date"),
            "h0_price": d.get("h0_price"),
            "drawdown": d.get("drawdown"),
            "low_date": d.get("low_date"),
            "low_price": d.get("low_price"),
            "low_age": d.get("low_age"),
            "divergence_count": d.get("divergence_count"),
        })
    pd.DataFrame(diag_rows).to_csv(
        target / "diagnostics.csv", index=False, encoding="utf-8-sig"
    )

    funnel = pd.DataFrame(funnel_rows(stats))
    funnel.to_csv(target / "funnel.csv", index=False, encoding="utf-8-sig")
    (target / "stats.json").write_text(
        json.dumps(
            {
                **stats,
                "market_date": mdate,
                "config": asdict(cfg),
                "signals": len(signals),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # 报告
    lines: List[str] = []
    lines.append(f"# 底部背离反转扫描 · {mdate}\n")
    lines.append(
        "> 规则：最近一年识别局部高点 H0 → H0 之后摆动高低点依次下移 → "
        "价格创新低而 MACD HIST(DIF-DEA) 不创新低 → 底分型 → 收盘收回上一个顶分型。\n"
    )
    lines.append("## 参数\n")
    lines.append("| 参数 | 值 |\n|---|---|")
    for key in (
        "lookback_days", "recent_days", "zigzag_atr", "zigzag_min_pct",
        "min_lower_highs", "min_lower_lows", "min_drawdown",
        "macd_half_window", "min_divergences", "max_signal_age", "divergence_mode", "zhongshu_filter",
        "max_days_low_to_reclaim", "top_min_prom_atr", "top_min_prom_pct",
    ):
        if hasattr(cfg, key):
            lines.append(f"| {key} | {getattr(cfg, key)} |")
    lines.append("")

    lines.append("## 漏斗\n")
    lines.append("| 阶段 | 数量 | 淘汰 |\n|---|---:|---:|")
    for row in funnel_rows(stats):
        lines.append(
            f"| {row['阶段']} | {row['数量']} | "
            f"{'' if row['淘汰'] is None else row['淘汰']} |"
        )
    lines.append("")

    lines.append(f"## 结果：{len(signals)} 只\n")
    if not signals:
        lines.append("当前没有满足全部条件的股票。可以放宽 `--min-divergences 1`、"
                     "`--max-signal-age` 或 `--max-days-low-to-reclaim` 再看。\n")
    else:
        strong = [s for s in signals if s.divergence_count >= 2]
        weak = [s for s in signals if s.divergence_count < 2]
        groups = [("连续背离 ≥2 次", strong)]
        if weak:
            groups.append(("仅 1 次背离（需放宽 --min-divergences 1 才会出现）", weak))
        for title, group in groups:
            lines.append(f"### {title}（{len(group)} 只）\n")
            if not group:
                lines.append("无。\n")
                continue
            lines.append(
                "| 代码 | 名称 | 收盘 | 涨跌% | H0 | 回撤 | 低点 | 低点距今 | 背离 | "
                "顶分型 | 收回 | 低点→收回 | 反弹% | 距止损% |"
            )
            lines.append(
                "|---|---|---:|---:|---|---:|---|---:|---:|---|---|---:|---:|---:|"
            )
            for s in group:
                lines.append(
                    f"| {s.code} | {s.name} | {s.close:.2f} | "
                    f"{s.pct_chg:+.2f} | {s.h0_date:%m-%d} {s.h0_price:.2f} | "
                    f"{s.drawdown:.0%} | {s.low_date:%m-%d} {s.low_price:.2f} | "
                    f"{s.low_age} | {s.divergence_count} | "
                    f"{s.top_date:%m-%d} {s.top_price:.2f} | {s.reclaim_date:%m-%d} | "
                    f"{s.low_to_reclaim} | {s.rebound_from_low:.1%} | "
                    f"{(s.close - s.stop_price) / s.close:.1%} |"
                )
            lines.append("")

    if charted:
        lines.append("## 走势图\n")
        lines.append("图表文件在 `charts/`，也可以直接打开 `charts/index.html`。\n")
        for s in charted:
            lines.append(f"### {s.code} {s.name}\n")
            lines.append(f"![{s.code}](charts/{s.code}.png)\n")

    lines.append("## 个股明细\n")
    for s in signals:
        lines.append(f"### {s.code} {s.name}\n")
        lines.append(
            f"- 局部高点 H0：{s.h0_date:%Y-%m-%d}，{s.h0_price:.2f}；"
            f"到最新低点回撤 {s.drawdown:.1%}；H0 后 {s.swing_highs} 个更低高点、"
            f"{s.swing_lows} 个更低低点。"
        )
        lines.append(
            f"- 最新低点：{s.low_date:%Y-%m-%d}，{s.low_price:.2f}（距今 {s.low_age} 个交易日）。"
        )
        lines.append(
            f"- MACD：低点 ±{cfg.macd_half_window} 日 HIST 最小值 {s.hist:.4f}"
            f"（{s.hist_date:%Y-%m-%d}），前一个低点为 {s.prev_hist:.4f}"
            f"（{s.prev_hist_date:%Y-%m-%d}）；连续背离 {s.divergence_count} 次。"
        )
        for pair in s.divergences:
            if pair.is_divergence:
                lines.append(
                    f"  - {pair.prev_low.price:.2f} → {pair.low.price:.2f}："
                    f"HIST {pair.prev_hist:.4f} → {pair.hist:.4f}（底背离）"
                )
        lines.append(
            f"- 底分型：{s.bottom_date:%Y-%m-%d}，确认于 {s.bottom_confirm_date:%Y-%m-%d}。"
        )
        lines.append(
            f"- 上一个顶分型：{s.top_date:%Y-%m-%d}，{s.top_price:.2f}；"
            f"首次收回于 {s.reclaim_date:%Y-%m-%d}（低点后 {s.low_to_reclaim} 个交易日），"
            f"距今 {s.reclaim_age} 天。"
        )
        lines.append(
            f"- 现价 {s.close:.2f}，低点反弹 {s.rebound_from_low:.1%}；"
            f"止损参考 {s.stop_price:.2f}（低点），距现价 {(s.close - s.stop_price) / s.close:.1%}。"
        )
        lines.append("")

    lines.append("## 口径与限制\n")
    lines.append(
        "- MACD 用全量历史做 EMA 预热，只取最近 60 个交易日附近的数值判断背离；"
        "不是只用 60 根 K 线从零算 MACD。\n"
        "- HIST 按你的口径 = DIF - DEA（未乘 2，乘 2 不改变大小关系）。\n"
        "- zigzag 的极值确认有滞后：反向幅度达到阈值才确认，最后一根低点可能是未确认状态。\n"
        "- 底分型做了缠论包含关系合并，右侧 K 线出现后才算确认。\n"
        "- “上一个顶分型”取背离低点之前最后一个 zigzag 摆动高点，不是任意三根 K 线的小顶；"
        "否则会把下跌末端的反抽当成收回线。\n"
        "- 这是形态筛选，不是买卖建议；输出后仍需人工看量能、位置、基本面和公告。\n"
    )

    report = target / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return target


# ------------------------------------------------------------------ 单股


def show(code: str, cfg: ReversalConfig, root: Path = DATA) -> None:
    frame = load_cache(code, root)
    if frame.empty:
        print(f"没有 {code} 的缓存，先运行 fetch")
        return
    universe = load_universe(root).set_index("code")
    name = str(universe.loc[code, "name"]) if code in universe.index else ""
    signal, diag = evaluate(frame, cfg, code=code, name=name)
    data = add_indicators(frame, cfg)
    print(f"{code} {name}  最新 {data['date'].iloc[-1]:%Y-%m-%d}  "
          f"收盘 {data['close'].iloc[-1]:.2f}  阶段 {diag['stage']} {diag.get('reason', '')}")

    pivots = diag.get("pivots") or atr_zigzag(data, cfg)
    print("\nATR zigzag:")
    for p in pivots[-14:]:
        mark = "确认" if p.confirmed else "未确认"
        print(f"  {p.kind} {data['date'].iloc[p.idx]:%Y-%m-%d} {p.price:8.2f} "
              f"({mark} @{p.confirm_idx})")

    if signal:
        print("\n信号:")
        print(f"  H0 {signal.h0_date:%Y-%m-%d} {signal.h0_price:.2f} 回撤 {signal.drawdown:.1%}")
        print(f"  低点 {signal.low_date:%Y-%m-%d} {signal.low_price:.2f} "
              f"HIST {signal.hist:.4f} vs 前低 {signal.prev_hist:.4f}")
        print(f"  底分型 {signal.bottom_date:%Y-%m-%d} 确认 {signal.bottom_confirm_date:%Y-%m-%d}")
        print(f"  顶分型 {signal.top_date:%Y-%m-%d} {signal.top_price:.2f} "
              f"收回 {signal.reclaim_date:%Y-%m-%d}")
        print(f"  现价 {signal.close:.2f} 止损 {signal.stop_price:.2f}")
        print("\n背离对:")
        for pair in signal.divergences:
            flag = "✓" if pair.is_divergence else "×"
            print(f"  {flag} {pair.prev_low.price:.2f} -> {pair.low.price:.2f}  "
                  f"HIST {pair.prev_hist:.4f} -> {pair.hist:.4f}")


# ------------------------------------------------------------------ CLI


def build_config(args: argparse.Namespace) -> ReversalConfig:
    cfg = ReversalConfig()
    overrides = {}
    for key in (
        "lookback_days", "recent_days", "min_bars", "zigzag_atr", "zigzag_min_pct",
        "min_lower_highs", "min_lower_lows", "min_drawdown", "min_bars_from_high",
        "macd_half_window", "min_divergences", "max_signal_age", "divergence_mode", "zhongshu_filter",
        "max_days_low_to_reclaim", "top_min_prom_atr", "top_min_prom_pct",
    ):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    if getattr(args, "allow_reclaim_reset", False):
        overrides["require_first_reclaim"] = False
    return replace(cfg, **overrides) if overrides else cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="底部背离反转策略")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="更新全 A 股日线缓存")
    p_fetch.add_argument("--workers", type=int, default=8)
    p_fetch.add_argument("--interval", type=float, default=0.03)
    p_fetch.add_argument("--beg", default="20250401")
    p_fetch.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))

    p_scan = sub.add_parser("scan", help="扫描并输出报告")
    p_scan.add_argument("--min-divergences", type=int, default=None,
                        help="连续底背离次数下限，默认 2")
    p_scan.add_argument("--zigzag-atr", type=float, default=None)
    p_scan.add_argument("--divergence-mode", choices=["swing", "macd_hybrid"], default=None,
                        help="背离取点：swing=只在 zigzag 低点比较；macd_hybrid=最后一段用 zigzag，之前用 MACD 柱低点")
    p_scan.add_argument("--zhongshu-filter", action="store_true", help="额外交给中枢+MACD面积力度背驰过滤")
    p_scan.add_argument("--zigzag-min-pct", type=float, default=None)
    p_scan.add_argument("--recent-days", type=int, default=None)
    p_scan.add_argument("--max-signal-age", type=int, default=None)
    p_scan.add_argument("--max-days-low-to-reclaim", type=int, default=None)
    p_scan.add_argument("--top-min-prom-atr", type=float, default=None)
    p_scan.add_argument("--top-min-prom-pct", type=float, default=None)
    p_scan.add_argument("--min-lower-highs", type=int, default=None)
    p_scan.add_argument("--min-lower-lows", type=int, default=None)
    p_scan.add_argument("--min-drawdown", type=float, default=None)
    p_scan.add_argument("--allow-reclaim-reset", action="store_true")
    p_scan.add_argument("--include-st", action="store_true")
    p_scan.add_argument("--limit", type=int, default=None)
    p_scan.add_argument("--out", default=None)
    p_scan.add_argument("--charts", choices=["a", "all", "none"], default="a")

    p_show = sub.add_parser("show", help="单只股票明细")
    p_show.add_argument("code")
    p_show.add_argument("--min-divergences", type=int, default=None)

    p_chart = sub.add_parser("chart", help="单只股票走势图")
    p_chart.add_argument("code")
    p_chart.add_argument("--out", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "fetch":
        DATA.mkdir(parents=True, exist_ok=True)
        universe = fetch_universe()
        universe.to_pickle(DATA / "universe.pkl")
        universe.to_csv(DATA / "universe.csv", index=False, encoding="utf-8-sig")
        print(f"股票列表 {len(universe)} 只，开始下载日线...")
        stats = download_all(
            universe["code"].tolist(), DATA, args.beg, args.end,
            markets=dict(zip(universe["code"], universe["market"])),
            workers=args.workers, interval=args.interval,
            max_bars=260,
        )
        print(f"下载完成：{stats}")
        meta = build_meta(DATA)
        print(f"元信息：{len(meta)} 只，最新交易日 {market_date(meta):%Y-%m-%d}")
        return 0

    cfg = build_config(args)
    if args.cmd == "show":
        show(args.code, cfg)
        return 0
    if args.cmd == "chart":
        frame = load_cache(args.code)
        if frame.empty:
            print(f"没有 {args.code} 的缓存，先运行 fetch")
            return 1
        universe = load_universe()
        name = ""
        row = universe[universe["code"] == args.code]
        if not row.empty:
            name = str(row.iloc[0]["name"])
        signal, diag = evaluate(frame, cfg, code=args.code, name=name)
        if signal is None:
            print(f"{args.code} 当前不满足条件：{diag['stage']} {diag.get('reason', '')}")
            return 1
        target = Path(args.out) if args.out else (
            OUT / pd.Timestamp(diag["date"]).strftime("%Y-%m-%d") / "charts" / f"{args.code}.png"
        )
        path = render_chart(frame, signal, cfg, target, pivots=diag.get("pivots"))
        print(path)
        return 0

    print(f"参数：{asdict(cfg)}")
    signals, diags, stats = scan(
        cfg,
        limit=args.limit,
        include_st=args.include_st,
    )
    target = write_outputs(
        signals, diags, stats, cfg,
        Path(args.out) if args.out else OUT,
        charts=args.charts,
    )
    print(f"\n完成：{len(signals)} 个信号，用时 {stats['seconds']}s")
    print(f"报告：{target / 'report.md'}")
    print(f"CSV：{target / 'signals.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
