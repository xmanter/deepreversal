#!/usr/bin/env python3
"""A（底分型确认、未收回）/ B（收回顶分型）/ A+B 三组事件对比。"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.reversal import ReversalConfig, add_indicators, evaluate  # noqa: E402
from src.reversal_data import load_cache  # noqa: E402
from src.structure import find_fractals, merge_inclusions  # noqa: E402
from backtest_watchlist import WINDOW, stock_signals  # noqa: E402

DEFAULT_ROOT = ROOT / "data" / "reversal_3y"
DEFAULT_OUT = ROOT / "out" / "event_compare"


def a_events(code: str, name: str, root: Path, cfg: ReversalConfig,
             start: pd.Timestamp, end: pd.Timestamp) -> Tuple[str, List[dict]]:
    frame = load_cache(code, root)
    if frame.empty or len(frame) < cfg.min_bars:
        return code, []
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    data = add_indicators(frame, cfg)
    merged = merge_inclusions(data["high"].to_numpy(float), data["low"].to_numpy(float))
    _, bottoms = find_fractals(merged)
    n = len(data)
    out: List[dict] = []
    seen = set()
    for b in bottoms:
        mi = b.merged_index
        if mi + 1 >= len(merged):
            continue
        confirm = int(merged[mi + 1].end)
        if confirm >= n:
            continue
        cur = pd.Timestamp(data["date"].iloc[confirm])
        if cur < start or cur > end:
            continue
        window = data.iloc[max(0, confirm - WINDOW + 1): confirm + 1].reset_index(drop=True)
        sig, diag = evaluate(window, cfg, code=code, name=name)
        if diag.get("stage") != "reclaim_pending":
            continue
        if cur in seen:
            continue
        seen.add(cur)
        # 从 A 日往后看
        cl = data["close"].to_numpy(float)
        lo = data["low"].to_numpy(float)
        top = float(diag["top_price"]); low_price = float(diag["low_price"])
        fwd20 = cl[confirm + 20] / cl[confirm] - 1 if confirm + 20 < n else np.nan
        fwd40 = cl[confirm + 40] / cl[confirm] - 1 if confirm + 40 < n else np.nan
        break20 = bool(lo[confirm:confirm + 20].min() < low_price) if confirm + 20 <= n else np.nan
        # 后续第一次收盘站上顶分型
        hit = None
        for k in range(confirm + 1, min(confirm + 41, n)):
            if cl[k] > top:
                hit = k
                break
        out.append({
            "code": code, "name": name,
            "a_date": cur.strftime("%Y-%m-%d"), "close": round(float(cl[confirm]), 3),
            "low_date": diag["low_date"].strftime("%Y-%m-%d"),
            "low_price": round(low_price, 3),
            "low_age": int(diag["low_age"]),
            "top_date": diag["top_date"].strftime("%Y-%m-%d"),
            "top_price": round(top, 3),
            "divergence_count": int(diag["divergence_count"]),
            "drawdown": round(float(diag["drawdown"]) * 100, 1),
            "fwd20": fwd20, "fwd40": fwd40, "break20": break20,
            "reclaim_day": (hit - confirm) if hit is not None else None,
        })
    return code, out


def _a_worker(args):
    return a_events(*args)


def enrich(events: pd.DataFrame, date_col: str, root: Path, cfg: ReversalConfig) -> pd.DataFrame:
    """给事件补 20/40 日前瞻收益和是否跌破低点。"""
    if events.empty:
        events["fwd20"] = []; events["fwd40"] = []; events["break20"] = []
        return events
    fwd20, fwd40, brk = [], [], []
    for code, grp in events.groupby("code"):
        frame = load_cache(code, root)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").reset_index(drop=True)
        cl = frame["close"].to_numpy(float); lo = frame["low"].to_numpy(float)
        for r in grp.itertuples(index=False):
            d = pd.Timestamp(getattr(r, date_col))
            hit = np.flatnonzero(frame["date"].to_numpy() == np.datetime64(d))
            if not len(hit):
                fwd20.append(np.nan); fwd40.append(np.nan); brk.append(np.nan); continue
            i = int(hit[0]); n = len(frame)
            fwd20.append(cl[i + 20] / cl[i] - 1 if i + 20 < n else np.nan)
            fwd40.append(cl[i + 40] / cl[i] - 1 if i + 40 < n else np.nan)
            brk.append(bool(lo[i:i + 20].min() < float(r.low_price)) if i + 20 <= n else np.nan)
    events = events.copy()
    events["fwd20"] = fwd20; events["fwd40"] = fwd40; events["break20"] = brk
    return events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--mode", default="macd_hybrid")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", default="2023-11-27")
    ap.add_argument("--end", default="2026-11-27")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.root); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    uni = pd.read_pickle(root / "universe.pkl")
    uni["code"] = uni["code"].astype(str).str.zfill(6)
    names = dict(zip(uni["code"], uni["name"]))
    codes = [c for c in uni["code"].tolist() if (root / "daily" / f"{c}.pkl").exists()]
    if args.limit:
        codes = codes[:args.limit]

    cfg = ReversalConfig(divergence_mode=args.mode)
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    tasks = [(c, names.get(c, ""), root, cfg, start, end) for c in codes]
    a_rows: List[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (code, rows) in enumerate(pool.map(_a_worker, tasks), 1):
            a_rows.extend(rows)
            if i % 500 == 0:
                print(f"A 扫描 {i}/{len(tasks)}  事件 {len(a_rows)}", flush=True)
    a = pd.DataFrame(a_rows)
    a.to_csv(out / "a_events.csv", index=False, encoding="utf-8-sig")

    # B 事件：现有信号
    b_rows: List[dict] = []
    bt = [(c, names.get(c, ""), root, cfg, start, end) for c in codes]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for code, rows in pool.map(_b_worker, bt):
            b_rows.extend(rows)
    b = pd.DataFrame(b_rows)
    b.to_csv(out / "b_events.csv", index=False, encoding="utf-8-sig")

    # B 事件补上未来收益 / 破低点（B 的 fwd 从 signal_date 算）
    b = enrich(b, "signal_date", root, cfg)
    a = a.sort_values(["code", "a_date"])
    b = b.sort_values(["code", "signal_date"])
    matched = 0
    b["has_a"] = False
    for code, grp in b.groupby("code"):
        a_dates = sorted(pd.to_datetime(x) for x in a.loc[a.code == code, "a_date"])
        if not a_dates:
            continue
        for idx in grp.index:
            sd = pd.Timestamp(b.at[idx, "signal_date"])
            prev = [d for d in a_dates if d <= sd]
            if prev and (sd - prev[-1]).days <= 30:
                b.at[idx, "has_a"] = True
                matched += 1
    summary = {
        "a_events": int(len(a)),
        "b_events": int(len(b)),
        "b_with_a": int(matched),
        "a_converted_30d": int(a["reclaim_day"].notna().sum()),
        "a_conversion_rate": float(a["reclaim_day"].notna().mean() * 100) if len(a) else 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 简单对比
    def stat(df, fwd):
        return {
            "n": int(len(df)),
            "fwd_mean": float(df[fwd].mean() * 100) if len(df) else None,
            "fwd_median": float(df[fwd].median() * 100) if len(df) else None,
            "win": float((df[fwd] > 0).mean() * 100) if len(df) else None,
            "break20": float(df["break20"].mean() * 100) if len(df) and df["break20"].notna().any() else None,
        }
    lines = [
        "# A / B / A+B 三组对比",
        "",
        f"- A 事件（底分型确认、未收回）：{len(a)}",
        f"- B 事件（收回顶分型）：{len(b)}",
        f"- A 在 40 日内走成 B：{summary['a_converted_30d']}（{summary['a_conversion_rate']:.1f}%）",
        "",
        "| 组 | 样本 | 20日均值 | 20日胜率 | 20日破A低点 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, df in [("A（待收回，20日）", a), ("B（已收回）", b)]:
        s = stat(df, "fwd20")
        if s["fwd_mean"] is None:
            continue
        lines.append(f"| {label} | {s['n']} | {s['fwd_mean']:+.2f}% | {s['win']:.1f}% | {s['break20']:.1f}% |")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"输出：{out}")
    return 0


def _b_worker(args):
    return stock_signals(*args)


if __name__ == "__main__":
    raise SystemExit(main())
