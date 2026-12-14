#!/usr/bin/env python3
"""用中枢 + MACD 力度给 A/B 事件打标签，检验是否还能提升。"""
from __future__ import annotations
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from src.reversal import ReversalConfig, add_indicators, atr_zigzag
from src.reversal_data import load_cache
from src.zhongshu import zhongshu_bottom_divergence

ROOT = Path(__file__).resolve().parent
WINDOW = 320

def tag(code, dates, root, cfg):
    frame = load_cache(code, root)
    if frame.empty or len(frame) < cfg.min_bars:
        return code, []
    frame = frame.copy(); frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    data = add_indicators(frame, cfg)
    out = []
    for d in dates:
        hit = np.flatnonzero(data["date"].to_numpy() == np.datetime64(pd.Timestamp(d)))
        if not len(hit):
            out.append((d, None, "无数据", 0, 0.0, 0.0)); continue
        j = int(hit[0])
        w = data.iloc[max(0, j - WINDOW + 1): j + 1].reset_index(drop=True)
        piv = atr_zigzag(w, cfg)
        r = zhongshu_bottom_divergence(w, piv, cfg)
        out.append((d, r.ok, r.reason, len(r.zhongshus or []), r.area_last, r.area_prev))
    return code, out

def _worker(args):
    return tag(*args)

def run(name, path, date_col, root, cfg, workers):
    df = pd.read_csv(path, dtype={"code": str})
    tasks = []
    for code, grp in df.groupby("code"):
        tasks.append((code, grp[date_col].tolist(), root, cfg))
    tags = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for code, rows in pool.map(_worker, tasks):
            for d, ok, reason, nzs, a1, a2 in rows:
                tags[(code, str(d)[:10])] = (ok, reason, nzs, a1, a2)
    arr = [tags.get((r.code, str(getattr(r, date_col))[:10]), (None, "缺", 0, 0, 0)) for r in df.itertuples(index=False)]
    df["zhongshu_ok"] = [a[0] for a in arr]
    df["zhongshu_reason"] = [a[1] for a in arr]
    df["zhongshu_n"] = [a[2] for a in arr]
    df.to_csv(Path(path).with_name(f"{name}_chan.csv"), index=False, encoding="utf-8-sig")
    sub = df.dropna(subset=["fwd20"])
    for label, part in [("zhongshu_ok", sub[sub.zhongshu_ok == True]), ("chan_no", sub[sub.zhongshu_ok == False])]:
        if len(part):
            print(f"{name} {label:8s} n={len(part):5d} 20日均值 {part.fwd20.mean()*100:+.2f}% 胜率 {(part.fwd20>0).mean()*100:.1f}% 破前低 {part.break20.mean()*100:.1f}%")
    print(f"{name} 通道占比 {sub.zhongshu_ok.mean()*100:.1f}%")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "reversal_3y"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", default="macd_hybrid")
    a = ap.parse_args()
    cfg = ReversalConfig(divergence_mode=a.mode)
    run("a", str(ROOT / "out" / "event_compare" / "a_events.csv"), "a_date", Path(a.root), cfg, a.workers)
    run("b", str(ROOT / "out" / "event_compare" / "b_events.csv"), "signal_date", Path(a.root), cfg, a.workers)

if __name__ == "__main__":
    main()
