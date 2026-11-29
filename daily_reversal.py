#!/usr/bin/env python3
"""每日收盘后更新：待收回 / 已收回 两组观察池。

用法：
    python daily_reversal.py --workers 8
    python daily_reversal.py --no-update          # 只重算，不抓行情

数据更新是增量的：已有缓存只补最后一根之后的部分。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scan_reversal import build_meta, scan  # noqa: E402
from src.reversal import ReversalConfig  # noqa: E402
from src.reversal_data import (  # noqa: E402
    download_all,
    fetch_kline,
    fetch_universe,
    load_cache,
    trim_cache,
)
from src.watchlist import build_groups  # noqa: E402

DATA = ROOT / "data" / "reversal"
OUT = ROOT / "out" / "reversal"


def needs_update(root: Path, day: str, wait_minutes: int = 0) -> bool:
    """判断是否需要更新：优先补缓存落后，其次等当天 K 线发布。

    - 缓存最后日期 < 市场最后日期：立即补，哪怕今天是周末/节假日；
    - 缓存已是最新、但当天 K 线还没发布：最多等 wait_minutes；
    - 缓存已是最新、当天 K 线已发布：不需要更新。
    """
    deadline = time.time() + max(0, wait_minutes) * 60
    while True:
        try:
            beg = (pd.Timestamp(day) - pd.Timedelta(days=10)).strftime("%Y%m%d")
            frame = fetch_kline("600519", beg, day, market=1, retries=2)
            if not frame.empty:
                market_last = pd.to_datetime(frame["date"]).max()
                cache = load_cache("600519", root)
                cache_last = pd.to_datetime(cache["date"]).max() if not cache.empty else None
                if cache_last is None or cache_last < market_last:
                    return True
                if market_last >= pd.Timestamp(day):
                    return False
        except Exception as exc:  # noqa: BLE001
            print(f"探测 {day} K线失败：{exc}", flush=True)
        if time.time() >= deadline:
            return False
        time.sleep(60)


def update_data(workers: int, root: Path, end: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    universe = fetch_universe()
    universe.to_pickle(root / "universe.pkl")
    universe.to_csv(root / "universe.csv", index=False, encoding="utf-8-sig")
    codes = universe["code"].tolist()
    markets = dict(zip(universe["code"], universe["market"]))
    beg = (datetime.now() - pd.Timedelta(days=500)).strftime("%Y%m%d")
    print(f"增量更新 {len(codes)} 只，起始 {beg}，结束 {end}", flush=True)
    stats = download_all(
        codes, root, beg, end,
        markets=markets,
        workers=workers,
        interval=0.03,
        incremental=True,
        refresh_days=0,
        max_bars=260,
    )
    print(f"行情更新：{stats}", flush=True)
    trim_cache(root, 260, verbose=True)
    build_meta(root)


def _fmt_rows(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    columns = [
        "code", "name", "close", "pct", "amount",
        "h0_date", "h0_price", "drawdown",
        "low_date", "low_price", "low_age",
        "bottom_date", "bottom_confirm_date",
        "top_date", "top_price", "distance_to_top",
        "divergence_count", "rebound", "stop_dist",
    ]
    if "group" in frame.columns and (frame["group"] == "triggered").any():
        columns += ["reclaim_date", "days_since_reclaim"]
    return frame[[c for c in columns if c in frame.columns]]


def write_groups(target: Path, groups: dict, stats: dict) -> None:
    target.mkdir(parents=True, exist_ok=True)
    groups = {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        **groups,
    }
    (target / "groups.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _fmt_rows(groups["pending"]).to_csv(
        target / "pending.csv", index=False, encoding="utf-8-sig"
    )
    _fmt_rows(groups["triggered"]).to_csv(
        target / "triggered.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(groups["pending"] + groups["triggered"]).to_csv(
        target / "watchlist.csv", index=False, encoding="utf-8-sig"
    )

    lines = [
        f"# 观察池 · {groups['date']}",
        "",
        f"- 待收回：**{groups['counts']['pending']}** 只",
        f"- 已收回：**{groups['counts']['triggered']}** 只",
        f"- 当日新加入：**{groups['counts']['new_today']}** 只",
        f"- 全市场参与判断：{stats['eligible']} 只",
        "",
        "## ① 待收回（底分型已确认，尚未收回顶分型）",
        "",
        "| 代码 | 名称 | 收盘 | 距顶线 | 底分型确认 | 待收回天数 | 新 |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for row in groups["pending"]:
        lines.append(
            f"| {row['code']} | {row['name']} | {row['close']} | {row['distance_to_top']}% | "
            f"{row['bottom_confirm_date']} | {row['days_pending']} | {'新' if row['new_today'] else ''} |"
        )
    lines += [
        "",
        "## ② 已收回（观察 15 个交易日）",
        "",
        "| 代码 | 名称 | 收盘 | 收回日 | 已观察 | 新 |",
        "|---|---|---:|---|---:|---|",
    ]
    for row in groups["triggered"]:
        lines.append(
            f"| {row['code']} | {row['name']} | {row['close']} | {row['reclaim_date']} | "
            f"{row['days_since_reclaim']} 天 | {'新' if row['new_today'] else ''} |"
        )
    (target / "groups.md").write_text("\n".join(lines), encoding="utf-8")


def update_latest(root: Path, target: Path) -> None:
    latest = root / "latest"
    if latest.exists() or latest.is_symlink():
        if latest.is_symlink() or latest.is_file():
            latest.unlink()
        else:
            shutil.rmtree(latest)
    try:
        latest.symlink_to(target.name, target_is_directory=True)
    except OSError:
        shutil.copytree(target, latest)


def main() -> int:
    parser = argparse.ArgumentParser(description="每日观察池更新")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--root", default=str(DATA))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--no-update", action="store_true", help="不抓行情，只用现有缓存重算")
    parser.add_argument("--skip-if-no-new", action="store_true", help="当天没有新 K 线就直接跳过")
    parser.add_argument("--wait-minutes", type=int, default=0, help="等待当天 K 线发布的最长分钟数")
    parser.add_argument("--end", default=None, help="结束日期 YYYYMMDD，默认今天")
    args = parser.parse_args()

    root, out = Path(args.root), Path(args.out)
    end = args.end or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")

    if not args.no_update:
        today = datetime.now(ZoneInfo("Asia/Shanghai"))
        if args.skip_if_no_new:
            if today.weekday() >= 5:
                print(f"{today:%Y-%m-%d} 周末，跳过更新", flush=True)
                return 0
            if not needs_update(root, end, args.wait_minutes):
                print(f"{today:%Y-%m-%d} 缓存已最新且没有当天 K 线，跳过更新", flush=True)
                return 0
        update_data(args.workers, root, end)

    # --no-update 也执行一次裁剪，保证历史遗留缓存遵守 260 根上限
    trim_cache(root, 260, verbose=True)
    cfg = ReversalConfig()
    signals, diags, stats = scan(cfg, root=root, out_dir=out, progress=True)
    groups = build_groups(diags, stats["market_date"], watch_days=15)
    target = out / stats["market_date"].strftime("%Y-%m-%d")
    write_groups(target, groups, stats)
    update_latest(out, target)

    print(
        f"完成：{groups['date']}  待收回 {groups['counts']['pending']}  "
        f"已收回 {groups['counts']['triggered']}  当日新增 {groups['counts']['new_today']}",
        flush=True,
    )
    print(f"输出：{target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
