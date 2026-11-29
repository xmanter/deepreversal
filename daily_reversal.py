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
    trim_cache,
)
from src.watchlist import build_groups  # noqa: E402

DATA = ROOT / "data" / "reversal"
OUT = ROOT / "out" / "reversal"


def index_latest(day: str, wait_minutes: int = 0) -> pd.Timestamp | None:
    """上证指数最后交易日；wait_minutes>0 时等当天 K 线发布。"""
    deadline = time.time() + max(0, wait_minutes) * 60
    last = None
    while True:
        try:
            beg = (pd.Timestamp(day) - pd.Timedelta(days=15)).strftime("%Y%m%d")
            # 000001 + market=1 是上证指数（不是平安银行）
            frame = fetch_kline("000001", beg, day, market=1, retries=2)
            if not frame.empty:
                last = pd.to_datetime(frame["date"]).max()
                if last >= pd.Timestamp(day):
                    return last
        except Exception as exc:  # noqa: BLE001
            print(f"探测上证指数 {day} 失败：{exc}", flush=True)
        if time.time() >= deadline:
            return last
        time.sleep(60)


def read_state() -> pd.Timestamp | None:
    path = OUT / "state.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return pd.Timestamp(data["last_success_date"])
    except Exception:  # noqa: BLE001
        return None


def write_state(market_date: pd.Timestamp) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "state.json").write_text(
        json.dumps({
            "last_success_date": pd.Timestamp(market_date).strftime("%Y-%m-%d"),
            "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def update_data(workers: int, root: Path, end: str, wait_minutes: int = 0) -> None:
    root.mkdir(parents=True, exist_ok=True)

    # 只看上证指数：今天有没有新 K 线，一次请求就能知道。
    # 先判断，避免在周末/节假日做无意义的 5000 只股票列表请求。
    market_last = index_latest(end, wait_minutes)
    if market_last is None:
        print("无法获取上证指数，本次跳过行情更新", flush=True)
        return
    state_last = read_state()
    if state_last is not None and market_last <= state_last:
        print(
            f"上证指数最后 {market_last:%Y-%m-%d}，上次已更新到 {state_last:%Y-%m-%d}，跳过",
            flush=True,
        )
        return

    universe = fetch_universe()
    universe.to_pickle(root / "universe.pkl")
    universe.to_csv(root / "universe.csv", index=False, encoding="utf-8-sig")
    codes = universe["code"].tolist()
    markets = dict(zip(universe["code"], universe["market"]))

    state_label = state_last.strftime("%Y-%m-%d") if state_last is not None else "无"
    print(
        f"上证指数最后 {market_last:%Y-%m-%d}；上次更新 {state_label}；增量更新 {len(codes)} 只",
        flush=True,
    )
    beg = (datetime.now() - pd.Timedelta(days=500)).strftime("%Y%m%d")
    stats = download_all(
        codes, root, beg, end,
        markets=markets,
        workers=workers,
        interval=0.03,
        incremental=True,
        refresh_days=0,
        max_bars=260,
        target_date=end,
    )
    print(f"行情更新：{stats}", flush=True)
    trim_cache(root, 260, verbose=True)
    build_meta(root)
    if stats.get("failed", 0):
        print("有股票更新失败，先不推进 last_success_date，下次会重试", flush=True)
        return
    write_state(market_last)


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
    parser.add_argument("--skip-if-no-new", action="store_true", help="兼容旧参数；现在由上证指数判断当天是否有新 K 线")
    parser.add_argument("--wait-minutes", type=int, default=0, help="等待当天 K 线发布的最长分钟数")
    parser.add_argument("--end", default=None, help="结束日期 YYYYMMDD，默认今天")
    args = parser.parse_args()

    root, out = Path(args.root), Path(args.out)
    end = args.end or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")

    if not args.no_update:
        update_data(args.workers, root, end, args.wait_minutes)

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
