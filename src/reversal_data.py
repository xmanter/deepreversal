"""底部背离反转策略的行情数据层（东方财富直连）。

不依赖 AKShare：`push2his` 的 K 线接口本身就是 AKShare 的底层数据源，
直连可以少一层依赖，也能自己控制并发和重试。

本地缓存按股票存 pickle（``data/reversal/daily/<code>.pkl``），
抓取和计算分开：重复扫描不会重复请求。
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

__all__ = [
    "KLINE_SCHEMA",
    "fetch_universe",
    "fetch_kline",
    "download_all",
    "load_cache",
    "market_last_date",
]

logger = logging.getLogger(__name__)

KLINE_SCHEMA = [
    "date", "code", "open", "high", "low", "close",
    "volume", "amount", "amplitude", "pct_chg", "change", "turnover",
]

_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": _UA,
    "Referer": "https://quote.eastmoney.com/",
    "Accept": "application/json,text/plain,*/*",
}

# 东方财富 A 股列表：深主板 + 创业板 + 沪主板 + 科创板
_UNIVERSE_FS = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"
# push2 对部分云厂商出口 IP 直接回 502（nginx 502，非限流），push2delay 是同源备用节点
_UNIVERSE_HOSTS = (
    "push2.eastmoney.com",
    "push2delay.eastmoney.com",
)


def _get_json(url: str, params: Dict[str, object], timeout: float = 20.0) -> dict:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{query}", headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8", errors="replace"))


def fetch_universe(retries: int = 3) -> pd.DataFrame:
    """拉全 A 股列表（沪深主板/创业板/科创板，不含北交所）。"""
    rows: List[dict] = []
    page = 1
    total = None
    while True:
        last_exc: Optional[BaseException] = None
        data = None
        for attempt in range(1, max(retries, len(_UNIVERSE_HOSTS)) + 1):
            try:
                host = _UNIVERSE_HOSTS[(attempt - 1) % len(_UNIVERSE_HOSTS)]
                payload = _get_json(
                    f"https://{host}/api/qt/clist/get",
                    {
                        "pn": page,
                        "pz": 100,
                        "po": 1,
                        "np": 1,
                        "fltt": 2,
                        "invt": 2,
                        "fid": "f12",
                        "fs": _UNIVERSE_FS,
                        "fields": "f12,f13,f14,f2,f3,f20,f21",
                    },
                )
                data = payload.get("data")
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(0.5 * attempt + random.random() * 0.3)
        if data is None:
            raise RuntimeError(f"股票列表第 {page} 页获取失败：{last_exc}") from last_exc

        total = int(data.get("total") or 0)
        batch = data.get("diff") or []
        if not batch:
            break
        rows.extend(batch)
        if len(rows) >= total:
            break
        page += 1
        time.sleep(0.05)

    frame = pd.DataFrame(rows).rename(
        columns={
            "f12": "code", "f13": "market", "f14": "name",
            "f2": "price", "f3": "pct_chg", "f20": "total_mv", "f21": "float_mv",
        }
    )
    for column in ("price", "pct_chg", "total_mv", "float_mv"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["code"] = frame["code"].astype(str).str.zfill(6)
    frame = frame.drop_duplicates("code").reset_index(drop=True)
    frame.attrs["total"] = total
    logger.info("A 股列表：%d 只（接口 total=%s）", len(frame), total)
    return frame


def _secid(code: str, market: Optional[int] = None) -> str:
    if market is None:
        market = 1 if code[0] in ("5", "6", "9") else 0
    return f"{int(market)}.{code}"


def _get_json_url(url: str, timeout: float = 20.0) -> dict:
    """直连 URL（不做 urlencode，腾讯接口的 param 里带逗号）。"""
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8", errors="replace"))


def _tx_symbol(code: str, market: Optional[int] = None) -> str:
    if market is None:
        market = 1 if code[0] in ("5", "6", "9") else 0
    return ("sh" if int(market) == 1 else "sz") + code


# ── 新浪批量快照 ─────────────────────────────────────────────
# 一次请求可拿数百只股票的当日 OHLCV，收盘后即为当日日线。
# 全市场 10 次请求即可完成，远低于任何接口的限流阈值。
SINA_BATCH = 600


def fetch_snapshot(
    codes: Sequence[str],
    markets: Optional[Dict[str, int]] = None,
    batch: int = SINA_BATCH,
    retries: int = 4,
) -> pd.DataFrame:
    """批量拉当日日线（新浪 hq.sinajs.cn）。返回 KLINE_SCHEMA。"""
    symbols = [_tx_symbol(code, (markets or {}).get(code)) for code in codes]
    frames: List[pd.DataFrame] = []
    for start in range(0, len(symbols), batch):
        part = symbols[start:start + batch]
        url = "https://hq.sinajs.cn/list=" + ",".join(part)
        last_exc: Optional[BaseException] = None
        text = None
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    url, headers={**_HEADERS, "Referer": "https://finance.sina.com.cn"}
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    text = resp.read().decode("gbk", errors="replace")
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(1.0 * attempt + random.random() * 0.5)
        if text is None:
            logger.warning("快照批次 %d 失败：%s", start // batch + 1, last_exc)
            continue

        rows = []
        for chunk in text.split(";"):
            if '="' not in chunk:
                continue
            head, _, body = chunk.partition('="')
            symbol = head.strip().split("_")[-1]
            fields = body.rstrip('"\n ').split(",")
            if len(fields) < 32 or not fields[1]:
                continue
            try:
                prev_close = float(fields[2])
                close = float(fields[3])
                if prev_close <= 0 or close <= 0:
                    continue
                change = round(close - prev_close, 2)
                rows.append({
                    "date": pd.Timestamp(fields[30]),
                    "code": symbol[2:],
                    "open": float(fields[1]),
                    "high": float(fields[4]),
                    "low": float(fields[5]),
                    "close": close,
                    "volume": int(float(fields[8]) // 100) or 0,
                    "amount": float(fields[9]),
                    "amplitude": round((float(fields[4]) - float(fields[5])) / prev_close * 100, 2),
                    "pct_chg": round(change / prev_close * 100, 2),
                    "change": change,
                    "prev_close": prev_close,
                    "turnover": float("nan"),
                })
            except (ValueError, IndexError):
                continue
        if rows:
            frames.append(pd.DataFrame(rows))
        time.sleep(0.15)

    if not frames:
        return pd.DataFrame(columns=KLINE_SCHEMA)
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = (
        frame.dropna(subset=["date", "close"])
        .drop_duplicates("code", keep="last")
        .reset_index(drop=True)
    )
    cols = list(KLINE_SCHEMA)
    if "prev_close" in frame.columns:
        cols.append("prev_close")
    return frame[cols]


def merge_snapshot(
    snapshot: pd.DataFrame,
    root: str | Path,
    prev_date: pd.Timestamp,
    max_bars: Optional[int] = 260,
) -> Dict[str, int]:
    """把当日快照合并进逐只 pkl 缓存。

    快照是不复权价；如果快照昨收和缓存最后一根收盘不一致，说明发生了除权
    或复权因子变化。此时先用比例把整段历史 OHLC 缩放到快照昨收，再追加当天，
    避免直接拼接造成价格断层。这样不需要逐只回退历史接口。
    """
    daily = Path(root) / "daily"
    daily.mkdir(parents=True, exist_ok=True)
    stats = {"ok": 0, "new": 0, "same": 0, "missing": 0, "adjusted": 0}
    for row in snapshot.to_dict("records"):
        code = str(row["code"]).zfill(6)
        path = daily / f"{code}.pkl"
        if not path.exists():
            stats["missing"] += 1
            continue
        try:
            old = pd.read_pickle(path)
        except Exception:  # noqa: BLE001
            stats["missing"] += 1
            continue
        if old is None or old.empty:
            stats["missing"] += 1
            continue
        last_date = pd.Timestamp(old["date"].max()).normalize()
        row_date = pd.Timestamp(row["date"]).normalize()
        if last_date >= row_date:
            stats["same"] += 1
            continue

        last_close = float(old.iloc[-1]["close"])
        try:
            prev_close = float(row.get("prev_close"))
        except (TypeError, ValueError):
            prev_close = float("nan")
        if last_close > 0 and prev_close > 0:
            factor = prev_close / last_close
            if abs(factor - 1.0) > 0.003:
                if 0.2 < factor < 5.0:
                    old = old.copy()
                    for column in ("open", "high", "low", "close"):
                        old[column] = pd.to_numeric(old[column], errors="coerce") * factor
                    stats["adjusted"] += 1
                else:
                    # 异常比例（拆股/数据错误），跳过这只，等下一轮人工处理
                    stats["missing"] += 1
                    continue

        bar = pd.DataFrame([row])[KLINE_SCHEMA]
        merged = (
            pd.concat([old, bar], ignore_index=True)
            .drop_duplicates("date", keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
        trim_frame(merged, max_bars).to_pickle(path)
        stats["new"] += 1
        stats["ok"] += 1
    return stats


def _fetch_kline_tx(
    code: str, beg: str, end: str, market: Optional[int], adjust: str
) -> pd.DataFrame:
    """腾讯日线。返回 date/open/close/high/low/volume + 由相邻收盘算出的派生列。

    腾讯 K 线没有成交额和换手率，只有最新一天能从同响应的实时报价里取到；
    历史行留 NaN，但由于 download_all 走增量合并，老数据不会被覆盖。
    """
    sym = _tx_symbol(code, market)
    b = pd.Timestamp(beg) - pd.Timedelta(days=10)
    e = pd.Timestamp(end) + pd.Timedelta(days=1)
    count = max(20, int((e - b).days) + 20)
    adjust_key = {"qfq": "qfq", "hfq": "hfq"}.get(adjust, "")
    url = (
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        f"?param={sym},day,{b:%Y-%m-%d},{e:%Y-%m-%d},{count},{adjust_key}"
    )
    payload = _get_json_url(url)
    node = (payload.get("data") or {}).get(sym) or {}
    rows = node.get("qfqday") or node.get("hfqday") or node.get("day") or []
    if not rows:
        return pd.DataFrame(columns=KLINE_SCHEMA)

    records = []
    for row in rows:
        if len(row) < 6:
            continue
        records.append(row[:6])
    frame = pd.DataFrame(
        records, columns=["date", "open", "close", "high", "low", "volume"]
    )
    frame.insert(1, "code", code)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ("open", "close", "high", "low", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = (
        frame.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    if frame.empty:
        return pd.DataFrame(columns=KLINE_SCHEMA)

    prev_close = frame["close"].shift(1)
    frame["change"] = (frame["close"] - prev_close).round(2)
    frame["pct_chg"] = ((frame["change"] / prev_close) * 100).round(2)
    frame["amplitude"] = (((frame["high"] - frame["low"]) / prev_close) * 100).round(2)
    frame["volume"] = frame["volume"].fillna(0).astype("int64")
    frame["amount"] = pd.NA
    frame["turnover"] = pd.NA

    # 最新一天：从同响应的实时报价补成交额和换手率
    quote = (node.get("qt") or {}).get(sym) or []
    if len(quote) > 38:
        try:
            q_date = pd.to_datetime(str(quote[30])[:8], format="%Y%m%d")
            if q_date in set(frame["date"]):
                parts = str(quote[35]).split("/")
                if len(parts) >= 3:
                    frame.loc[frame["date"] == q_date, "amount"] = float(parts[2])
                frame.loc[frame["date"] == q_date, "turnover"] = pd.to_numeric(
                    quote[38], errors="coerce"
                )
        except Exception:  # noqa: BLE001
            pass

    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame["turnover"] = pd.to_numeric(frame["turnover"], errors="coerce")
    frame = frame[frame["date"] >= pd.Timestamp(beg)]
    return frame[KLINE_SCHEMA].reset_index(drop=True)


def fetch_kline(
    code: str,
    beg: str,
    end: str,
    market: Optional[int] = None,
    adjust: str = "qfq",
    retries: int = 4,
    source: str = "tencent",
    allow_em_fallback: bool = False,
) -> pd.DataFrame:
    """抓单只股票日线。``adjust``: qfq / hfq / none。"""
    if source == "tencent":
        last_exc: Optional[BaseException] = None
        for attempt in range(1, retries + 1):
            try:
                return _fetch_kline_tx(code, beg, end, market, adjust)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < retries:
                    time.sleep(0.6 * (2 ** (attempt - 1)) + random.random() * 0.4)
        if not allow_em_fallback:
            raise RuntimeError(f"{code} 腾讯日线失败（已禁用东财兜底）：{last_exc}") from last_exc
        logger.warning("%s 腾讯源失败，回落东财：%s", code, last_exc)

    fqt = {"qfq": 1, "hfq": 2, "none": 0, "": 0}.get(adjust, 1)
    last_exc: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            payload = _get_json(
                "https://push2his.eastmoney.com/api/qt/stock/kline/get",
                {
                    "secid": _secid(code, market),
                    "ut": "fa5fd1943c7b386f172d6893dbfba10b",
                    "fields1": "f1,f2,f3,f4,f5,f6",
                    "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                    "klt": 101,
                    "fqt": fqt,
                    "beg": beg,
                    "end": end,
                    "lmt": 10000,
                },
            )
            data = payload.get("data")
            if not data or not data.get("klines"):
                return pd.DataFrame(columns=KLINE_SCHEMA)
            records = []
            for line in data["klines"]:
                parts = line.split(",")
                if len(parts) < 11:
                    continue
                records.append(parts[:11])
            frame = pd.DataFrame(records, columns=[
                "date", "open", "close", "high", "low", "volume",
                "amount", "amplitude", "pct_chg", "change", "turnover",
            ])
            frame.insert(1, "code", code)
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            for column in frame.columns:
                if column not in ("date", "code"):
                    frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame = (
                frame.dropna(subset=["date"])
                .sort_values("date")
                .drop_duplicates("date", keep="last")
                .reset_index(drop=True)
            )
            return frame[KLINE_SCHEMA]
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries:
                time.sleep(0.6 * (2 ** (attempt - 1)) + random.random() * 0.4)
    raise RuntimeError(f"{code} 日线获取失败：{last_exc}") from last_exc


class _Limiter:
    def __init__(self, interval: float) -> None:
        self.interval = max(0.0, interval)
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if delay:
            time.sleep(delay)


def trim_frame(frame: pd.DataFrame, max_bars: Optional[int] = None) -> pd.DataFrame:
    """只保留最近 max_bars 根 K 线。"""
    if frame is None or frame.empty or not max_bars or len(frame) <= max_bars:
        return frame
    return (
        frame.sort_values("date")
        .tail(int(max_bars))
        .reset_index(drop=True)
    )


def trim_cache(root: str | Path, max_bars: int = 260, verbose: bool = False) -> int:
    """把现有缓存裁剪到最近 max_bars 根，返回被裁剪的股票数。"""
    daily = Path(root) / "daily"
    changed = 0
    for path in daily.glob("*.pkl"):
        try:
            old = pd.read_pickle(path)
        except Exception:  # noqa: BLE001
            continue
        if old is None or old.empty or len(old) <= max_bars:
            continue
        trim_frame(old, max_bars).to_pickle(path)
        changed += 1
    if verbose:
        logger.info("裁剪缓存：%d 只 -> %d 根", changed, max_bars)
    return changed


def download_all(
    codes: Sequence[str],
    out_dir: str | Path,
    beg: str,
    end: str,
    markets: Optional[Dict[str, int]] = None,
    workers: int = 8,
    interval: float = 0.05,
    adjust: str = "qfq",
    refresh_days: int = 5,
    min_bars: int = 200,
    incremental: bool = False,
    max_bars: Optional[int] = None,
    target_date: Optional[str] = None,
) -> Dict[str, int]:
    """批量下载并缓存。``incremental=True`` 时只补最后一根之后的数据。"""
    root = Path(out_dir)
    daily = root / "daily"
    daily.mkdir(parents=True, exist_ok=True)
    limiter = _Limiter(interval)
    stats = {"ok": 0, "skipped": 0, "empty": 0, "failed": 0}
    failed: List[str] = []
    lock = threading.Lock()
    cutoff = pd.Timestamp(end) - pd.Timedelta(days=refresh_days)
    target = pd.Timestamp(target_date) if target_date else pd.Timestamp(end)

    def work(code: str) -> str:
        path = daily / f"{code}.pkl"
        old = None
        last_date = None
        if path.exists():
            try:
                old = pd.read_pickle(path)
                if not old.empty:
                    last_date = pd.to_datetime(old["date"]).max()
                if old is not None and not old.empty and max_bars and len(old) > max_bars:
                    old = trim_frame(old, max_bars)
                    old.to_pickle(path)
                if (
                    not incremental
                    and old is not None
                    and len(old) >= min_bars
                    and last_date is not None
                    and last_date >= cutoff
                ):
                    return "skipped"
            except Exception:  # noqa: BLE001
                old = None
                last_date = None

        fetch_beg = beg
        if incremental and old is not None and last_date is not None and len(old) >= min_bars:
            # 只跟“市场最后日期”比，不跟自然日 end 比。
            # 这样周末不会空跑，同时某只股票落后会被逐只补上。
            if last_date >= target:
                return "skipped"
            fetch_beg = (last_date + pd.Timedelta(days=1)).strftime("%Y%m%d")

        limiter.wait()
        frame = fetch_kline(
            code, fetch_beg, end,
            market=(markets or {}).get(code),
            adjust=adjust,
        )
        if frame.empty:
            return "skipped" if old is not None and len(old) > 0 else "empty"
        if old is not None and len(old) > 0:
            frame = (
                pd.concat([old, frame], ignore_index=True)
                .drop_duplicates("date", keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )
        frame = trim_frame(frame, max_bars)
        frame.to_pickle(path)
        return "ok"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(work, code): code for code in codes}
        for i, fut in enumerate(as_completed(futures), 1):
            code = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001
                result = "failed"
                logger.warning("%s 失败：%s", code, exc)
            with lock:
                stats[result] += 1
                if result == "failed":
                    failed.append(code)
            if i % 200 == 0 or i == len(futures):
                logger.info(
                    "进度 %d/%d  ok=%d skip=%d empty=%d fail=%d",
                    i, len(futures), stats["ok"], stats["skipped"],
                    stats["empty"], stats["failed"],
                )

    (root / "failed.txt").write_text("\n".join(failed), encoding="utf-8")
    return stats


def load_cache(
    code: str,
    root: str | Path = "data/reversal",
) -> pd.DataFrame:
    path = Path(root) / "daily" / f"{code}.pkl"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_pickle(path)


def market_last_date(root: str | Path = "data/reversal") -> pd.Timestamp:
    """用缓存里出现最多的最后交易日作为市场最新交易日。"""
    daily = Path(root) / "daily"
    counts: Dict[pd.Timestamp, int] = {}
    for path in daily.glob("*.pkl"):
        try:
            frame = pd.read_pickle(path, )
            if frame.empty:
                continue
            last = pd.to_datetime(frame["date"]).max()
        except Exception:  # noqa: BLE001
            continue
        counts[last] = counts.get(last, 0) + 1
    if not counts:
        return pd.Timestamp.today().normalize()
    return max(counts.items(), key=lambda kv: kv[1])[0]
