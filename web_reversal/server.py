#!/usr/bin/env python3
"""底部背离反转候选：本地查看器。

启动：
    python web_reversal/server.py --port 8765

页面：
    http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import sys
from datetime import datetime, timezone
from email.utils import format_datetime
from xml.sax.saxutils import escape as xml_escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.reversal import ReversalConfig, add_indicators, evaluate  # noqa: E402
from src.reversal_data import load_cache  # noqa: E402
from src.zhongshu import zhongshu_bottom_divergence  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
WINDOW_BARS = 180
CFG = ReversalConfig()


def _num(value, nd: int = 2):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, nd)


def _latest_result_dir() -> Path:
    latest = ROOT / "out" / "reversal" / "latest"
    if (latest / "groups.json").exists():
        return latest
    candidates = sorted((ROOT / "out" / "reversal").glob("*/groups.json"))
    if not candidates:
        raise SystemExit("没有找到 out/reversal/*/groups.json，先运行 daily_reversal.py")
    return candidates[-1].parent


def _idx_of(dates: pd.Series, value) -> Optional[int]:
    stamp = pd.Timestamp(value)
    hits = np.flatnonzero(dates.to_numpy() == stamp)
    return int(hits[0]) if hits.size else None


def _load_signals(result_dir: Path) -> pd.DataFrame:
    path = result_dir / "signals.csv"
    frame = pd.read_csv(path, dtype={"代码": str})
    frame["代码"] = frame["代码"].str.zfill(6)
    return frame


def _summary_from_row(row: pd.Series) -> dict:
    return {
        "code": str(row["代码"]),
        "name": str(row["名称"]),
        "date": str(row["日期"]),
        "close": _num(row["收盘"]),
        "pct": _num(row["涨跌幅%"]),
        "amount": _num(row["成交额亿"]),
        "divergence_count": int(row["连续背离次数"]),
        "h0_date": str(row["H0日期"]),
        "h0_price": _num(row["H0价格"]),
        "drawdown": _num(row["H0回撤%"]),
        "low_date": str(row["最新低点日期"]),
        "low_price": _num(row["最新低点"]),
        "low_age": int(row["低点距今"]),
        "top_date": str(row["顶分型日期"]),
        "top_price": _num(row["顶分型价格"]),
        "reclaim_date": str(row["收回日期"]),
        "reclaim_age": int(row["收回距今"]),
        "low_to_reclaim": int(row["低点到收回"]),
        "rebound": _num(row["低点反弹%"]),
        "stop_price": _num(row["止损参考"]),
        "stop_dist": _num(row["距止损%"]),
        "hist": _num(row["HIST低点"], 4),
        "prev_hist": _num(row["前次HIST"], 4),
    }


def _bars(data: pd.DataFrame, start: int) -> List[dict]:
    bars: List[dict] = []
    for i in range(start, len(data)):
        row = data.iloc[i]
        bars.append({
            "t": i - start,
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "o": _num(row["open"]),
            "h": _num(row["high"]),
            "l": _num(row["low"]),
            "c": _num(row["close"]),
            "pct": _num(row.get("pct_chg")),
            "v": _num(row.get("volume"), 0),
            "a": _num(float(row.get("amount", 0)) / 1e8, 2),
            "dif": _num(row["dif"], 4),
            "dea": _num(row["dea"], 4),
            "hist": _num(row["hist"], 4),
            "ma5": _num(row.get("ma5")),
            "ma10": _num(row.get("ma10")),
            "ma20": _num(row.get("ma20")),
        })
    return bars


class Payload:
    def __init__(self, result_dir: Path) -> None:
        self.result_dir = result_dir
        self.groups_path = result_dir / "groups.json"
        self._mtime = None
        self._detail_cache: Dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        data = json.loads(self.groups_path.read_text(encoding="utf-8"))
        self.data = data
        self.date = str(data["date"])
        self.counts = data.get("counts", {})
        self.pending = data.get("pending", [])
        self.triggered = data.get("triggered", [])
        self.rows = {
            str(row["code"]): {**row, "group": "pending"}
            for row in self.pending
        }
        self.rows.update({
            str(row["code"]): {**row, "group": "triggered"}
            for row in self.triggered
        })
        cfg_data = data.get("config") or {}
        self.cfg = ReversalConfig(
            divergence_mode=cfg_data.get("divergence_mode", "macd_hybrid"),
            zhongshu_filter=bool(cfg_data.get("zhongshu_filter", False)),
        )
        self._mtime = os.stat(self.groups_path).st_mtime
        self._detail_cache.clear()

    def ensure_fresh(self) -> None:
        try:
            mtime = os.stat(self.groups_path).st_mtime
        except OSError:
            return
        if mtime != self._mtime:
            self._load()

    def list_payload(self) -> dict:
        return {
            "date": self.date,
            "counts": self.counts,
            "config": self.data.get("config") or {},
            "pending": self.pending,
            "triggered": self.triggered,
        }

    def legacy_payload(self) -> dict:
        stocks = self.pending + self.triggered
        return {"date": self.date, "count": len(stocks), "stocks": stocks}

    def feed(self, base_url: str) -> str:
        """RSS 2.0：每天只推送 new_today 的票，没有新增就推送一条更新摘要。"""
        base = base_url.rstrip("/")
        generated = self.data.get("generated_at")
        try:
            published = datetime.fromisoformat(generated) if generated else datetime.now(timezone.utc)
        except ValueError:
            published = datetime.now(timezone.utc)
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        pub_date = format_datetime(published)

        items = []
        for row in self.pending + self.triggered:
            if not row.get("new_today"):
                continue
            group = "待收回" if row.get("group") == "pending" else "已收回"
            code = row.get("code", "")
            name = row.get("name", "")
            link = f"{base}/#{code}"
            pct = row.get("pct")
            pct_text = f"{pct:+.2f}%" if isinstance(pct, (int, float)) else "--"
            if group == "待收回":
                desc = (
                    f"底分型已于 {row.get('bottom_confirm_date')} 确认，"
                    f"等待收盘站上顶分型 {row.get('top_price')}（还差 {row.get('distance_to_top')}%）。"
                    f"现价 {row.get('close')}（{pct_text}）。"
                )
            else:
                desc = (
                    f"已于 {row.get('reclaim_date')} 首次收回顶分型 {row.get('top_price')}，"
                    f"进入 15 个交易日观察（第 {int(row.get('days_since_reclaim') or 0) + 1} 天）。"
                    f"现价 {row.get('close')}（{pct_text}）。"
                )
            items.append({
                "title": f"【{group}】{code} {name}",
                "link": link,
                "guid": f"{link}?date={self.date}",
                "description": desc,
                "pubDate": pub_date,
            })

        if not items:
            counts = self.counts
            items.append({
                "title": f"DeepReversal 每日更新 · {self.date}",
                "link": base,
                "guid": f"{base}/?date={self.date}",
                "description": (
                    f"今日无新增。当前待收回 {counts.get('pending', 0)} 只，"
                    f"已收回 {counts.get('triggered', 0)} 只。"
                ),
                "pubDate": pub_date,
            })

        parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<rss version="2.0"><channel>',
            f"<title>DeepReversal 底部背离观察池</title>",
            f"<link>{xml_escape(base)}</link>",
            "<description>底分型已确认（待收回）与已收回顶分型的 A 股观察池</description>",
            "<language>zh-cn</language>",
            f"<lastBuildDate>{pub_date}</lastBuildDate>",
        ]
        for item in items:
            parts.extend([
                "<item>",
                f"<title>{xml_escape(item['title'])}</title>",
                f"<link>{xml_escape(item['link'])}</link>",
                f'<guid isPermaLink="false">{xml_escape(item["guid"])}</guid>',
                f"<description>{xml_escape(item['description'])}</description>",
                f"<pubDate>{item['pubDate']}</pubDate>",
                "</item>",
            ])
        parts.append("</channel></rss>")
        return "".join(parts)

    def detail(self, code: str) -> Optional[dict]:
        if code in self._detail_cache:
            return self._detail_cache[code]
        row = self.rows.get(code)
        if row is None:
            return None
        summary = {**row, "date": self.date}
        frame = load_cache(code, ROOT / "data" / "reversal")
        if frame.empty:
            return {"summary": summary, "error": "本地没有该股票日线缓存"}

        _, diag = evaluate(frame, self.cfg, code=code, name=summary.get("name", ""))
        data = add_indicators(frame, self.cfg)
        for window in (5, 10, 20):
            data[f"ma{window}"] = data["close"].rolling(window).mean()
        start = max(0, len(data) - WINDOW_BARS)
        dates = pd.to_datetime(data["date"])

        def idx_of(value) -> Optional[int]:
            if value is None:
                return None
            return _idx_of(dates, value)

        h0_idx = idx_of(summary.get("h0_date"))
        low_idx = idx_of(summary.get("low_date"))
        top_idx = idx_of(summary.get("top_date"))
        claim_idx = idx_of(summary.get("reclaim_date"))

        def point(idx: Optional[int], price) -> Optional[dict]:
            if idx is None or idx < start or idx >= len(data):
                return None
            return {
                "t": idx - start,
                "date": dates.iloc[idx].strftime("%Y-%m-%d"),
                "price": _num(price),
            }

        h0 = point(h0_idx, summary.get("h0_price"))
        low = point(low_idx, summary.get("low_price"))
        top = point(top_idx, summary.get("top_price"))
        reclaim = point(claim_idx, summary.get("top_price"))

        pivots = []
        chain = []
        hist_by_idx: Dict[int, float] = {}
        divs = []
        pairs = diag.get("divergences") or []
        for pair in pairs:
            hist_by_idx[pair.prev_low.idx] = pair.prev_hist
            hist_by_idx[pair.low.idx] = pair.hist

        for pivot in diag.get("pivots", []):
            if start <= pivot.idx < len(data):
                pivots.append({
                    "t": pivot.idx - start,
                    "kind": pivot.kind,
                    "date": dates.iloc[pivot.idx].strftime("%Y-%m-%d"),
                    "price": _num(pivot.price),
                    "confirmed": pivot.confirmed,
                })
            if h0_idx is not None and low_idx is not None and h0_idx <= pivot.idx <= low_idx:
                chain.append({
                    "kind": "H0" if pivot.idx == h0_idx else pivot.kind,
                    "date": dates.iloc[pivot.idx].strftime("%Y-%m-%d"),
                    "price": _num(pivot.price),
                    "hist": _num(hist_by_idx.get(pivot.idx), 4) if pivot.kind == "L" else None,
                })
        for pair in pairs:
            pt = pair.prev_low.idx - start
            ct = pair.low.idx - start
            if pt >= 0 and ct >= 0:
                divs.append({
                    "prev_t": pt,
                    "t": ct,
                    "prev_date": dates.iloc[pair.prev_low.idx].strftime("%Y-%m-%d"),
                    "date": dates.iloc[pair.low.idx].strftime("%Y-%m-%d"),
                    "prev_price": _num(pair.prev_low.price),
                    "price": _num(pair.low.price),
                    "prev_hist": _num(pair.prev_hist, 4),
                    "hist": _num(pair.hist, 4),
                    "is_divergence": bool(pair.is_divergence),
                })

        bottom = None
        if summary.get("bottom_date") and summary.get("bottom_confirm_date"):
            bt = pd.Timestamp(summary["bottom_date"])
            ct = pd.Timestamp(summary["bottom_confirm_date"])
            bi = idx_of(summary["bottom_date"])
            ci = idx_of(summary["bottom_confirm_date"])
            if bi is not None and bi >= start:
                bottom = {
                    "t": bi - start,
                    "date": bt.strftime("%Y-%m-%d"),
                    "price": _num(summary.get("low_price")),
                    "confirm_t": (ci - start) if ci is not None and ci >= start else None,
                    "confirm_date": ct.strftime("%Y-%m-%d"),
                }

        # 中枢 + 力度（即使未开启过滤也展示，作为参考）
        zr = None
        pivots_all = diag.get("pivots") or []
        if pivots_all:
            zr = zhongshu_bottom_divergence(data, pivots_all, self.cfg)
        zhongshu = None
        if zr is not None:
            zhongshu = {
                "ok": bool(zr.ok),
                "reason": zr.reason,
                "count": len(zr.zhongshus or []),
                "area_last": _num(zr.area_last, 4),
                "area_prev": _num(zr.area_prev, 4),
                "last_low_date": (
                    dates.iloc[zr.last_low.idx].strftime("%Y-%m-%d")
                    if zr.last_low is not None else None
                ),
                "last_low_price": _num(zr.last_low.price) if zr.last_low is not None else None,
            }

        def _stage(key, label, ok, detail, status=None):
            return {"key": key, "label": label, "status": status or ("ok" if ok else "fail"),
                    "detail": detail}

        pending = summary.get("group") == "pending"
        stages = [
            _stage("trend", "下跌结构", bool(summary.get("h0_price")),
                   f"H0 {summary.get('h0_date')} {summary.get('h0_price')} · 回撤 {summary.get('drawdown')}%"),
            _stage("divergence", "连续底背离", int(summary.get("divergence_count") or 0) >= 2,
                   f"连续 {summary.get('divergence_count')} 次"),
            _stage("fractal", "底分型", bool(summary.get("bottom_confirm_date")),
                   f"{summary.get('bottom_date')} 形成 · {summary.get('bottom_confirm_date')} 确认"),
            _stage("top", "上一个顶分型", bool(summary.get("top_price")),
                   f"{summary.get('top_date')} · {summary.get('top_price')}"),
        ]
        if pending:
            stages.append(_stage("reclaim", "收回顶分型", False,
                                 f"尚未收回，距顶线 {summary.get('distance_to_top')}%", "pending"))
        else:
            stages.append(_stage("reclaim", "收回顶分型", True,
                                 f"已于 {summary.get('reclaim_date')} 收回，观察 {summary.get('days_since_reclaim')} 天"))
        if zhongshu is not None:
            stages.append(_stage("zhongshu", "中枢 / 力度", zhongshu["ok"],
                                 f"中枢 {zhongshu['count']} 个 · 面积 {zhongshu['area_last']}/{zhongshu['area_prev']} · {zhongshu['reason']}",
                                 "ok" if zhongshu["ok"] else "warn"))

        logic = {
            "group": summary.get("group"),
            "stage": diag.get("stage"),
            "reason": diag.get("reason"),
            "stages": stages,
            "zhongshu": zhongshu,
        }

        payload = {
            "summary": summary,
            "bars": _bars(data, start),
            "pivots": pivots,
            "chain": chain,
            "divergences": divs,
            "h0": h0,
            "low": low,
            "top": top,
            "bottom": bottom,
            "reclaim": reclaim,
            "logic": logic,
            "window": {
                "bars": len(data) - start,
                "start": dates.iloc[start].strftime("%Y-%m-%d"),
                "end": dates.iloc[-1].strftime("%Y-%m-%d"),
                "adjust": "qfq",
            },
            "error": None,
        }
        self._detail_cache[code] = payload
        return payload


class Handler(BaseHTTPRequestHandler):
    server_version = "ReversalViewer/1.0"
    payload: Payload

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8", status)

    def _file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self._json({"error": "not found"}, 404)
            return
        mime, _ = mimetypes.guess_type(str(path))
        self._send(path.read_bytes(), mime or "application/octet-stream")

    def do_GET(self) -> None:  # noqa: N802
        self.payload.ensure_fresh()
        path = unquote(urlparse(self.path).path)
        if path == "/api/health":
            counts = self.payload.counts
            self._json({
                "ok": True,
                "date": self.payload.date,
                "generated_at": self.payload.data.get("generated_at"),
                **counts,
            })
            return
        if path == "/api/groups":
            self._json(self.payload.list_payload())
            return
        if path in ("/feed.xml", "/rss.xml"):
            public = getattr(self.server, "public_url", "") or ""
            if public:
                base = public.rstrip("/")
            else:
                proto = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip()
                host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
                base = f"{proto}://{host}".rstrip("/")
            body = self.payload.feed(base).encode("utf-8")
            self._send(body, "application/rss+xml; charset=utf-8")
            return
        if path == "/api/stocks":
            self._json(self.payload.legacy_payload())
            return
        if path.startswith("/api/stock/"):
            code = path.rsplit("/", 1)[-1].zfill(6)
            detail = self.payload.detail(code)
            if detail is None:
                self._json({"error": "unknown code"}, 404)
            else:
                self._json(detail)
            return
        if path in ("/", "/index.html"):
            self._file(STATIC / "index.html")
            return
        if path.startswith("/static/"):
            name = path[len("/static/"):]
            allowed = {
                "app.js", "style.css",
                "vendor/klinecharts.min.js",
                "vendor/LICENSE-klinecharts",
                "vendor/NOTICE-klinecharts",
            }
            if name not in allowed:
                self._json({"error": "not found"}, 404)
                return
            self._file(STATIC / name)
            return
        self._json({"error": "not found"}, 404)


def main() -> int:
    parser = argparse.ArgumentParser(description="底部背离反转候选查看器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--date", default=None, help="out/reversal/<date>，默认最新")
    parser.add_argument("--public-url", default=os.environ.get("DEEPREVERSAL_PUBLIC_URL", ""), help="RSS 里使用的公网地址")
    args = parser.parse_args()

    result_dir = (ROOT / "out" / "reversal" / args.date) if args.date else _latest_result_dir()
    if not (result_dir / "groups.json").exists():
        print(f"找不到 {result_dir / 'groups.json'}", file=sys.stderr)
        return 1

    Handler.payload = Payload(result_dir)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.public_url = args.public_url
    url = f"http://{args.host}:{args.port}"
    counts = Handler.payload.counts
    print(
        f"底部背离反转查看器: {url}  ({Handler.payload.date}, "
        f"待收回 {counts.get('pending', 0)} / 已收回 {counts.get('triggered', 0)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
