"""把逐股诊断分成两组：待收回 / 已收回。"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["build_groups"]


def _num(value, nd: int = 2):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, nd)


def _base(diag: dict) -> dict:
    close = float(diag.get("close") or 0)
    low = float(diag.get("low_price") or 0)
    top = float(diag.get("top_price") or 0)
    return {
        "code": str(diag.get("code") or ""),
        "name": str(diag.get("name") or ""),
        "close": _num(close),
        "pct": _num(diag.get("pct_chg")),
        "amount": _num(float(diag.get("amount") or 0) / 1e8),
        "h0_date": diag.get("h0_date").strftime("%Y-%m-%d") if diag.get("h0_date") is not None else None,
        "h0_price": _num(diag.get("h0_price")),
        "drawdown": _num(float(diag.get("drawdown") or 0) * 100, 1),
        "low_date": diag.get("low_date").strftime("%Y-%m-%d") if diag.get("low_date") is not None else None,
        "low_price": _num(low),
        "low_age": int(diag.get("low_age") or 0),
        "bottom_date": diag.get("bottom_date").strftime("%Y-%m-%d") if diag.get("bottom_date") is not None else None,
        "bottom_confirm_date": diag.get("bottom_confirm_date").strftime("%Y-%m-%d") if diag.get("bottom_confirm_date") is not None else None,
        "top_date": diag.get("top_date").strftime("%Y-%m-%d") if diag.get("top_date") is not None else None,
        "top_price": _num(top),
        "divergence_count": int(diag.get("divergence_count") or 0),
        "distance_to_top": _num(float(diag.get("distance_to_top") or 0) * 100, 2),
        "stop_price": _num(low),
        "rebound": _num((close - low) / low * 100, 1) if low > 0 else None,
        "stop_dist": _num((close - low) / close * 100, 1) if close > 0 else None,
    }


def build_groups(
    diags: Sequence[dict],
    latest_date: pd.Timestamp,
    watch_days: int = 15,
) -> Dict[str, object]:
    latest = pd.Timestamp(latest_date)
    pending: List[dict] = []
    triggered: List[dict] = []

    for diag in diags:
        stage = diag.get("stage")
        if diag.get("top_price") is None or diag.get("bottom_confirm_date") is None:
            continue
        item = _base(diag)

        if stage == "reclaim_pending":
            confirm = pd.Timestamp(diag["bottom_confirm_date"])
            item.update(
                group="pending",
                days_pending=int(diag.get("n_bars", 0) - 1 - int(diag.get("bottom_confirm_idx", 0))),
                reclaim_date=None,
                days_since_reclaim=None,
                new_today=bool(confirm.normalize() == latest.normalize()),
            )
            pending.append(item)
            continue

        reclaim = diag.get("reclaim_date")
        age = diag.get("reclaim_age")
        if reclaim is None or age is None:
            continue
        if int(age) < 0 or int(age) > watch_days:
            continue
        item.update(
            group="triggered",
            days_pending=None,
            reclaim_date=pd.Timestamp(reclaim).strftime("%Y-%m-%d"),
            days_since_reclaim=int(age),
            reclaim_age=int(age),
            low_to_reclaim=int(diag.get("low_to_reclaim") or 0),
            new_today=bool(pd.Timestamp(reclaim).normalize() == latest.normalize()),
        )
        triggered.append(item)

    pending.sort(key=lambda x: (not x["new_today"], x["distance_to_top"] if x["distance_to_top"] is not None else 999, -x["low_age"]))
    triggered.sort(key=lambda x: (not x["new_today"], x["days_since_reclaim"] if x["days_since_reclaim"] is not None else 999, x["distance_to_top"] if x["distance_to_top"] is not None else 999))

    return {
        "date": latest.strftime("%Y-%m-%d"),
        "counts": {
            "pending": len(pending),
            "triggered": len(triggered),
            "new_today": sum(1 for x in pending + triggered if x["new_today"]),
        },
        "pending": pending,
        "triggered": triggered,
    }
