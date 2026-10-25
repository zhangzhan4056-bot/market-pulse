"""择时信号：SPY 12 个月动量（生产「QQQ+择时」的唯一规则）

    SPY 过去 252 个交易日涨幅 > 0 → 持 QQQ
    否则 → 换 SHY（境内账户用货基/短债 ETF）

为什么单独抽出来：`QQQTimingStrategy`、`scripts/timing_check.py`、
`scripts/daily_sync.py` 的飞书提醒必须用**同一份实现**，否则会出现
「页面说持 QQQ、提醒说换 SHY」这种致命不一致。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

LOOKBACK = 252


def month_first_dates(index: pd.DatetimeIndex) -> List[pd.Timestamp]:
    cal = list(index)
    return [
        d for i, d in enumerate(cal)
        if i == 0 or (d.year, d.month) != (cal[i - 1].year, cal[i - 1].month)
    ]


def signal_frame(spy_close: pd.Series) -> pd.DataFrame:
    """每个月初的信号：date / spy12m / risk_on"""
    s = spy_close.dropna().sort_index()
    rows = []
    for d in month_first_dates(s.index):
        hist = s[s.index <= d]
        if len(hist) < LOOKBACK + 1:
            continue
        rows.append((d, float(hist.iloc[-1] / hist.iloc[-LOOKBACK] - 1)))
    df = pd.DataFrame(rows, columns=["date", "spy12m"])
    df["risk_on"] = df["spy12m"] > 0
    return df


def latest_signal(spy_close: pd.Series) -> Optional[Dict]:
    df = signal_frame(spy_close)
    if df.empty:
        return None
    r = df.iloc[-1]
    return {"date": r["date"], "spy12m": float(r["spy12m"]), "risk_on": bool(r["risk_on"])}


def action_text(risk_on: bool) -> str:
    return "持有 QQQ 100%" if risk_on else "清仓 QQQ，换 SHY（境内用货基/短债）100%"
