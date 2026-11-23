"""数据新鲜度：打开页面就补到最新交易日

为什么不只靠 launchd：
定时任务失败是静默的（只写日志），用户看到的是过期信号。
这里在页面层做一次"兜底补数"，只补当前页面真正需要的少数标的，
且用 st.cache_data 缓存 30 分钟，避免每次交互都打 API。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Iterable, List, Optional, Tuple

import streamlit as st

# 免费版 8 次/分钟；页面兜底只补少数标的，留足间隔
_REFRESH_SLEEP = 2.0
_MAX_FETCH = 8


def latest_expected_trading_day(today: Optional[date] = None) -> date:
    """最近一个应该已收盘的交易日（美股收盘=北京次日凌晨，故取 T-1 的工作日）"""
    d = (today or date.today()) - timedelta(days=1)
    while d.weekday() >= 5:  # 5=周六 6=周日
        d -= timedelta(days=1)
    return d


def db_last_date(symbol: str) -> Optional[str]:
    from core.data.storage import DataStorage

    try:
        d = DataStorage().load(symbol)
        if d is None or d.empty:
            return None
        return str(d["date"].max())[:10]
    except Exception:  # noqa: BLE001
        return None


def is_stale(symbol: str = "SPY", today: Optional[date] = None) -> bool:
    last = db_last_date(symbol)
    if not last:
        return True
    return last < latest_expected_trading_day(today).isoformat()


@st.cache_data(ttl=1800, show_spinner=False)
def refresh_symbols(symbols: Tuple[str, ...]) -> List[str]:
    """补拉指定标的的最近 K 线，返回更新后的（symbol, 最新日期）摘要"""
    import time

    from core.data.manager import DataManager

    dm = DataManager()
    out = []
    for i, sym in enumerate(symbols[:_MAX_FETCH]):
        try:
            df = dm.twelvedata.get_time_series(sym, outputsize=30)
            dm.storage.save(df, sym, "twelvedata")
            out.append(f"{sym}:{str(df['date'].max())[:10]}")
        except Exception:  # noqa: BLE001
            out.append(f"{sym}:失败")
        if i < len(symbols) - 1:
            time.sleep(_REFRESH_SLEEP)
    return out


def ensure_fresh(symbols: Iterable[str], quiet: bool = False) -> List[str]:
    """检查并补数。返回更新摘要（空列表=无需更新或被跳过）"""
    syms = tuple(dict.fromkeys([s for s in symbols if s]))
    if not syms:
        return []
    if not is_stale(syms[0]):
        return []
    # 云端没有 API key：跳过补数，避免每次打开都失败
    try:
        from core.data.config import get_api_key

        if not get_api_key():
            return []
    except Exception:  # noqa: BLE001
        return []
    if not quiet:
        st.info(f"正在补齐最新交易日数据（{len(syms[:_MAX_FETCH])} 个标的）…")
    return refresh_symbols(syms)


def render_data_status(symbol: str = "SPY", compact: bool = False) -> None:
    """统一的数据截止日提示（各页顶部调用）"""
    last = db_last_date(symbol)
    expected = latest_expected_trading_day().isoformat()
    if not last:
        st.error("数据库为空：请先在「市场全景」或运行 `python3 scripts/daily_sync.py` 获取数据")
        return
    if last < expected:
        days = (date.fromisoformat(expected) - date.fromisoformat(last)).days
        st.warning(f"⚠️ 数据截至 **{last}**，落后应有交易日 {days} 天（{expected}）")
    elif not compact:
        st.caption(f"数据截至 **{last}**")
