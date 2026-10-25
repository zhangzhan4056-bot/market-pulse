"""点时动态宇宙 · 成长动量（研究专用，不进 P3 / 生产）

与生产的唯一差别：候选池在调仓日按机械规则重建，不用 2019 静态快照。
选股/加权（3M 动量 top8，w∝3M，clip 20% 不回补）与 StockMomentumGrowthStrategy 一致。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.strategy.strategies import StockMomentumGrowthStrategy

ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_DIR = ROOT / "data" / "research" / "universe"


@dataclass
class EligibilityConfig:
    """调仓日 T 的机械入选阈值（只用 ≤T 信息）"""

    seasoning_days: int = 252      # 上市满 1 年（交易日）
    price_floor: float = 5.0
    liq_window: int = 21
    liq_min_dollar: float = 10e6
    stale_days: int = 10           # 最后一根价距 T 超过该交易日数 = 不存活
    min_history: int = 66          # 对齐生产 min_history


@dataclass
class DelistInfo:
    ticker: str
    delist_date: str
    final_price: float
    treatment: str  # zero | last_price_cashout | unknown | alive
    note: str


def load_delistings(path: Optional[Path] = None) -> Dict[str, DelistInfo]:
    path = path or (UNIVERSE_DIR / "delistings.csv")
    out: Dict[str, DelistInfo] = {}
    if not path.exists():
        return out
    with path.open() as f:
        for row in csv.DictReader(f):
            t = row["ticker"].strip().upper()
            try:
                fp = float(row.get("final_price") or 0.0)
            except ValueError:
                fp = 0.0
            out[t] = DelistInfo(
                ticker=t,
                delist_date=(row.get("delist_date") or "").strip(),
                final_price=fp,
                treatment=(row.get("treatment") or "unknown").strip(),
                note=(row.get("note") or "").strip(),
            )
    return out


def load_master(path: Optional[Path] = None) -> List[str]:
    """下载名单 = 快照并集（不含 SPY/QQQ/SHY，由策略层追加）"""
    path = path or (UNIVERSE_DIR / "sp500_snapshots.csv")
    tickers = set()
    if not path.exists():
        return []
    with path.open() as f:
        for row in csv.DictReader(f):
            t = (row.get("ticker") or "").strip().upper()
            if t:
                tickers.add(t)
    return sorted(tickers)


class PITUniverse:
    """点时宇宙：母池 + 机械入选规则 + 终局事件"""

    def __init__(
        self,
        master: Optional[List[str]] = None,
        delistings: Optional[Dict[str, DelistInfo]] = None,
        cfg: Optional[EligibilityConfig] = None,
    ):
        self.master_list = master if master is not None else load_master()
        self.delistings = delistings if delistings is not None else load_delistings()
        self.cfg = cfg or EligibilityConfig()
        self._master_set = set(self.master_list)

    def master(self) -> List[str]:
        return list(self.master_list)

    def is_alive(self, ticker: str, as_of) -> bool:
        info = self.delistings.get(ticker.upper())
        if info is None or info.treatment == "alive":
            return True
        if not info.delist_date:
            return True
        return str(info.delist_date) > _as_of_str(as_of)

    def eligible_at(
        self,
        as_of,
        closes: Dict[str, pd.Series],
        volumes: Dict[str, pd.Series],
        n_bars: Optional[Dict[str, int]] = None,
        last_dates: Optional[Dict[str, object]] = None,
    ) -> List[str]:
        """调仓日 T 的合格名单。closes/volumes 必须已截断到 date ≤ T。

        n_bars: 每个 symbol 在 ≤T 的全量 bar 数（用于 seasoning）。
        不传则用 len(close)，此时 closes 必须是 ≤T 全量历史，不能是 tail 窗口。
        last_dates: 每个 symbol 最后一根 bar 的日期。缺数段（最后价距 T 超过
            cfg.stale_days 个交易日）= 不存活，不入选（2005–2008 洞里的票会被
            旧价刷出动量，必须挡掉）。
        """
        cfg = self.cfg
        as_of_ts = _to_ts(as_of)
        out: List[str] = []
        for ticker in self.master_list:
            close = closes.get(ticker)
            if close is None or len(close) < cfg.min_history:
                continue
            if not self.is_alive(ticker, as_of):
                continue
            if last_dates is not None and ticker in last_dates:
                ld = _to_ts(last_dates[ticker])
                gap = int(np.busday_count(ld.date(), as_of_ts.date()))
                if gap > cfg.stale_days:
                    continue
            nb = n_bars.get(ticker) if n_bars is not None else len(close)
            if nb is None or nb < cfg.seasoning_days:
                continue
            last = float(close.iloc[-1])
            if last < cfg.price_floor:
                continue
            vol = volumes.get(ticker)
            if vol is not None and len(vol) > 0:
                w = min(cfg.liq_window, len(vol))
                dollar = (close.tail(w) * vol.tail(w)).median()
                if dollar < cfg.liq_min_dollar:
                    continue
            out.append(ticker)
        return out

    def apply_terminal_events(
        self, all_data: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """treatment=zero 的票在 delist_date 写 close=0，实现 −100%。"""
        patched: Dict[str, pd.DataFrame] = dict(all_data)
        for ticker, info in self.delistings.items():
            if info.treatment != "zero" or not info.delist_date:
                continue
            df = patched.get(ticker)
            if df is None or df.empty:
                # 无价格也塞一根 0 bar，保证持仓能归零
                patched[ticker] = pd.DataFrame(
                    {
                        "date": [_to_ts(info.delist_date)],
                        "open": [0.0],
                        "high": [0.0],
                        "low": [0.0],
                        "close": [0.0],
                        "volume": [0.0],
                    }
                )
                continue
            d = df.copy()
            dates = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
            if (dates == info.delist_date).any():
                d.loc[dates == info.delist_date, ["open", "high", "low", "close"]] = 0.0
            else:
                extra_date = _to_ts(info.delist_date)
                if pd.api.types.is_datetime64_any_dtype(d["date"]):
                    extra_val = extra_date
                else:
                    extra_val = info.delist_date
                extra = pd.DataFrame(
                    {
                        "date": [extra_val],
                        "open": [0.0],
                        "high": [0.0],
                        "low": [0.0],
                        "close": [0.0],
                        "volume": [0.0],
                    }
                )
                d = pd.concat([d, extra], ignore_index=True)
            d = d.sort_values("date").reset_index(drop=True)
            patched[ticker] = d
        return patched


class PITStockMomentumStrategy(StockMomentumGrowthStrategy):
    """成长动量·PIT长回测

    参数与生产 StockMomentumGrowthStrategy 完全一致；
    仅候选池 = PITUniverse.eligible_at(T)。
    """

    name = "成长动量·PIT长回测"
    description = "点时动态宇宙 3M 动量 top8 动量加权（研究）"
    category = "趋势动量"
    rebalance_freq: str = "M"

    def __init__(self, universe: Optional[PITUniverse] = None):
        self.universe = universe or PITUniverse()
        # 与生产一致的参数（显式钉住，避免父类日后漂移）
        self.mom_lookback = 63
        self.top_n = 8
        self.stock_budget = 1.0
        self.defense_budget = 0.0
        self.min_history = 66
        self.per_name_cap = 0.20
        self.portfolio_dd_brake = False
        self.dd_halve = -0.30
        self.dd_flatten = -0.40
        self.dd_restore = None
        self.dd_brake_intraday = False
        self.stock_universe = {t: t for t in self.universe.master()}
        self.full_universe = dict(self.stock_universe)
        for s in ("SPY", "QQQ", "SHY"):
            self.full_universe[s] = s

    def get_all_symbols(self) -> List[str]:
        return list(self.full_universe.keys())

    def generate_weights(
        self,
        current_date: pd.Timestamp,
        all_data: Dict[str, pd.DataFrame],
        lookback_days: int = 252,
    ) -> Dict[str, float]:
        # 全量 ≤T 历史：seasoning 用 n_bars，动量只看末 63
        as_of_str = _as_of_str(current_date)
        closes: Dict[str, pd.Series] = {}
        volumes: Dict[str, pd.Series] = {}
        n_bars: Dict[str, int] = {}
        last_dates: Dict[str, object] = {}
        for symbol, df in all_data.items():
            if df is None or df.empty:
                continue
            dcol = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            sub = df[dcol <= as_of_str]
            if len(sub) == 0:
                continue
            closes[symbol] = sub["close"].reset_index(drop=True)
            volumes[symbol] = sub["volume"].reset_index(drop=True)
            n_bars[symbol] = len(sub)
            last_dates[symbol] = sub["date"].iloc[-1]

        pool = self.universe.eligible_at(
            current_date, closes, volumes, n_bars=n_bars, last_dates=last_dates
        )
        sliced = closes  # 动量/防御腿直接用 ≤T 序列

        returns: Dict[str, float] = {}
        for symbol in pool:
            close = sliced.get(symbol)
            if close is None or len(close) < self.min_history:
                continue
            ret = close.iloc[-1] / close.iloc[-self.mom_lookback] - 1
            if ret > 0:
                returns[symbol] = ret

        weights: Dict[str, float] = {}
        if returns:
            ranked = sorted(returns.items(), key=lambda x: x[1], reverse=True)[: self.top_n]
            total_ret = sum(r for _, r in ranked)
            if total_ret > 0:
                for s, r in ranked:
                    w = self.stock_budget * r / total_ret
                    if w > self.per_name_cap:
                        w = self.per_name_cap
                    weights[s] = w

        for s, w in self._defense_leg(sliced).items():
            weights[s] = weights.get(s, 0.0) + w

        return {s: w for s, w in weights.items() if w > 1e-6}


def _to_ts(as_of) -> pd.Timestamp:
    return as_of if isinstance(as_of, pd.Timestamp) else pd.Timestamp(str(as_of))


def _as_of_str(as_of) -> str:
    return _to_ts(as_of).strftime("%Y-%m-%d")
