"""点时动态宇宙 · 成长动量

- `YearlySP500PoolStrategy`（成长动量·年度池）：当年 S&P 成分 ∩ 机械入选，进 P3
- `PITStockMomentumStrategy`（成长动量·PIT长回测）：母池并集无成员过滤，研究长回测走
  `scripts/research/report_pit_backtest.py`，不进 P3
选股/加权（3M 动量 top8，w∝3M，clip 20% 不回补）与 StockMomentumGrowthStrategy 一致。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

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


def load_snapshots(path: Optional[Path] = None) -> List[Tuple[str, Set[str]]]:
    """年度 S&P 成分快照，按 snapshot_date 升序。

    每项 = (snapshot_date, ticker 集合)。成员过滤只允许用 ≤T 的最右快照。
    """
    path = path or (UNIVERSE_DIR / "sp500_snapshots.csv")
    by_date: Dict[str, Set[str]] = {}
    if not path.exists():
        return []
    with path.open() as f:
        for row in csv.DictReader(f):
            d = (row.get("snapshot_date") or "").strip()
            t = (row.get("ticker") or "").strip().upper()
            if d and t:
                by_date.setdefault(d, set()).add(t)
    return [(d, by_date[d]) for d in sorted(by_date)]


class PITUniverse:
    """点时宇宙：母池 + 机械入选规则 + 终局事件"""

    def __init__(
        self,
        master: Optional[List[str]] = None,
        delistings: Optional[Dict[str, DelistInfo]] = None,
        cfg: Optional[EligibilityConfig] = None,
        snapshots: Optional[List[Tuple[str, Set[str]]]] = None,
    ):
        self.master_list = master if master is not None else load_master()
        self.delistings = delistings if delistings is not None else load_delistings()
        self.cfg = cfg or EligibilityConfig()
        self.snapshots = snapshots  # None = 不做成员过滤（并集 PIT）
        self._master_set = set(self.master_list)

    def master(self) -> List[str]:
        return list(self.master_list)

    def members_at(self, as_of) -> Optional[Set[str]]:
        """≤T 的最右年度快照成员；无快照配置返回 None（不过滤）。

        T 早于首个快照返回空集——比拿未来/首年名单更安全。
        """
        if self.snapshots is None:
            return None
        t = _as_of_str(as_of)
        best: Optional[Set[str]] = set()
        for snap_date, tickers in self.snapshots:
            if snap_date <= t:
                best = tickers
            else:
                break
        return set(best) if best is not None else set()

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
        members: Optional[Set[str]] = None,
    ) -> List[str]:
        """调仓日 T 的合格名单。closes/volumes 必须已截断到 date ≤ T。

        n_bars: 每个 symbol 在 ≤T 的全量 bar 数（用于 seasoning）。
        不传则用 len(close)，此时 closes 必须是 ≤T 全量历史，不能是 tail 窗口。
        last_dates: 每个 symbol 最后一根 bar 的日期。缺数段（最后价距 T 超过
            cfg.stale_days 个交易日）= 不存活，不入选（2005–2008 洞里的票会被
            旧价刷出动量，必须挡掉）。
        members: 当年指数成分过滤；None 不过滤（并集 PIT）。传入集合则非成员直接跳过。
        """
        cfg = self.cfg
        as_of_ts = _to_ts(as_of)
        out: List[str] = []
        # 值可以是 pd.Series 也可以是 numpy 数组（回测提速路径直接传切片视图）
        for ticker in self.master_list:
            if members is not None and ticker not in members:
                continue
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
            close_arr = np.asarray(close, dtype=float)
            last = float(close_arr[-1])
            if last < cfg.price_floor:
                continue
            vol = volumes.get(ticker)
            if vol is not None and len(vol) > 0:
                vol_arr = np.asarray(vol, dtype=float)
                w = min(cfg.liq_window, len(vol_arr))
                window = close_arr[len(close_arr) - w :] * vol_arr[len(vol_arr) - w :]
                dollar = np.nanmedian(window)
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
    delist_stale_days = 5  # 真退市 cashout（研究口径；生产引擎默认 None 不改）
    # 市场择时：SPY 12M ≤ 0 时降风险。0=不择时（研究默认），0.5=半仓，1.0=全现金
    regime_scale: float = 0.0

    # 回测提速：engine.run(pass_full_data=True) 会先调 prepare(all_data)，
    # 把每只票的 date/close/volume 转成 numpy 数组；之后每次调仓只做 searchsorted
    # 切片，不再对 600+ 只票做 to_datetime/strftime/boolean mask（原来 7 分钟/次）
    _prep: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None

    def prepare(self, all_data: Dict[str, pd.DataFrame]):
        prep = {}
        for sym, df in all_data.items():
            if df is None or df.empty:
                continue
            dates = pd.to_datetime(df["date"]).to_numpy(dtype="datetime64[ns]")
            prep[sym] = (
                dates,
                pd.to_numeric(df["close"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
            )
        self._prep = prep
        return self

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

    def _eligible_at(
        self,
        current_date,
        closes: Dict[str, pd.Series],
        volumes: Dict[str, pd.Series],
        n_bars: Dict[str, int],
        last_dates: Dict[str, object],
    ) -> List[str]:
        return self.universe.eligible_at(
            current_date, closes, volumes, n_bars=n_bars, last_dates=last_dates
        )

    def generate_weights(
        self,
        current_date: pd.Timestamp,
        all_data: Dict[str, pd.DataFrame],
        lookback_days: int = 252,
    ) -> Dict[str, float]:
        if self._prep:
            return self._generate_weights_fast(current_date)

        # 兜底路径（不经过 prepare 的调用方，如单元测试）：pandas 切片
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

        pool = self._eligible_at(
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

        return self._weights_from_returns(returns, self._defense_leg(sliced))

    def _apply_regime(
        self, weights: Dict[str, float], closes: Dict[str, object], current_date
    ) -> Dict[str, float]:
        """SPY 12M ≤ 0 → 按 regime_scale 降仓，释放的仓位进 SHY。"""
        if self.regime_scale <= 0 or not weights:
            return weights
        spy = closes.get("SPY")
        if spy is None:
            return weights
        arr = np.asarray(spy, dtype=float)
        if len(arr) < 252 or float(arr[-252]) <= 0:
            return weights
        if arr[-1] / arr[-252] - 1 > 0:
            return weights
        w = {k: v * (1 - self.regime_scale) for k, v in weights.items()}
        w["SHY"] = w.get("SHY", 0.0) + self.regime_scale
        return {k: v for k, v in w.items() if v > 1e-6}

    def _generate_weights_fast(self, current_date: pd.Timestamp) -> Dict[str, float]:
        t = np.datetime64(pd.Timestamp(current_date).to_datetime64())
        closes: Dict[str, np.ndarray] = {}
        volumes: Dict[str, np.ndarray] = {}
        n_bars: Dict[str, int] = {}
        last_dates: Dict[str, object] = {}
        for sym, (dates, close, vol) in self._prep.items():
            n = int(np.searchsorted(dates, t, side="right"))
            if n == 0:
                continue
            closes[sym] = close[:n]
            volumes[sym] = vol[:n]
            n_bars[sym] = n
            last_dates[sym] = dates[n - 1]

        pool = self._eligible_at(current_date, closes, volumes, n_bars, last_dates)

        returns: Dict[str, float] = {}
        for symbol in pool:
            close = closes.get(symbol)
            if close is None or len(close) < self.min_history:
                continue
            last = float(close[-1])
            base = float(close[-self.mom_lookback])
            if base <= 0:
                continue
            ret = last / base - 1
            if ret > 0:
                returns[symbol] = ret

        weights = self._weights_from_returns(returns, self._defense_leg(closes))
        return self._apply_regime(weights, closes, current_date)


class YearlySP500PoolStrategy(PITStockMomentumStrategy):
    """成长动量·年度池

    候选池 = 当年 S&P 成分（≤T 最右年度快照）∩ 机械入选规则。
    池每年滚动，可执行；不用 2019 静态 55 股快照（避免幸存者偏差伪回测）。
    选股/加权与生产 StockMomentumGrowthStrategy 一致。
    """

    name = "成长动量·年度池·对照"
    description = (
        "当年 S&P 成分 ∩ 机械入选，3M 动量 top8 动量加权；池每年滚动（旧参数对照）"
    )
    category = "趋势动量"
    rebalance_freq: str = "M"

    # P3 _growth_symbols_for 读类属性；必须是全量母池而非 55 股
    _master_tickers: List[str] = load_master()
    stock_universe: Dict[str, str] = {t: t for t in _master_tickers}
    full_universe: Dict[str, str] = {
        **stock_universe,
        "SPY": "SPY",
        "QQQ": "QQQ",
        "SHY": "SHY",
    }

    def __init__(self, universe: Optional[PITUniverse] = None):
        u = universe or PITUniverse(
            master=load_master(),
            snapshots=load_snapshots(),
        )
        super().__init__(u)

    def _eligible_at(
        self,
        current_date,
        closes: Dict[str, pd.Series],
        volumes: Dict[str, pd.Series],
        n_bars: Dict[str, int],
        last_dates: Dict[str, object],
    ) -> List[str]:
        return self.universe.eligible_at(
            current_date,
            closes,
            volumes,
            n_bars=n_bars,
            last_dates=last_dates,
            members=self.universe.members_at(current_date),
        )


def _to_ts(as_of) -> pd.Timestamp:
    return as_of if isinstance(as_of, pd.Timestamp) else pd.Timestamp(str(as_of))


def _as_of_str(as_of) -> str:
    return _to_ts(as_of).strftime("%Y-%m-%d")


class StockMomentumYearlyStrategy(YearlySP500PoolStrategy):
    """成长动量·年度池（生产，2026-10 起）

    为什么换掉固定 55 股：固定池是「用 2019 年选出的赢家穿越回 2000 年」，属于后视镜。
    同一套规则在固定池上 19.5%，在「当年真实 S&P 成分」上只有 7.8%——虚高 11.7pp。

    参数（全部有样本外验证）：
    - 候选池：当年 S&P 成分（≤T 最右快照）∩ 机械入选（上市 252 日、价格≥$5、21日成交额≥$10M）
    - 选股：6 个月动量 top5（不是 3M/top8——在诚实池子上 7.8% → 14.7%）
    - 配权：w ∝ 6M 涨幅，单票 20% 顶，不回补
    - 择时：SPY 12M ≤ 0 → **全空仓**（100% SHY），DD 从 −68% 收到 −30.5%
    - 单票 15% 顶：top5 × 15% = 最多 75% 仓位，25% 结构性现金
    - 组合：2000-2026 年度池实测 **13.9% / −30.5%**（Calmar 0.46，最差 3 年 **+0.5%**）

    注意：池子每年 1 月滚动，1 月调仓时名单会变，需要重新确认持仓是否还在成分内。
    """

    name = "成长动量·年度池"
    description = "当年 S&P 成分 6M 动量 top5（单票15%）+ SPY 12M 转负全空仓；池每年滚动，无后视镜"
    category = "趋势动量"
    rebalance_freq: str = "M"

    mom_lookback: int = 126
    top_n: int = 5
    per_name_cap: float = 0.15
    regime_scale: float = 1.0   # SPY 12M ≤ 0 → 全空仓（实测比半仓回撤少 5pp、最差 3 年为正）

    def __init__(self, universe: Optional[PITUniverse] = None):
        u = universe or PITUniverse(master=load_master(), snapshots=load_snapshots())
        super().__init__(u)
        # 父类把参数钉在实例上，这里显式覆盖成生产参数
        self.mom_lookback = 126
        self.top_n = 5
        self.min_history = 129
        self.per_name_cap = 0.15
        self.regime_scale = 1.0


class CoreSatelliteStrategy(YearlySP500PoolStrategy):
    """核心卫星：50% QQQ+择时 核心 + 50% 残差动量 top10 卫星

    为什么不是纯动量：2006-2026 普通动量 6.5%/−38%（Calmar 0.17），纯 QQQ+择时 9.8%/−32%（0.31），
    而两者 50/50 混合是 **10.3%/−23.2%（Calmar 0.44）**——回撤比两者都低，因为残差动量与指数低相关。

    卫星定义（残差动量，Blitz/Huij/Martens 2011）：
    - 对 SPY 做 252 日滚动回归，取 12-1 个月的残差累计收益排序
    - top10，w ∝ 残差收益，单票在卫星内 ≤15%
    - 卫星同样吃 SPY 12M 择时：转负时全组合 100% SHY

    回测口径：2006-2026（更早的价格覆盖率 <57%）。
    """

    name = "核心卫星·QQQ+残差动量"
    description = "50% QQQ+择时 + 50% 残差动量 top10；2006-2026 实测 10.3%/−23.2%/Calmar 0.44"
    category = "趋势动量"
    rebalance_freq: str = "M"

    core_w: float = 0.5
    top_n: int = 10
    mom_lookback: int = 252          # 残差窗口 12 个月
    skip_days: int = 21              # 跳过最近 1 个月
    per_name_cap: float = 0.15       # 卫星内部单票上限
    min_history: int = 260
    regime_scale: float = 1.0

    def __init__(self, universe: Optional[PITUniverse] = None):
        # 必须继承 Yearly（带当年成分过滤），不能用 PIT 并集：
        # 并集包含"后来才进指数"的票（CVNA/APP/COIN），会凭空多出 alpha
        u = universe or PITUniverse(master=load_master(), snapshots=load_snapshots())
        super().__init__(u)
        # 父类 __init__ 会把 mom_lookback 钉成 63、per_name_cap 钉成 0.20，
        # 这里必须显式改回「12 个月残差 + 卫星单票 15%」，否则残差窗口会变成 2 个月
        self.mom_lookback = 252
        self.skip_days = 21
        self.top_n = 10
        self.core_w = 0.5
        self.per_name_cap = 0.15
        self.min_history = 260
        self._scores: Optional[pd.DataFrame] = None

    # ---- 残差动量：prepare 时一次性算好 ----
    def prepare(self, all_data: Dict[str, pd.DataFrame]):
        super().prepare(all_data)
        closes = {}
        for sym, (dates, close, vol) in self._prep.items():
            closes[sym] = pd.Series(close, index=pd.to_datetime(dates))
        panel = pd.DataFrame(closes).sort_index()
        panel = panel[~panel.index.duplicated()]
        spy = panel.get("SPY")
        if spy is None:
            self._scores = pd.DataFrame()
            return self
        # 用 SPY 的交易日历做面板索引：全市场并集里有很多个股不交易的日子，
        # 直接按并集要求「整段无缺失」会把所有票都筛掉
        spy = spy.dropna()
        panel = panel.reindex(spy.index)
        cal = panel.index
        month_first = [
            d for i, d in enumerate(cal)
            if i == 0 or (d.year, d.month) != (cal[i - 1].year, cal[i - 1].month)
        ]
        spy_ret = spy.pct_change(fill_method=None)
        pos = {d: i for i, d in enumerate(cal)}
        rows = {}
        window, skip = self.mom_lookback, self.skip_days
        for d in month_first:
            i = pos[d]
            if i < window + skip:
                continue
            w = panel.iloc[i - window : i - skip]
            r = w.pct_change(fill_method=None).iloc[1:]
            m = spy_ret.reindex(r.index)
            ra = r.to_numpy(dtype=float)
            ma = m.to_numpy(dtype=float)
            ok = np.isfinite(ra).all(0) & bool(np.isfinite(ma).all())
            if ok.sum() < 20:
                continue
            sub = ra[:, ok]
            mm = ma
            mc = mm - mm.mean()
            beta = ((sub - sub.mean(0)) * mc[:, None]).sum(0) / ((mc ** 2).sum() + 1e-12)
            resid = (sub - mm[:, None] * beta[None, :]).sum(0)
            out = np.full(ra.shape[1], np.nan)
            out[np.where(ok)[0]] = resid
            rows[d] = pd.Series(out, index=r.columns)
        self._scores = pd.DataFrame(rows).T.sort_index()
        return self

    def _generate_weights_fast(self, current_date: pd.Timestamp) -> Dict[str, float]:
        t = pd.Timestamp(current_date)
        # 1) 核心/现金腿：SPY 12M
        closes: Dict[str, object] = {}
        volumes: Dict[str, object] = {}
        n_bars: Dict[str, int] = {}
        last_dates: Dict[str, object] = {}
        tn = np.datetime64(t.to_datetime64())
        for sym, (dates, close, vol) in self._prep.items():
            n = int(np.searchsorted(dates, tn, side="right"))
            if n == 0:
                continue
            closes[sym] = close[:n]
            volumes[sym] = vol[:n]
            n_bars[sym] = n
            last_dates[sym] = dates[n - 1]
        spy = closes.get("SPY")
        if spy is None or len(spy) < 252:
            return {"SHY": 1.0}
        risk_on = float(spy[-252]) > 0 and spy[-1] / spy[-252] - 1 > 0
        if not risk_on:
            return {"SHY": 1.0}

        weights: Dict[str, float] = {"QQQ": self.core_w}
        # 2) 卫星：残差动量
        if self._scores is not None and not self._scores.empty:
            hist = self._scores.loc[:t]
            if not hist.empty:
                row = hist.iloc[-1]
                pool = self._eligible_at(t, closes, volumes, n_bars, last_dates)
                cand = {
                    s: float(row[s])
                    for s in pool
                    if s in row.index and np.isfinite(row[s]) and row[s] > 0
                }
                top = sorted(cand.items(), key=lambda kv: -kv[1])[: self.top_n]
                if top:
                    tot = sum(x for _, x in top)
                    sat_budget = 1.0 - self.core_w
                    for s, x in top:
                        # 先按卫星内部 100% 归一、单票 ≤15%（= 总仓位 ≤7.5%），再乘卫星预算
                        w = min(x / tot, self.per_name_cap) * sat_budget
                        weights[s] = weights.get(s, 0.0) + w
        used = sum(weights.values())
        if used < 1.0 - 1e-9:
            weights["SHY"] = weights.get("SHY", 0.0) + (1.0 - used)
        return {k: v for k, v in weights.items() if v > 1e-6}


class ResidualMomentumStrategy(CoreSatelliteStrategy):
    """残差动量·卫星（纯卫星，0% 核心）

    与 `CoreSatelliteStrategy` 唯一的区别：core_w=0，100% 押在残差动量 top10 上。
    用途：在 P3 里单独看卫星腿的贡献，以及和 50/50、QQQ+择时 对比。

    2006-2026 实测（cap 15%、SPY 12M 转负全空仓）：24.5% / −37.1% / Calmar 0.66。
    注意：这是**上界**——卫星要求 252 日无缺失，被排除的多是有数据洞的退市票。
    """

    name = "残差动量·卫星"
    description = "残差动量 top10，100% 卫星；2006-2026 上界 24.5%/−37.1%"
    category = "趋势动量"

    def __init__(self, universe: Optional[PITUniverse] = None):
        super().__init__(universe)
        self.core_w = 0.0


def _slice_prep(prep, when):
    """把 prepare() 的 numpy 数组裁到 when 之前（LeaderMomentumStrategy 用）"""
    t = np.datetime64(pd.Timestamp(when).to_datetime64())
    closes, vols, n_bars, last = {}, {}, {}, {}
    for sym, (dates, close, vol) in prep.items():
        n = int(np.searchsorted(dates, t, side="right"))
        if n == 0:
            continue
        closes[sym] = close[:n]
        vols[sym] = vol[:n]
        n_bars[sym] = n
        last[sym] = dates[n - 1]
    return closes, vols, n_bars, last


class LeaderMomentumStrategy(YearlySP500PoolStrategy):
    name = "动态龙头·成交额+动量"
    description = "成交额前 40 里选 12-1 动量最强的 5 只；不写死任何公司"
    category = "趋势动量"
    rebalance_freq = "M"

    size_pool: int = 40
    top_n: int = 5
    cap: float = 0.20
    use_timing: bool = True

    def __init__(self, universe=None):
        # 父类 __init__ 会把 top_n 钉成 8、cap 钉成 0.20 —— 必须显式改回，
        # 否则 P3 里跑的参数和论文/回测里的不一致（今晚第二次踩这个坑）
        u = universe or PITUniverse(master=load_master(), snapshots=load_snapshots())
        super().__init__(u)
        self.size_pool = 40
        self.top_n = 5
        self.cap = 0.20
        self.use_timing = True

    def _generate_weights_fast(self, d):
        closes, vols, n_bars, last = _slice_prep(self._prep, d)
        pool = self._eligible_at(d, closes, vols, n_bars, last)
        if not pool:
            return {"SHY": 1.0}

        # 第一步：规模代理 = 20 日平均成交额
        size = {}
        for s in pool:
            c, v = closes.get(s), vols.get(s)
            if c is None or v is None or len(c) < 21:
                continue
            size[s] = float(np.mean(c[-20:] * v[-20:]))
        big = sorted(size.items(), key=lambda kv: -kv[1])[: self.size_pool]

        # 第二步：12-1 动量
        mom = {}
        for s, _ in big:
            c = closes[s]
            if len(c) < 253:
                continue
            r = float(c[-21] / c[-252] - 1)   # 跳过最近一个月
            if r > 0:
                mom[s] = r
        top = sorted(mom.items(), key=lambda kv: -kv[1])[: self.top_n]

        weights = {}
        if top:
            w = 1.0 / len(top)
            weights = {s: min(w, self.cap) for s, _ in top}

        if self.use_timing:
            spy = closes.get("SPY")
            if spy is not None and len(spy) >= 252 and spy[-252] > 0 and spy[-1] / spy[-252] - 1 <= 0:
                return {"SHY": 1.0}
        used = sum(weights.values())
        if used < 1.0 - 1e-9:
            weights["SHY"] = weights.get("SHY", 0.0) + (1.0 - used)
        return {k: v for k, v in weights.items() if v > 1e-6}
