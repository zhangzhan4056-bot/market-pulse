"""质量因子回测（SEC 财报 → 质量分 → 选股）

质量分 = ROE / 毛利率 / 应计质量 / 杠杆 的横截面百分位均值（越大越好）
点时口径：FY<Y> 的数据从 <Y+1>-04-01 起可用（年报披露滞后）

变体：
- 纯质量：质量 top N，等权
- 质量 + 动量：质量前 50% 里，再取 6M 动量 top N
- 动量（对照）：不做质量过滤
- 全部带 SPY 12M 择时（与生产同口径）

用法： python3 scripts/research/sweep_quality.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.backtest.engine import BacktestEngine  # noqa: E402
from core.data.storage import DataStorage  # noqa: E402
from core.strategy.pit_momentum import (  # noqa: E402
    PITUniverse,
    StockMomentumYearlyStrategy,
    load_delistings,
    load_master,
    load_snapshots,
)

ROOT = Path(__file__).resolve().parents[2]
FUND = ROOT / "data" / "research" / "fundamentals"
START = "2012-01-01"     # FY2011 数据 2012-04 可用，故 2012 起
END = "2026-10-26"


def slice_prep(prep, when):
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


class QualityStrategy(StockMomentumYearlyStrategy):
    """quality_mode: pure（纯质量）/ mix（质量前50%再动量）/ mom（纯动量对照）"""

    quality = None          # DataFrame: date × ticker（点时）
    quality_mode = "pure"
    top_n = 20
    cap = 0.10
    use_timing = True
    mom_lookback = 126

    def _generate_weights_fast(self, d):
        closes, vols, n_bars, last = slice_prep(self._prep, d)
        pool = self._eligible_at(d, closes, vols, n_bars, last)
        if self.quality is None or self.quality.empty:
            return {"SHY": 1.0}
        hist = self.quality.loc[: pd.Timestamp(d)]
        if hist.empty:
            return {"SHY": 1.0}
        q = hist.iloc[-1]
        cand = {s: float(q[s]) for s in pool if s in q.index and np.isfinite(q[s])}
        if not cand:
            return {"SHY": 1.0}

        if self.quality_mode == "mom":
            mom = {}
            for s in cand:
                c = closes.get(s)
                if c is None or len(c) < self.mom_lookback + 1:
                    continue
                r = float(c[-1] / c[-self.mom_lookback] - 1)
                if r > 0:
                    mom[s] = r
            top = sorted(mom.items(), key=lambda kv: -kv[1])[: self.top_n]
        elif self.quality_mode == "mix":
            half = sorted(cand.items(), key=lambda kv: -kv[1])[: max(self.top_n * 3, 60)]
            mom = {}
            for s, _ in half:
                c = closes.get(s)
                if c is None or len(c) < self.mom_lookback + 1:
                    continue
                r = float(c[-1] / c[-self.mom_lookback] - 1)
                if r > 0:
                    mom[s] = r
            top = sorted(mom.items(), key=lambda kv: -kv[1])[: self.top_n]
        else:  # pure
            top = sorted(cand.items(), key=lambda kv: -kv[1])[: self.top_n]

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


def build_quality_panel(q: pd.DataFrame, tk: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """把 (cik, fiscal_year) 的质量分转成 (date × ticker) 的点时矩阵"""
    m = q.merge(tk, on="cik", how="inner")
    m = m[["ticker", "fiscal_year", "quality"]].dropna()
    m["available"] = pd.to_datetime(m["fiscal_year"].astype(str) + "-04-01")
    rows = {}
    for d in dates:
        sub = m[m["available"] <= d]
        if sub.empty:
            continue
        latest = sub.groupby("ticker")["fiscal_year"].max()
        keep = sub.merge(latest.rename("latest"), left_on="ticker", right_index=True)
        keep = keep[keep.fiscal_year == keep.latest]
        rows[d] = keep.set_index("ticker")["quality"]
    return pd.DataFrame(rows).T


def stats(nav):
    nav = nav.dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    dd = float((nav / nav.cummax() - 1).min())
    m = nav.resample("ME").last().dropna()
    roll = [(m.iloc[i + 36] / m.iloc[i]) ** (1 / 3) - 1 for i in range(len(m) - 36)] if len(m) > 37 else []
    return {
        "cagr": round(cagr * 100, 1), "max_dd": round(dd * 100, 1),
        "calmar": round(cagr / abs(dd), 2) if dd < 0 else np.nan,
        "3y_med": round(float(np.median(roll)) * 100, 1) if roll else np.nan,
        "3y_worst": round(float(np.min(roll)) * 100, 1) if roll else np.nan,
    }


def main() -> int:
    qp = FUND / "quality_annual.csv"
    tp = FUND / "ticker_cik.csv"
    if not qp.exists() or not tp.exists():
        print("缺数据：先跑 python3 scripts/research/fetch_sec_quality.py")
        return 1
    q = pd.read_csv(qp)
    tk = pd.read_csv(tp)
    print(f"质量数据 {len(q)} 行 / {q.cik.nunique()} 家 / {q.fiscal_year.min()}-{q.fiscal_year.max()}")

    st = DataStorage()
    master = load_master()
    data = {}
    for s in sorted(set(master) | {"SPY", "QQQ", "SHY"}):
        df = st.load(s)
        if df is None or df.empty:
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        data[s] = d
    syn = st.load("SHY_SYNTH")
    if syn is not None and not syn.empty:
        s = syn.copy()
        s["date"] = pd.to_datetime(s["date"])
        data["SHY"] = s
    u = PITUniverse(master=master, delistings=load_delistings(), snapshots=load_snapshots())
    data = u.apply_terminal_events(data)

    # 只需要调仓日（每月首个交易日）的截面，避免对 3000+ 个交易日做 merge
    spy_dates = pd.DatetimeIndex(data["SPY"]["date"]).sort_values()
    spy_dates = spy_dates[(spy_dates >= pd.Timestamp(START) - pd.Timedelta(days=40)) & (spy_dates <= pd.Timestamp(END))]
    cal = [d for i, d in enumerate(spy_dates) if i == 0 or (d.year, d.month) != (spy_dates[i - 1].year, spy_dates[i - 1].month)]
    QP = build_quality_panel(q, tk, pd.DatetimeIndex(cal))
    print(f"质量面板 {QP.shape}（日期 × 股票），覆盖 {QP.notna().sum().sum()} 个有效点")

    eng = BacktestEngine(risk_free_rate=0.03, commission_rate=0.001, warmup_days=0)
    rows = []

    def run(mode, top_n, cap, label):
        s = QualityStrategy(u)
        s.quality = QP
        s.quality_mode = mode
        s.top_n = top_n
        s.cap = cap
        r = eng.run(s, data, start_date=START, end_date=END, rebalance_freq="M",
                    portfolio_dd_brake=False, delist_stale_days=5, pass_full_data=True)
        nav = r.equity_curve
        if nav is None or len(nav) < 2:
            return
        nav = nav.copy()
        nav.index = pd.to_datetime(nav.index)
        st_ = stats(nav)
        st_["label"] = label
        rows.append(st_)
        print(f"{label:28s} CAGR {st_['cagr']:5.1f}%  DD {st_['max_dd']:6.1f}%  "
              f"Calmar {st_['calmar']:5.2f}  3Ymed {st_['3y_med']:5.1f}%  最差3Y {st_['3y_worst']:6.1f}%", flush=True)

    for top_n in (10, 20, 30):
        run("pure", top_n, 0.10, f"纯质量 top{top_n}")
    for top_n in (5, 10):
        run("mix", top_n, 0.15, f"质量前50%+动量 top{top_n}")
    run("mom", 10, 0.15, "纯动量 top10（对照）")

    df = pd.DataFrame(rows).sort_values("calmar", ascending=False)
    out = ROOT / "data" / "research" / "runs" / "quality_factor.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n[written] {out}")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
