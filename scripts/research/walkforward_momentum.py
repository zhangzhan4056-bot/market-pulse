"""动量方案的 walk-forward 检验

**为什么做这个**
- 前面所有参数（6M/12M 窗口、top5/10/15、cap、跳过最近 1 个月、残差 vs 普通动量）
  都是**看着 2006-2026 的结果挑出来的**。这叫样本内优化，回测多好看都不代表未来。
- Walk-forward 模拟「真实交易时的信息约束」：站在第 T 年年初，只用手上已有的数据
  （过去 5 年）选一套参数，然后**只用它交易第 T 年**，再往前走一年。
- 把所有"样本外年份"的收益串起来，才是这套**流程**（而不是这套参数）的真实成绩。

**输出**
1. 样本外净值（2011-2026）：CAGR / MaxDD / Calmar
2. 每年选中的参数分布 → 判断参数是否稳定（年年翻来翻去 = 没有真规律）
3. 对照：固定规则（残差 12-1 top10，不调参）与 QQQ+择时

**局限**
- 候选组合只有 18 个，选参用"过去 5 年 Calmar 最高"，这本身也是一种拟合；
  所以要看的是「样本外衰减幅度」和「参数稳定性」，而不是绝对值。

用法： python3 scripts/research/walkforward_momentum.py
"""

from __future__ import annotations

import sys
from collections import Counter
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

START = "2006-01-01"
END = "2026-10-26"
TRAIN_YEARS = 5
OUT = Path(__file__).resolve().parents[2] / "data" / "research" / "runs"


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


class ScoreStrategy(StockMomentumYearlyStrategy):
    scores = None
    use_timing = True
    cap = 0.15

    def _generate_weights_fast(self, d):
        closes, vols, n_bars, last = slice_prep(self._prep, d)
        pool = self._eligible_at(d, closes, vols, n_bars, last)
        hist = self.scores.loc[: pd.Timestamp(d)]
        if hist.empty:
            return {}
        row = hist.iloc[-1]
        cand = {
            s: float(row[s])
            for s in pool
            if s in row.index and np.isfinite(row[s]) and row[s] > 0
        }
        top = sorted(cand.items(), key=lambda kv: -kv[1])[: self.top_n]
        weights = {}
        if top:
            tot = sum(x for _, x in top)
            if tot > 0:
                weights = {s: min(x / tot, self.cap) for s, x in top}
        if self.use_timing:
            spy = closes.get("SPY")
            if spy is not None and len(spy) >= 252 and spy[-252] > 0 and spy[-1] / spy[-252] - 1 <= 0:
                return {"SHY": 1.0}
        used = sum(weights.values())
        if used < 1.0 - 1e-9:
            weights["SHY"] = weights.get("SHY", 0.0) + (1.0 - used)
        return {k: v for k, v in weights.items() if v > 1e-6}


def build_panel(data):
    closes = {}
    for sym, df in data.items():
        closes[sym] = df.set_index("date")["close"]
    panel = pd.DataFrame(closes).sort_index()
    panel = panel[~panel.index.duplicated()]
    spy = panel["SPY"].dropna()
    return panel.reindex(spy.index)


def residual_scores(panel, window, skip=21):
    spy_ret = panel["SPY"].pct_change(fill_method=None)
    cal = panel.index
    month_first = [
        d for i, d in enumerate(cal)
        if i == 0 or (d.year, d.month) != (cal[i - 1].year, cal[i - 1].month)
    ]
    pos = {d: i for i, d in enumerate(cal)}
    rows = {}
    for d in month_first:
        i = pos[d]
        if i < window + skip:
            continue
        w = panel.iloc[i - window: i - skip]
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
        out = np.full(ra.shape[1], np.nan)
        out[np.where(ok)[0]] = (sub - mm[:, None] * beta[None, :]).sum(0)
        rows[d] = pd.Series(out, index=r.columns)
    return pd.DataFrame(rows).T


def stats(nav):
    nav = nav.dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    dd = float((nav / nav.cummax() - 1).min())
    return cagr * 100, dd * 100, (cagr / abs(dd) if dd < 0 else np.nan)


def main():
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

    panel = build_panel(data)
    print(f"panel {panel.shape}  构建评分矩阵…", flush=True)
    scores = {
        "普通6M": panel / panel.shift(126) - 1,
        "残差12-1": residual_scores(panel, 252),
        "残差6-1": residual_scores(panel, 126),
    }
    # 普通6M 也只在月度首日取（对齐）
    scores["普通6M"] = scores["普通6M"].reindex(scores["残差12-1"].index)

    eng = BacktestEngine(risk_free_rate=0.02, commission_rate=0.001, warmup_days=0)
    navs = {}
    combos = [(name, top, timing) for name in scores for top in (5, 10, 15) for timing in (True, False)]
    print(f"候选 {len(combos)} 个，逐个回测…", flush=True)
    for name, top, timing in combos:
        s = ScoreStrategy(u)
        s.scores = scores[name]
        s.top_n = top
        s.use_timing = timing
        r = eng.run(
            s, data, start_date=START, end_date=END, rebalance_freq="M",
            portfolio_dd_brake=False, delist_stale_days=5, pass_full_data=True,
        )
        nav = r.equity_curve.copy()
        nav.index = pd.to_datetime(nav.index)
        navs[(name, top, timing)] = nav
        c, d, k = stats(nav)
        print(f"  {name:8s} top{top:<2d} 择时{'开' if timing else '关'}  CAGR {c:5.1f}%  DD {d:6.1f}%  Calmar {k:5.2f}", flush=True)

    # ---- walk-forward：每年用过去 5 年 Calmar 选一套，只取下一年 ----
    years = list(range(2011, 2027))
    oos_returns, picks = [], []
    for y in years:
        best = None
        for key, nav in navs.items():
            tr = nav[(nav.index >= pd.Timestamp(f"{y - TRAIN_YEARS}-01-01")) & (nav.index < pd.Timestamp(f"{y}-01-01"))]
            if len(tr) < 200:
                continue
            c, d, k = stats(tr)
            if best is None or k > best[0]:
                best = (k, key)
        if best is None:
            continue
        key = best[1]
        nav = navs[key]
        seg = nav[(nav.index >= pd.Timestamp(f"{y}-01-01")) & (nav.index <= pd.Timestamp(f"{y}-12-31"))]
        if len(seg) > 2:
            oos_returns.append(seg.iloc[-1] / seg.iloc[0] - 1)
            picks.append((y, key))

    eq = np.cumprod([1 + r for r in oos_returns])
    nav_oos = pd.Series(np.concatenate([[1.0], eq]))
    c, d, k = stats(pd.Series(eq, index=pd.date_range(f"{years[0]}-01-01", periods=len(eq), freq="YE")))
    print(f"\n=== Walk-forward 样本外（{years[0]}-{years[-1]}）===")
    print(f"CAGR {c:.1f}%  MaxDD {d:.1f}%  Calmar {k:.2f}")

    print("\n每年选中的参数：")
    for y, key in picks:
        print(f"  {y}: {key[0]} top{key[1]} 择时{'开' if key[2] else '关'}")
    print("\n参数分布:", Counter([p[1] for p in picks]).most_common())

    # 对照：固定规则（残差12-1 top10 择时开）
    fixed = navs[("残差12-1", 10, True)]
    fx = fixed[fixed.index >= f"{years[0]}-01-01"]
    c2, d2, k2 = stats(fx)
    print(f"\n对照·固定 残差12-1 top10 择时开（同期）：CAGR {c2:.1f}%  MaxDD {d2:.1f}%  Calmar {k2:.2f}")

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"year": y, "score": k[0], "top": k[1], "timing": k[2]} for y, k in picks]
    ).to_csv(OUT / "walkforward_picks.csv", index=False)
    pd.Series(oos_returns, index=[y for y, _ in picks]).to_csv(OUT / "walkforward_oos_returns.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
