"""方案 A（快慢双轨）与方案 B（龙头+个股趋势过滤）回测对照

A：SPY 12M 负责清仓，QQQ 50 日线负责减半
B：动态龙头（成交额前 N）里，只留站上 50 日线的，再按 12-1 动量取 top5

只做研究对照，不改生产。
用法：python3 scripts/research/test_plan_ab.py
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
    LeaderMomentumStrategy,
    PITUniverse,
    _slice_prep,
    load_delistings,
    load_master,
    load_snapshots,
)
from core.strategy.strategies import BaseStrategy, VolTargetQQQStrategy  # noqa: E402


class DualTrack(BaseStrategy):
    """A：12M 清仓 + 50 日线减半"""

    name = "快慢双轨"
    category = "趋势动量"
    rebalance_freq = "M"

    ma_days: int = 50
    target_vol: float = 0.18
    fast_scale: float = 0.5     # 破 50 日线时保留几成仓位
    use_vol_target: bool = True

    def get_all_symbols(self):
        return ["SPY", "QQQ", "SHY"]

    def generate_weights(self, current_date, all_data, lookback_days=252):
        qqq = all_data.get("QQQ")
        spy = all_data.get("SPY")
        if qqq is None or spy is None or len(qqq) < 260:
            return {"SHY": 1.0}
        c = qqq["close"].to_numpy(dtype=float)
        s = spy["close"].to_numpy(dtype=float)

        # 慢信号：清仓
        if s[-252] <= 0 or s[-1] / s[-252] - 1 <= 0:
            return {"SHY": 1.0}

        w = 1.0
        if self.use_vol_target:
            vol = float(np.std(np.diff(np.log(c[-61:]))) * np.sqrt(252))
            w = float(np.clip(self.target_vol / vol, 0, 1)) if vol > 0 else 1.0
        # 快信号：减半
        if c[-1] <= c[-self.ma_days:].mean():
            w *= self.fast_scale
        return {"QQQ": w, "SHY": 1.0 - w} if w > 1e-6 else {"SHY": 1.0}


class LeaderTrend(LeaderMomentumStrategy):
    """B：动态龙头 + 个股趋势过滤（跌破 N 日线直接剔除）"""

    name = "龙头+个股趋势"
    description = "成交额前 N 里，只留站上 50 日线的，再按 12-1 动量取 top5"

    stock_ma: int = 50
    require_above_ma: bool = True

    def _generate_weights_fast(self, d):
        closes, vols, n_bars, last = _slice_prep(self._prep, d)
        pool = self._eligible_at(d, closes, vols, n_bars, last)
        if not pool:
            return {"SHY": 1.0}

        size = {}
        for s in pool:
            c, v = closes.get(s), vols.get(s)
            if c is None or v is None or len(c) < 21:
                continue
            size[s] = float(np.mean(c[-20:] * v[-20:]))
        big = sorted(size.items(), key=lambda kv: -kv[1])[: self.size_pool]

        mom = {}
        for s, _ in big:
            c = closes[s]
            if len(c) < 253:
                continue
            if self.require_above_ma and c[-1] <= c[-self.stock_ma:].mean():
                continue
            r = float(c[-21] / c[-252] - 1)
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


def stats(nav):
    nav = nav.dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    c = (nav.iloc[-1] / nav.iloc[0]) ** (1 / max(yrs, 1e-9)) - 1
    dd = float((nav / nav.cummax() - 1).min())
    m = nav.resample("ME").last().dropna()
    roll = [(m.iloc[i + 36] / m.iloc[i]) ** (1 / 3) - 1 for i in range(len(m) - 36)]
    return c * 100, dd * 100, (c / abs(dd) if dd < 0 else np.nan), (np.min(roll) * 100 if roll else np.nan)


def main() -> int:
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
    u = PITUniverse(master=master, delistings=load_delistings(), snapshots=load_snapshots())
    data = u.apply_terminal_events(data)

    eng = BacktestEngine(risk_free_rate=0.03, commission_rate=0.001, warmup_days=0)

    def run(strat, a, b, full=False):
        r = eng.run_comparison([strat], data, a, b, pass_full_data=full)[0]
        nav = r.equity_curve.copy()
        nav.index = pd.to_datetime(nav.index)
        return nav

    def show(label, nav):
        c, dd, cal, w3 = stats(nav)
        print(f"{label:34s} {c:6.1f}% {dd:7.1f}% {cal:6.2f} {w3:8.1f}%")

    print(f"{'方案':34s} {'CAGR':>6} {'MaxDD':>7} {'Calmar':>6} {'最差3Y':>8}")
    print("--- 2006-2026 ---")
    show("生产 C（12M + 波动目标）", run(VolTargetQQQStrategy(), "2006-01-01", "2026-11-21"))
    for scale, freq in [(0.5, "W"), (0.5, "D"), (0.0, "W"), (0.0, "D")]:
        s = DualTrack()
        s.fast_scale, s.rebalance_freq = scale, freq
        tag = f"A 双轨 {freq}频 破50线保留{int(scale*100)}%"
        show(tag, run(s, "2006-01-01", "2026-11-21"))
    show("动态龙头（无个股过滤）", run(LeaderMomentumStrategy(u), "2006-01-01", "2026-11-21", True))
    for ma in (50, 100):
        s = LeaderTrend(u)
        s.stock_ma = ma
        show(f"B 龙头+{ma}日线过滤", run(s, "2006-01-01", "2026-11-21", True))

    print("\n--- 分时段 Calmar（2006-2012 / 2013-2018 / 2019-2026）---")
    for label, make in [
        ("C", lambda: VolTargetQQQStrategy()),
        ("A 双轨 W 50%", lambda: (lambda s: (setattr(s, "fast_scale", 0.5), setattr(s, "rebalance_freq", "W"), s)[2])(DualTrack())),
        ("B 龙头+50日线", lambda: LeaderTrend(u)),
    ]:
        out = []
        for a, b in [("2006-01-01", "2012-12-31"), ("2013-01-01", "2018-12-31"), ("2019-01-01", "2026-11-21")]:
            nav = run(make(), a, b, label.startswith("B"))
            out.append(stats(nav)[2])
        print(f"{label:18s} " + " / ".join(f"{x:4.2f}" for x in out))

    print("\n--- 本轮下跌 2026-06-01 → 2026-11-21 ---")
    for label, make in [
        ("满仓QQQ", None),
        ("C", lambda: VolTargetQQQStrategy()),
        ("A 双轨 W 50%", lambda: (lambda s: (setattr(s, "fast_scale", 0.5), setattr(s, "rebalance_freq", "W"), s)[2])(DualTrack())),
        ("A 双轨 D 全清", lambda: (lambda s: (setattr(s, "fast_scale", 0.0), setattr(s, "rebalance_freq", "D"), s)[2])(DualTrack())),
        ("B 龙头+50日线", lambda: LeaderTrend(u)),
    ]:
        if make is None:
            continue
        nav = run(make(), "2026-06-01", "2026-11-21", label.startswith("B"))
        print(f"{label:18s} {(nav.iloc[-1]/nav.iloc[0]-1)*100:+6.1f}%  回撤 {(nav/nav.cummax()-1).min()*100:6.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
