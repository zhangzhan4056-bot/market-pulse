"""动态龙头策略：不写死 MAG7，用「成交额 + 动量」自动选出每个时代的巨头

为什么不用市值：免费数据没有股本，算不了市值。
用「20 日平均成交额（美元）」做规模代理 —— 巨头必然成交额居前，且它每天都在变，
自然会跟着时代换人（2000s 的 GE/MSFT → 2010s 的 AAPL/AMZN → 2020s 的 NVDA/META）。

规则：
1. 宇宙：当年 S&P 成分（点时，无后视镜）
2. 第一步：按 20 日平均成交额取前 `size_pool`（默认 40 只）= "当下的巨头"
3. 第二步：在其中按 12-1 动量排序，只留正动量，取前 `top_n`
4. 等权，单票 ≤20%，可选 SPY 12M 择时

用法：python3 scripts/research/leaders_momentum.py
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
    load_delistings,
    load_master,
    load_snapshots,
)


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




def stats(nav):
    nav = nav.dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    dd = float((nav / nav.cummax() - 1).min())
    return cagr * 100, dd * 100, (cagr / abs(dd) if dd < 0 else np.nan)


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
    print(f"{'配置':34s} {'CAGR':>6} {'MaxDD':>7} {'Calmar':>6}")
    best = None
    for size_pool in (20, 40):
        for top_n in (5, 7):
            for timing in (True, False):
                s = LeaderMomentumStrategy(u)
                s.size_pool, s.top_n, s.use_timing = size_pool, top_n, timing
                r = eng.run_comparison([s], data, "2006-01-01", "2026-10-30", pass_full_data=True)[0]
                nav = r.equity_curve.copy()
                nav.index = pd.to_datetime(nav.index)
                c, dd, cal = stats(nav)
                lbl = f"成交额前{size_pool} → 动量top{top_n} 择时{'开' if timing else '关'}"
                print(f"{lbl:34s} {c:6.1f} {dd:7.1f} {cal:6.2f}", flush=True)
                if best is None or cal > best[0]:
                    best = (cal, size_pool, top_n, timing, c, dd)

    print(f"\n最优: 成交额前{best[1]} → 动量top{best[2]} 择时{'开' if best[3] else '关'} "
          f"({best[4]:.1f}% / {best[5]:.1f}% / Calmar {best[0]:.2f})")

    # 历史持仓：证明它会换人
    s = LeaderMomentumStrategy(u)
    s.size_pool, s.top_n, s.use_timing = best[1], best[2], best[3]
    s.prepare(data)
    print("\n=== 各年代持仓（证明不依赖今天的 MAG7）===")
    for d in ("2008-06-30", "2012-06-29", "2016-06-30", "2020-06-30", "2024-06-28", "2026-10-30"):
        w = s.generate_weights(pd.Timestamp(d), data)
        held = sorted([k for k in w if k != "SHY"], key=lambda k: -w[k])
        print(f"  {d}: {', '.join(held) if held else '空仓 SHY'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
