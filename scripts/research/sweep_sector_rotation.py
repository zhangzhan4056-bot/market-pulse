"""行业轮动扫描（11 个 Select Sector SPDR，1999 起）

逻辑：每月按行业 ETF 的动量排序，持有最强的 N 个（等权）。
- 回看：3/6/12 个月
- 集中度：top1 / top2 / top3
- 弱势时的动作：none（硬扛）/ cash（换 SHY）/ defensive（换 XLU+XLP）

对照：QQQ+择时（生产）与满仓 QQQ。

用法： python3 scripts/research/sweep_sector_rotation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.backtest.engine import BacktestEngine  # noqa: E402
from core.data.storage import DataStorage  # noqa: E402
from core.strategy.strategies import BaseStrategy, QQQTimingStrategy  # noqa: E402

SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC"]
DEFENSIVE = ["XLU", "XLP"]
BENCH = ["SPY", "QQQ", "SHY"]


class SectorRotation(BaseStrategy):
    name = "行业轮动"
    category = "趋势动量"
    rebalance_freq = "M"

    lookback = 252
    top_n = 3
    timing = "cash"          # none | cash | defensive
    per_name_cap = 0.5

    def get_all_symbols(self):
        return SECTORS + BENCH

    def generate_weights(self, current_date, all_data, lookback_days=252):
        closes = {}
        for s in SECTORS:
            df = all_data.get(s)
            if df is None or df.empty:
                continue
            df = df[df["date"] <= current_date]
            if len(df) < self.lookback + 1:
                continue
            closes[s] = df["close"].to_numpy(dtype=float)

        # 弱势判断
        spy = all_data.get("SPY")
        risk_on = True
        if spy is not None and not spy.empty:
            s2 = spy[spy["date"] <= current_date]["close"].to_numpy(dtype=float)
            if len(s2) >= 252 and s2[-252] > 0:
                risk_on = s2[-1] / s2[-252] - 1 > 0

        if not risk_on and self.timing == "cash":
            return {"SHY": 1.0}
        if not risk_on and self.timing == "defensive":
            return {s: 1.0 / len(DEFENSIVE) for s in DEFENSIVE}

        mom = {
            s: float(c[-1] / c[-self.lookback] - 1)
            for s, c in closes.items()
            if c[-1] / c[-self.lookback] - 1 > 0
        }
        if not mom:
            return {"SHY": 1.0}
        top = sorted(mom.items(), key=lambda kv: -kv[1])[: self.top_n]
        w = 1.0 / len(top)
        return {s: min(w, self.per_name_cap) for s, _ in top}


def stats(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 2:
        return {}
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    dd = float((nav / nav.cummax() - 1).min())
    m = nav.resample("ME").last().dropna()
    roll = [(m.iloc[i + 36] / m.iloc[i]) ** (1 / 3) - 1 for i in range(len(m) - 36)] if len(m) > 37 else []
    return {
        "cagr": round(cagr * 100, 1),
        "max_dd": round(dd * 100, 1),
        "calmar": round(cagr / abs(dd), 2) if dd < 0 else np.nan,
        "3y_med": round(float(np.median(roll)) * 100, 1) if roll else np.nan,
        "3y_worst": round(float(np.min(roll)) * 100, 1) if roll else np.nan,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    args = ap.parse_args()

    st = DataStorage()
    data = {}
    for s in SECTORS + BENCH:
        df = st.load(s, "1999-01-01", args.end)
        if df is None or df.empty:
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        data[s] = d
    synth = st.load("SHY_SYNTH", end_date="2002-07-30")
    if synth is not None and not synth.empty and "SHY" in data:
        head = synth[pd.to_datetime(synth["date"]) < pd.Timestamp("2002-07-30")].copy()
        head["date"] = pd.to_datetime(head["date"])
        data["SHY"] = pd.concat([head, data["SHY"]], ignore_index=True).sort_values("date").reset_index(drop=True)
    print(f"loaded {len(data)} symbols，窗口 {args.start}~{args.end}", flush=True)

    eng = BacktestEngine(risk_free_rate=0.03, commission_rate=0.001, warmup_days=0)
    rows = []

    def run(strat, label):
        r = eng.run(strat, data, start_date=args.start, end_date=args.end,
                    rebalance_freq=getattr(strat, "rebalance_freq", "M"), portfolio_dd_brake=False)
        nav = r.equity_curve
        if nav is None or len(nav) < 2:
            return
        nav = nav.copy()
        nav.index = pd.to_datetime(nav.index)
        s = stats(nav)
        s["label"] = label
        rows.append(s)
        print(f"{label:30s} CAGR {s['cagr']:5.1f}%  DD {s['max_dd']:7.1f}%  "
              f"Calmar {s['calmar']:5.2f}  3Ymed {s['3y_med']:5.1f}%  最差3Y {s['3y_worst']:6.1f}%", flush=True)

    for look in (63, 126, 252):
        for top in (1, 2, 3):
            for timing in ("none", "cash", "defensive"):
                strat = SectorRotation()
                strat.lookback = look
                strat.top_n = top
                strat.timing = timing
                run(strat, f"行业 {look}d top{top} {timing}")

    run(QQQTimingStrategy(), "QQQ+择时（生产）")
    print("\n完成", flush=True)

    df = pd.DataFrame(rows).sort_values("calmar", ascending=False)
    out = Path(__file__).resolve().parents[2] / "data" / "research" / "runs" / "sector_rotation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n[written] {out}")
    print(df.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
