"""点时宇宙 · 机制实验扫描（2000 起）

在同一个数据快照上跑多组变体，只改一个机制，不动其它参数：
    base        3M 动量 top8 动量加权（生产口径）
    regime_cash SPY 12M ≤ 0 → 全现金（SHY）
    regime_half SPY 12M ≤ 0 → 半仓
    risk_adj    选股按「3M 收益 / 3M 波动」，配权仍按 3M 收益
    top5/top12  集中度
    mom126      回看窗 6 个月
    survivors   只用「今天还在 S&P」的票（量化幸存者偏差上界）

用法：
    python3 scripts/research/sweep_pit_variants.py
    python3 scripts/research/sweep_pit_variants.py --start 2000-01-01 --end 2026-10-23

输出：
    终端表格 + data/research/runs/pit_variants_<date>.csv
    每条 nav 落 data/research/runs/nav_<variant>_<date>.csv（可复现）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.backtest.engine import BacktestEngine  # noqa: E402
from core.data.storage import DataStorage  # noqa: E402
from core.strategy.pit_momentum import (  # noqa: E402
    PITStockMomentumStrategy,
    PITUniverse,
    load_delistings,
    load_master,
    load_snapshots,
)

RUNS_DIR = ROOT / "data" / "research" / "runs"


def _slice_prep(prep, when: pd.Timestamp):
    t = np.datetime64(pd.Timestamp(when).to_datetime64())
    closes, volumes, n_bars, last_dates = {}, {}, {}, {}
    for sym, (dates, close, vol) in prep.items():
        n = int(np.searchsorted(dates, t, side="right"))
        if n == 0:
            continue
        closes[sym] = close[:n]
        volumes[sym] = vol[:n]
        n_bars[sym] = n
        last_dates[sym] = dates[n - 1]
    return closes, volumes, n_bars, last_dates


def _spy_12m(prep, when) -> float:
    item = prep.get("SPY")
    if item is None:
        return np.nan
    dates, close, _ = item
    n = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(when).to_datetime64()), side="right"))
    if n < 252:
        return np.nan
    return float(close[n - 1] / close[n - 252] - 1)


class RegimeVariant(PITStockMomentumStrategy):
    """SPY 12M ≤ 0 时降风险：scale=1.0 全现金 / 0.5 半仓。"""

    scale: float = 1.0
    name = "regime"

    def _generate_weights_fast(self, current_date):
        w = super()._generate_weights_fast(current_date)
        r = _spy_12m(self._prep, current_date)
        if not np.isnan(r) and r <= 0:
            if self.scale >= 1.0:
                return {"SHY": 1.0}
            w = {k: v * (1 - self.scale) for k, v in w.items()}
            w["SHY"] = w.get("SHY", 0.0) + self.scale
        return {k: v for k, v in w.items() if v > 1e-6}


class RiskAdjVariant(PITStockMomentumStrategy):
    """选股按 3M 收益/波动排序，配权仍按 3M 收益（只隔离选股口径）。"""

    name = "risk_adj"

    def _generate_weights_fast(self, current_date):
        closes, volumes, n_bars, last_dates = _slice_prep(self._prep, current_date)
        pool = self._eligible_at(current_date, closes, volumes, n_bars, last_dates)
        scored: Dict[str, Tuple[float, float]] = {}
        for sym in pool:
            c = closes.get(sym)
            if c is None or len(c) < self.min_history:
                continue
            ret = float(c[-1] / c[-self.mom_lookback] - 1)
            if ret <= 0:
                continue
            seg = c[-self.mom_lookback - 1 :]
            rets = np.diff(seg) / seg[:-1]
            vol = float(np.nanstd(rets) * np.sqrt(252))
            if vol <= 0 or not np.isfinite(vol):
                continue
            scored[sym] = (ret / vol, ret)
        ranked = sorted(scored.items(), key=lambda kv: kv[1][0], reverse=True)[: self.top_n]
        returns = {s: v[1] for s, v in ranked}
        return self._weights_from_returns(returns, self._defense_leg(closes))


def _with(top_n=None, mom=None, name=None):
    """注意：PITStockMomentumStrategy.__init__ 会把参数钉在实例上（防止父类漂移），
    所以必须在实例化之后再改属性，改类属性无效。"""

    def make(universe):
        inst = PITStockMomentumStrategy(universe)
        if top_n is not None:
            inst.top_n = top_n
        if mom is not None:
            inst.mom_lookback = mom
            inst.min_history = mom + 3
        inst.name = name or "variant"
        return inst

    return make


def build_variants(universe: PITUniverse) -> List[Tuple[str, PITStockMomentumStrategy]]:
    base = PITStockMomentumStrategy(universe)
    cash = RegimeVariant(universe)
    cash.scale = 1.0
    cash.name = "regime_cash"
    half = RegimeVariant(universe)
    half.scale = 0.5
    half.name = "regime_half"
    risk = RiskAdjVariant(universe)
    def regime(scale, mom=None, top_n=None, name="regime"):
        inst = RegimeVariant(universe)
        inst.scale = scale
        if mom is not None:
            inst.mom_lookback = mom
            inst.min_history = mom + 3
        if top_n is not None:
            inst.top_n = top_n
        inst.name = name
        return inst

    out = [
        ("base", base),
        ("regime_cash", cash),
        ("regime_half", half),
        ("risk_adj", risk),
        ("top5", _with(top_n=5, name="top5")(universe)),
        ("top12", _with(top_n=12, name="top12")(universe)),
        ("mom126", _with(mom=126, name="mom126")(universe)),
        # 组合：6M 动量 + 市场择时
        ("mom126_regime_cash", regime(1.0, mom=126, name="mom126_regime_cash")),
        ("mom126_regime_half", regime(0.5, mom=126, name="mom126_regime_half")),
        ("top12_regime_cash", regime(1.0, top_n=12, name="top12_regime_cash")),
    ]
    return out


def stats(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 2:
        return {}
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1
    dd = float((nav / nav.cummax() - 1).min())
    vol = float(nav.pct_change().dropna().std() * np.sqrt(252))
    monthly = nav.resample("ME").last().dropna()
    roll = [
        (monthly.iloc[i + 36] / monthly.iloc[i]) ** (1 / 3) - 1
        for i in range(len(monthly) - 36)
    ] if len(monthly) > 37 else []
    seg = nav[(nav.index >= "2019-01-01") & (nav.index <= "2025-12-31")]
    seg_cagr = np.nan
    if len(seg) > 2:
        y = (seg.index[-1] - seg.index[0]).days / 365.25
        seg_cagr = (seg.iloc[-1] / seg.iloc[0]) ** (1 / y) - 1
    return {
        "cagr": cagr,
        "dd": dd,
        "calmar": cagr / abs(dd) if dd < 0 else np.nan,
        "sharpe": (cagr - 0.02) / vol if vol > 0 else np.nan,
        "roll3y_med": float(np.median(roll)) if roll else np.nan,
        "roll3y_p25": float(np.quantile(roll, 0.25)) if roll else np.nan,
        "hit26": float(np.mean(np.array(roll) >= 0.26)) if roll else np.nan,
        "cagr_1925": seg_cagr,
    }


def load_panel(master: List[str], delist) -> Dict[str, pd.DataFrame]:
    st = DataStorage()
    data: Dict[str, pd.DataFrame] = {}
    for sym in sorted(set(master) | {"SPY", "QQQ", "SHY"}):
        df = st.load(sym)
        if df is None or df.empty:
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        data[sym] = d
    synth = st.load("SHY_SYNTH")
    if synth is not None and not synth.empty:
        s = synth.copy()
        s["date"] = pd.to_datetime(s["date"])
        data["SHY"] = s
    return PITUniverse(master=master, delistings=delist).apply_terminal_events(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2026-10-23")
    ap.add_argument("--delay", type=float, default=0.0)
    args = ap.parse_args()

    master = load_master()
    delist = load_delistings()
    universe = PITUniverse(master=master, delistings=delist)
    data = load_panel(master, delist)
    print(f"panel: {len(data)} symbols  {args.start} ~ {args.end}", flush=True)

    variants = build_variants(universe)

    # 幸存者偏差上界：只用「今天还在指数里」的票（拿最新快照当所有年份的成分）
    snaps = load_snapshots()
    if snaps:
        latest = set(snaps[-1][1])
        surv_u = PITUniverse(master=master, delistings={}, snapshots=[("1900-01-01", latest)])
        variants.append(("survivors_only", PITStockMomentumStrategy(surv_u)))

    engine = BacktestEngine(risk_free_rate=0.02, commission_rate=0.001, warmup_days=0)
    rows = []
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M")

    for name, strat in variants:
        strat.name = name
        res = engine.run(
            strat,
            data,
            start_date=args.start,
            end_date=args.end,
            rebalance_freq="M",
            portfolio_dd_brake=False,
            delist_stale_days=5,
            pass_full_data=True,
        )
        nav = res.equity_curve
        if nav is None or len(nav) < 2:
            print(f"{name:14s} 无结果", flush=True)
            continue
        nav = nav.copy()
        nav.index = pd.to_datetime(nav.index)
        nav.sort_index().to_csv(RUNS_DIR / f"nav_{name}_{stamp}.csv")
        s = stats(nav)
        s["variant"] = name
        rows.append(s)
        print(
            f"{name:14s} CAGR {s['cagr'] * 100:6.1f}%  DD {s['dd'] * 100:6.1f}%  "
            f"Calmar {s['calmar']:5.2f}  3Ymed {s['roll3y_med'] * 100:5.1f}%  "
            f"19-25 {s['cagr_1925'] * 100:5.1f}%",
            flush=True,
        )

    df = pd.DataFrame(rows)
    order = ["variant", "cagr", "dd", "calmar", "sharpe", "roll3y_med", "roll3y_p25", "hit26", "cagr_1925"]
    df = df[[c for c in order if c in df.columns]]
    out = RUNS_DIR / f"pit_variants_{stamp}.csv"
    df.to_csv(out, index=False)
    print(f"\n[written] {out}")
    print("\n注：survivors_only 是「只用今天还在指数的票」的上界，用来量化幸存者偏差大小；")
    print("    它比 base 高出的部分不是可赚收益，是偏差。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
