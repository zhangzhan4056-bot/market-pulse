"""点时动态宇宙 · 2000 起长回测报告

用法：
  python3 scripts/research/report_pit_backtest.py --start 2000-01-01 --end 2026-10-23
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
)
from core.strategy.strategies import QQQBuyHoldStrategy, SPYBuyHoldStrategy  # noqa: E402


def _stats(nav: pd.Series, label: str) -> dict:
    nav = nav.dropna()
    if len(nav) < 2:
        return {"label": label, "cagr": np.nan, "total": np.nan, "dd": np.nan,
                "sharpe": np.nan, "calmar": np.nan, "years": 0.0}
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    total = nav.iloc[-1] / nav.iloc[0] - 1
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / max(years, 1e-9)) - 1
    dd = (nav / nav.cummax() - 1).min()
    vol = nav.pct_change().dropna().std() * np.sqrt(252)
    sharpe = (cagr - 0.02) / vol if vol > 0 else np.nan
    calmar = cagr / abs(dd) if dd < 0 else np.nan
    return {
        "label": label,
        "cagr": cagr,
        "total": total,
        "dd": dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "years": years,
    }


def _yearly(nav: pd.Series) -> dict:
    out = {}
    for y in range(nav.index[0].year, nav.index[-1].year + 1):
        seg = nav[nav.index.year == y]
        out[y] = seg.iloc[-1] / seg.iloc[0] - 1 if len(seg) > 1 else np.nan
    return out


def _roll_3y(nav: pd.Series) -> pd.Series:
    monthly = nav.resample("ME").last().dropna()
    if len(monthly) < 37:
        return pd.Series(dtype=float)
    return pd.Series(
        [(monthly.iloc[i + 36] / monthly.iloc[i]) ** (1 / 3) - 1 for i in range(len(monthly) - 36)]
    )


def _fmt_pct(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.1f}%"


def _segment_stats(nav: pd.Series, label: str, s: str, e: str) -> dict:
    seg = nav[(nav.index >= s) & (nav.index <= e)]
    if len(seg) < 2:
        return {"label": label, "window": f"{s}~{e}", "cagr": np.nan, "dd": np.nan, "total": np.nan}
    years = (seg.index[-1] - seg.index[0]).days / 365.25
    total = seg.iloc[-1] / seg.iloc[0] - 1
    cagr = (seg.iloc[-1] / seg.iloc[0]) ** (1 / max(years, 1e-9)) - 1
    dd = (seg / seg.cummax() - 1).min()
    return {"label": label, "window": f"{s}~{e}", "cagr": cagr, "dd": dd, "total": total}


def load_panel(master, start_load: str, end: str) -> dict:
    """从 price_daily 读全量 ≤end，start_load 只做提示。

    现金代理：SHY 仅 2017 起，改用 SHY_SYNTH（FRED DGS3MO 合成）
    覆盖全样本，避免闲钱收益缺失；生产 SHY 不动。
    """
    st = DataStorage()
    syms = sorted(set(master) | {"SPY", "QQQ", "SHY"})
    data = {}
    for s in syms:
        df = st.load(s)
        if df is None or df.empty:
            continue
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        data[s] = df
    synth = st.load("SHY_SYNTH")
    if synth is not None and not synth.empty:
        s = synth.copy()
        s["date"] = pd.to_datetime(s["date"])
        data["SHY"] = s
    return data


def universe_size_by_year(strategy, all_data, start: str, end: str) -> pd.DataFrame:
    spy = all_data.get("SPY")
    if spy is None or spy.empty:
        return pd.DataFrame()
    spy = spy.copy()
    spy["date"] = pd.to_datetime(spy["date"])
    dates = spy[(spy["date"] >= start) & (spy["date"] <= end)]["date"]
    # 每年首个交易日
    by_year = {}
    for d in dates:
        y = str(d.year)
        if y not in by_year:
            by_year[y] = d
    rows = []
    for y in sorted(by_year):
        t = by_year[y]
        closes, volumes, n_bars, last_dates = {}, {}, {}, {}
        for s, df in all_data.items():
            dcol = pd.to_datetime(df["date"])
            sub = df[dcol <= t]
            if len(sub) == 0:
                continue
            closes[s] = sub["close"].reset_index(drop=True)
            volumes[s] = sub["volume"].reset_index(drop=True)
            n_bars[s] = len(sub)
            last_dates[s] = sub["date"].iloc[-1]
        eligible = strategy.universe.eligible_at(
            t, closes, volumes, n_bars=n_bars, last_dates=last_dates
        )
        rows.append(
            {
                "year": y,
                "as_of": t.strftime("%Y-%m-%d"),
                "master": len(strategy.universe.master()),
                "with_prices": len(n_bars),
                "eligible": len(eligible),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--delist-stale-days", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    master = load_master()
    delistings = load_delistings()
    universe = PITUniverse(master=master, delistings=delistings)
    strategy = PITStockMomentumStrategy(universe)

    print(f"master={len(master)} delistings={len(delistings)}", flush=True)
    data = universe.apply_terminal_events(load_panel(master, "1999-06-01", args.end))
    data = {
        s: df.assign(date=pd.to_datetime(df["date"]))
        for s, df in data.items()
        if df is not None and not df.empty
    }
    print(f"loaded_symbols={len(data)}", flush=True)

    engine = BacktestEngine(risk_free_rate=0.02, commission_rate=0.001, warmup_days=0)
    common = dict(
        start_date=args.start,
        end_date=args.end,
        rebalance_freq="M",
        portfolio_dd_brake=False,
        delist_stale_days=args.delist_stale_days,
        # 提速：策略 prepare() 一次，之后每次调仓只 searchsorted（5-7 分钟 → 6 秒）
        pass_full_data=True,
    )
    pit = engine.run(strategy, data, **common)
    spy = engine.run(SPYBuyHoldStrategy(), data, **common)
    qqq = engine.run(QQQBuyHoldStrategy(), data, **common)

    def _nav(res):
        nav = res.equity_curve.copy()
        nav.index = pd.to_datetime(nav.index)
        return nav.sort_index()

    pit_nav, spy_nav, qqq_nav = _nav(pit), _nav(spy), _nav(qqq)

    lines = []
    A = lines.append
    A("# 点时动态宇宙 · 2000 起长回测")
    A("")
    A(f"回测区间：{args.start} ~ {args.end}　月频　佣金 0.1%　无 A2　delist_stale_days={args.delist_stale_days}")
    A("")
    A("## 1. 全文结论")
    A("")
    A("| 策略 | CAGR | 总收益 | MaxDD | Sharpe | Calmar |")
    A("|---|---:|---:|---:|---:|---:|")
    for res, nav, name in (
        (pit, pit_nav, "成长动量·PIT"),
        (spy, spy_nav, "满仓SPY"),
        (qqq, qqq_nav, "满仓QQQ"),
    ):
        s = _stats(nav, name)
        A(
            f"| {name} | {_fmt_pct(s['cagr'])} | {_fmt_pct(s['total'])} | "
            f"{_fmt_pct(s['dd'])} | {s['sharpe']:.2f} | {s['calmar']:.2f} |"
        )
    A("")
    A("## 2. 分段（牛熊/危机）")
    A("")
    segments = [
        ("2000-02 互联网泡沫", "2000-01-01", "2002-12-31"),
        ("2003-07 牛市", "2003-01-01", "2007-09-30"),
        ("2007-09 金融危机", "2007-10-01", "2009-06-30"),
        ("2010-19 长牛", "2010-01-01", "2019-12-31"),
        ("2020 疫情", "2020-01-01", "2020-12-31"),
        ("2022 熊市", "2022-01-01", "2022-12-31"),
        ("2023-25", "2023-01-01", "2025-12-31"),
        ("full", args.start, args.end),
    ]
    A("| 阶段 | 窗口 | PIT CAGR | PIT MaxDD | SPY CAGR | SPY MaxDD | QQQ CAGR | QQQ MaxDD |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for label, s, e in segments:
        p = _segment_stats(pit_nav, label, s, e)
        sp = _segment_stats(spy_nav, label, s, e)
        q = _segment_stats(qqq_nav, label, s, e)
        A(
            f"| {label} | {s[2:]}~{e[2:]} | {_fmt_pct(p['cagr'])} | {_fmt_pct(p['dd'])} | "
            f"{_fmt_pct(sp['cagr'])} | {_fmt_pct(sp['dd'])} | {_fmt_pct(q['cagr'])} | {_fmt_pct(q['dd'])} |"
        )
    A("")
    A("## 3. 分年收益")
    A("")
    yp, ys, yq = _yearly(pit_nav), _yearly(spy_nav), _yearly(qqq_nav)
    A("| 年 | PIT | SPY | QQQ |")
    A("|---|---:|---:|---:|")
    for y in sorted(set(yp) | set(ys) | set(yq)):
        A(f"| {y} | {_fmt_pct(yp.get(y))} | {_fmt_pct(ys.get(y))} | {_fmt_pct(yq.get(y))} |")
    A("")
    A("## 4. 2008 金融危机专项")
    A("")
    gfc = pit_nav[(pit_nav.index >= "2007-10-01") & (pit_nav.index <= "2009-06-30")]
    spy_gfc = spy_nav[(spy_nav.index >= "2007-10-01") & (spy_nav.index <= "2009-06-30")]
    if len(gfc) > 1:
        peak = gfc.cummax()
        dd = gfc / peak - 1
        trough_date = dd.idxmin()
        A(f"- PIT 窗口收益：**{_fmt_pct(gfc.iloc[-1] / gfc.iloc[0] - 1)}**　最深回撤 **{_fmt_pct(dd.min())}**（{trough_date.date()}）")
        A(f"- SPY 窗口收益：**{_fmt_pct(spy_gfc.iloc[-1] / spy_gfc.iloc[0] - 1)}**")
        monthly = gfc.resample("ME").last()
        A("")
        A("| 月末 | PIT 净值 | 当月 |")
        A("|---|---:|---:|")
        prev = None
        for dt, val in monthly.items():
            mom = (val / prev - 1) if prev else np.nan
            A(f"| {dt.date()} | {val:.3f} | {_fmt_pct(mom)} |")
            prev = val
    else:
        A("（区间内无数据）")
    A("")
    if pit.weight_history is not None and len(pit.weight_history) > 0:
        wh = pit.weight_history.copy()
        if "date" in wh.columns:
            wh["date"] = pd.to_datetime(wh["date"])
            long = wh.melt(id_vars=["date"], var_name="symbol", value_name="weight")
            long = long[long["weight"].fillna(0) > 0]
            snaps = long[(long["date"] >= "2007-09-01") & (long["date"] <= "2009-06-30")]
            A("### 08 期间调仓 top 持仓")
            A("")
            for dt, grp in snaps.groupby("date"):
                top = grp.sort_values("weight", ascending=False).head(8)
                pos = ", ".join(
                    f"{r.symbol} {r.weight:.1%}" for r in top.itertuples()
                )
                A(f"- **{dt.date()}**: {pos or '（空）'}")
            A("")
    if getattr(pit, "delist_events", None):
        A(f"### 退市/停价清仓（{len(pit.delist_events)} 次）")
        A("")
        for ev in pit.delist_events[:30]:
            A(f"- {ev.get('date')}: {ev.get('symbol')} w={ev.get('weight'):.2%}")
        if len(pit.delist_events) > 30:
            A(f"- … 另 {len(pit.delist_events) - 30} 次")
        A("")
    A("## 5. 宇宙规模（每年初）")
    A("")
    sizes = universe_size_by_year(strategy, data, args.start, args.end)
    if len(sizes):
        A("| 年 | 有价格 | 合格入选 |")
        A("|---|---:|---:|")
        for r in sizes.itertuples():
            A(f"| {r.year} | {r.with_prices} | {r.eligible} |")
    A("")
    A("## 6. 三年滚动 CAGR")
    A("")
    for name, nav in (("PIT", pit_nav), ("SPY", spy_nav), ("QQQ", qqq_nav)):
        r = _roll_3y(nav).dropna()
        if len(r) == 0:
            A(f"- {name}: 样本不足")
            continue
        A(
            f"- {name}: 中位 **{_fmt_pct(r.median())}**　p25 {_fmt_pct(r.quantile(0.25))}　"
            f"≥26% 占 **{(r >= 0.26).mean() * 100:.1f}%**　≥22% {(r >= 0.22).mean() * 100:.1f}%　n={len(r)}"
        )
    A("")
    A("## 7. 偏差披露（必读）")
    A("")
    miss = sorted(set(load_master()) - set(data))
    A(f"1. **下载名单 = 指数成分快照并集**（{len(master)} 只）：从未进过 S&P 的 IPO 即便规则能选出，也没有价格。")
    A(f"2. **无价格的母池票 {len(miss)} 只**（预期含 LEH/ENRN/WCOM 等）：`{', '.join(miss[:40])}{'…' if len(miss) > 40 else ''}`")
    A("3. **退市价格缺失**：`treatment=zero` 用终局 close=0 实现亏损，补不到真实成交价 → 08/00 回撤**被低估**；")
    A("   同时崩盘前动量也选不到它们，方向不完全单边。")
    A("3b. **2005–2008 中段缺数**（约 188 只，akshare 源自带洞）：引擎已改为**只清真退市**（序列结束才 cashout），")
    A("    入选侧用 `stale_days=10` 挡掉最后价距 T 超 10 个交易日的票（SIRI/TOL/ATVI 等不再用旧价进 top8）。")
    A("    缺数段冻结在最后价，数据恢复日一次性补上区间收益 → 总收益近似真实持有，但**缺数段的路径回撤看不到**，")
    A("    05–08 MaxDD 仍被低估。")
    A("4. **混源复权**：Twelve Data / akshare 无复权价为主，个别 Yahoo/Stooq 可能拆分口径不一致。")
    A("5. 成分表是手工整理的 S&P 500 历史，**不是 CRSP/WRDS**。")
    A("6. 年度快照对「年内进出」有滞后，见 `short_lived_members.csv`。")
    A("7. **现金代理 = SHY_SYNTH**（FRED DGS3MO 日累积，1999 起）：真 SHY 仅 2017 起；"
      "合成序列不含 ETF 费用/跟踪差，闲钱收益略偏理想。")
    A("")

    text = "\n".join(lines)
    out = Path(args.out) if args.out else ROOT / "data" / "research" / "reports" / "pit_2000_2026.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[wrote] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
