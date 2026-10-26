"""实盘跟踪 CLI — 记录成交 → 算实盘持仓/净值 → 与调仓单和模型对比

用法：
    python3 scripts/live_tracking.py init                  # 建 CSV 模板
    python3 scripts/live_tracking.py report                # 出报告 + 落快照
    python3 scripts/live_tracking.py report --write        # 同时写 data/live/report_<date>.md
    python3 scripts/live_tracking.py report --with-model   # 附「实盘 vs 模型」收益对照
    python3 scripts/live_tracking.py report --date 2026-10-31 --no-snapshot

口径说明：
- 净值 = 现金 + 持仓市值；现金 = 入金 − 出金 − 买入 − 费用 + 卖出。
- 权重按「总权益」合并两个账户；调仓单权重来自 data/target_weights/<最新>/。
- 滑点 = 成交价 vs 当日收盘（买入偏高、卖出偏低记正数），单位 bp。
- 实盘收益用快照串成 TWR；少于 2 个快照时只能看权重和滑点。
"""

from __future__ import annotations

import argparse
import sys
from datetime import date as _date
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.live_tracking import (  # noqa: E402
    DEFAULT_FLOWS,
    DEFAULT_SNAPSHOT_DIR,
    DEFAULT_TARGET_DIR,
    DEFAULT_TRADES,
    ROOT,
    PriceBook,
    account_states,
    drift_to_target,
    ensure_templates,
    latest_target_dir,
    load_flows,
    load_snapshots,
    load_target,
    load_trades,
    slippage_bp,
    snapshot_payload,
    twr_from_snapshots,
    weights_from_states,
    write_snapshot,
)


def _pct(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{x * 100:+.{digits}f}%"


def _money(x: float) -> str:
    return f"{x:,.0f}"


def _rel(path: Path) -> Path:
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def _bar(weight: float, width: int = 16) -> str:
    n = int(round(min(abs(weight), 1.0) * width))
    return "█" * n + "·" * (width - n)


# 影子模型：每月同时记录，3 个月后用实盘数据决定是否替换生产
# 2026-10-26 起：生产 = C（波动目标），A 作为对照并行记录
# - C：四个窗口 Calmar 全部 ≥ A，回撤稳定在 −29%，2008 段最好
# - A：更简单、全有或全无，作为"降级方案"长期可比
# 淘汰：双动量×满凯利（2000 起仅 0.6%、2008 段最差）
SHADOW_MODELS = {
    "QQQ+择时（对照）": "QQQTimingStrategy",
    "QQQ+择时+波动目标（生产）": "VolTargetQQQStrategy",
}


def _model_return(start: _date, end: _date, factory_name: str = "QQQTimingStrategy") -> Optional[dict]:
    """用指定策略从 start 重放到 end，返回区间收益与最大回撤。

    每个模型按自己的宇宙加载数据（QQQ+择时只要 3 个标的，满凯利要 31 个 ETF）。
    """
    import pandas as pd

    from core.backtest.engine import BacktestEngine
    from core.data.storage import DataStorage
    from core.strategy import strategies as st_mod

    factory = getattr(st_mod, factory_name)
    strat = factory()
    syms = set(strat.get_all_symbols()) | {"SPY", "SHY"}

    st = DataStorage()
    data = {}
    for sym in sorted(syms):
        df = st.load(sym, "2003-01-01", end.isoformat())
        if df is not None and not df.empty:
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"])
            data[sym] = d
    if not data:
        return None
    eng = BacktestEngine(risk_free_rate=0.02, commission_rate=0.001, warmup_days=0)
    res = eng.run_comparison(
        [strat], data, start_date=start.isoformat(), end_date=end.isoformat()
    )[0]
    nav = res.equity_curve
    if nav is None or len(nav) < 2:
        return None
    nav = nav.copy()
    nav.index = pd.to_datetime(nav.index)
    ret = float(nav.iloc[-1] / nav.iloc[0] - 1)
    dd = float((nav / nav.cummax() - 1).min())
    return {"return": ret, "max_dd": dd, "start": str(nav.index[0].date())}


def build_report(
    as_of: _date,
    trades_path: Path,
    flows_path: Path,
    target_dir: Path,
    with_model: bool,
    snapshot_dir: Path,
    write_snapshot_flag: bool,
) -> tuple:
    trades = load_trades(trades_path)
    flows = load_flows(flows_path)
    lines: List[str] = []
    A = lines.append

    A(f"# 实盘跟踪报告 {as_of.isoformat()}")
    A("")

    if not trades:
        A("**还没有成交记录。**")
        A("")
        A(f"1. 复制模板：`python3 scripts/live_tracking.py init`")
        A(f"2. 在 `{_rel(trades_path)}` 里逐笔填成交（side=buy/sell），")
        A(f"   在 `{_rel(flows_path)}` 里填入金/出金。")
        A("3. 再跑一次 `python3 scripts/live_tracking.py report`。")
        return "\n".join(lines), None

    prices = PriceBook()
    states = account_states(trades, flows, prices, as_of)
    total_equity = sum(s.equity for s in states.values())
    total_cash = sum(s.cash for s in states.values())
    weights = weights_from_states(states, prices, as_of)

    # ---- 概览
    A("## 1. 账户概览")
    A("")
    A("| 账户 | 现金 | 持仓市值 | 净值 | 现金占比 |")
    A("|---|---:|---:|---:|---:|")
    for acc, st in sorted(states.items()):
        cash_ratio = st.cash / st.equity if st.equity else 0.0
        A(f"| {acc} | {_money(st.cash)} | {_money(st.market_value)} | {_money(st.equity)} | {cash_ratio * 100:.1f}% |")
    A(f"| **合计** | {_money(total_cash)} | {_money(total_equity - total_cash)} | **{_money(total_equity)}** | "
      f"{(total_cash / total_equity * 100) if total_equity else 0:.1f}% |")
    A("")

    warnings = []
    for acc, st in sorted(states.items()):
        if st.cash < -1e-6:
            warnings.append(f"{acc} 现金为负（{_money(st.cash)}）：大概率是漏记了入金")
        if st.missing_prices:
            warnings.append(f"{acc} 有持仓查不到价格：{', '.join(sorted(st.missing_prices))}")
    if not flows:
        warnings.append("没有任何资金流记录 → 净值只反映「买卖后余额」，无法算真实收益率")
    if warnings:
        A("> ⚠️ " + "；".join(warnings))
        A("")

    # ---- 持仓 + 与调仓单偏差
    target = load_target(as_of, target_dir)
    A("## 2. 持仓 vs 调仓单")
    A("")
    if target:
        tdir = latest_target_dir(as_of, target_dir)
        A(f"调仓单：`{tdir.name if tdir else '—'}`")
        A("")
        rows = drift_to_target(weights, target, total_equity)
        A("| 标的 | 实盘权重 | 目标权重 | 偏差 | 目标金额变动 |")
        A("|---|---:|---:|---:|---:|")
        for r in rows:
            if abs(r["live_w"]) < 1e-6 and abs(r["target_w"]) < 1e-6:
                continue
            flag = " ⚠️" if abs(r["drift"]) > 0.03 else ""
            A(
                f"| {r['symbol']} | {r['live_w'] * 100:.1f}% | {r['target_w'] * 100:.1f}% | "
                f"{r['drift'] * 100:+.1f}pp{flag} | {r['delta_value']:+,.0f} |"
            )
        A("")
        # 需要下单的标的 → 股数
        A("**按目标权重的下单建议（整股，仅供参考）**")
        A("")
        for r in rows:
            if abs(r["delta_value"]) < total_equity * 0.005:
                continue
            px = prices.asof(r["symbol"], as_of)
            if not px:
                continue
            shares = int(round(r["delta_value"] / px))
            if shares == 0:
                continue
            action = "买入" if shares > 0 else "卖出"
            A(f"- {action} {r['symbol']} {abs(shares)} 股（≈{_money(abs(shares) * px)}，现价 {px:,.2f}）")
        A("")
    else:
        A("没有找到调仓单（data/target_weights/ 为空或晚于报告日）。")
        A("")
        A("| 标的 | 实盘权重 |")
        A("|---|---:|")
        for sym, w in sorted(weights.items(), key=lambda x: -x[1]):
            A(f"| {sym} | {w * 100:.1f}% {_bar(w)} |")
        A("")

    # ---- 滑点
    slips = slippage_bp(trades, prices)
    A("## 3. 成交滑点（成交价 vs 当日收盘）")
    A("")
    if slips:
        vwap_bp = sum(s["slippage_bp"] * s["notional"] for s in slips) / sum(
            s["notional"] for s in slips
        )
        A(f"- 加权平均滑点：**{vwap_bp:+.1f} bp**（正数=吃亏；未计佣金）")
        A(f"- 累计费用：**{sum(s['fee'] for s in slips):,.1f}**（占成交额 "
          f"{sum(s['fee'] for s in slips) / sum(s['notional'] for s in slips) * 100:.2f}%）")
        A("")
        A("| 日期 | 账户 | 标的 | 方向 | 成交价 | 收盘 | 滑点 |")
        A("|---|---|---|---|---:|---:|---:|")
        for s in slips[-20:]:
            mark = "" if s["exact_close"] else " *"
            A(
                f"| {s['date']} | {s['account']} | {s['symbol']} | {s['side']} | "
                f"{s['price']:,.2f} | {s['close']:,.2f}{mark} | {s['slippage_bp']:+.1f} bp |"
            )
        if any(not s["exact_close"] for s in slips):
            A("")
            A("`*` = 当日无该标的 bar，用最近收盘兜底，滑点仅作参考")
        A("")
    else:
        A("没有可算滑点的成交（缺少收盘价）。")
        A("")

    # ---- 先落快照，再做「实盘 vs 模型」（这样本次快照立刻参与 TWR）
    payload = None
    if write_snapshot_flag:
        payload = snapshot_payload(as_of, states, weights, prices)
        write_snapshot(payload, snapshot_dir)

    # ---- 实盘 vs 模型
    A("## 4. 实盘 vs 模型")
    A("")
    snapshots = load_snapshots(snapshot_dir)
    first_trade = min(t.date for t in trades)
    live_twr = twr_from_snapshots(snapshots, flows)
    A(f"- 首笔成交：{first_trade.isoformat()}　快照数：{len(snapshots)}")
    if live_twr is None:
        A("- 实盘收益：需要 ≥2 次 `report` 快照才能算 TWR（每次跑都会自动落一个）")
    else:
        A(f"- 实盘 TWR：**{_pct(live_twr)}**（{len(snapshots)} 个快照，已扣外部资金流）")

    if with_model:
        snap_dates = [s["date"] for s in snapshots]
        start = _date.fromisoformat(min(snap_dates)) if snap_dates else first_trade
        A(f"- 起点：{start.isoformat()}　（多模型并行，用于影子对比）")
        for label, factory_name in SHADOW_MODELS.items():
            m = _model_return(start, as_of, factory_name)
            if not m:
                A(f"- **{label}**：重放失败（数据不足）")
                continue
            diff = f"　实盘−模型 **{_pct(live_twr - m['return'])}**" if live_twr is not None else ""
            A(
                f"- **{label}**：{_pct(m['return'])}　MaxDD {m['max_dd'] * 100:.1f}%{diff}"
            )
    A("")

    text = "\n".join(lines)
    return text, payload


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="创建 live_trades.csv / live_flows.csv 模板")

    rp = sub.add_parser("report", help="出报告")
    rp.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    rp.add_argument("--trades", default=str(DEFAULT_TRADES))
    rp.add_argument("--flows", default=str(DEFAULT_FLOWS))
    rp.add_argument("--target-dir", default=str(DEFAULT_TARGET_DIR))
    rp.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    rp.add_argument("--with-model", action="store_true", help="附模型同期收益（约 20-60 秒）")
    rp.add_argument("--write", action="store_true", help="写 data/live/report_<date>.md")
    rp.add_argument("--no-snapshot", action="store_true", help="不落快照")

    args = ap.parse_args()

    if args.cmd == "init":
        t_created, f_created = ensure_templates()
        print(f"live_trades.csv {'已创建模板' if t_created else '已存在，未改动'}")
        print(f"live_flows.csv  {'已创建模板' if f_created else '已存在，未改动'}")
        print(f"路径：{DEFAULT_TRADES} / {DEFAULT_FLOWS}")
        return 0

    as_of = _date.fromisoformat(args.date)
    text, payload = build_report(
        as_of=as_of,
        trades_path=Path(args.trades),
        flows_path=Path(args.flows),
        target_dir=Path(args.target_dir),
        with_model=args.with_model,
        snapshot_dir=Path(args.snapshot_dir),
        write_snapshot_flag=not args.no_snapshot,
    )
    print(text)
    if args.write and payload is not None:
        out = ROOT / "data" / "live" / f"report_{as_of.isoformat()}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"\n[wrote] {out}")
    if payload is not None:
        print(f"[snapshot] {args.snapshot_dir}/{as_of.isoformat()}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
