"""策略全景：把所有在册策略在统一口径下跑一遍，输出状态表

口径：2006-01-01 起（价格覆盖率 <57% 的年份不参与）、月频、佣金 0.1%、无 A2。

用法：
    python3 scripts/strategy_status.py                # 2006 起
    python3 scripts/strategy_status.py --start 2019-01-01

输出：
    终端表 + data/research/runs/strategy_status.csv
    P3 页面「策略全景」直接读这个 CSV
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.backtest.engine import BacktestEngine  # noqa: E402
from core.data.config import STRATEGY_UNIVERSE  # noqa: E402
from core.data.storage import DataStorage  # noqa: E402
from core.strategy.pit_momentum import load_master  # noqa: E402

OUT = ROOT / "data" / "research" / "runs" / "strategy_status.csv"


def _registry() -> dict:
    """复用 P3 的注册表，保证「页面看到的」和「这里跑的」是同一批"""
    spec = importlib.util.spec_from_file_location("p3", ROOT / "pages" / "3_策略回测.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.STRATEGY_REGISTRY


def load_data(start: str, end: str) -> dict:
    st = DataStorage()
    syms = set(STRATEGY_UNIVERSE) | set(load_master()) | {"SPY", "QQQ", "SHY"}
    data = {}
    for s in sorted(syms):
        df = st.load(s, "2003-01-01", end)
        if df is None or df.empty:
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        data[s] = d
    synth = st.load("SHY_SYNTH", end_date="2002-07-30")
    if synth is not None and not synth.empty and "SHY" in data:
        head = synth[pd.to_datetime(synth["date"]) < pd.Timestamp("2002-07-30")].copy()
        head["date"] = pd.to_datetime(head["date"])
        data["SHY"] = (
            pd.concat([head, data["SHY"]], ignore_index=True)
            .sort_values("date")
            .reset_index(drop=True)
        )
    return data


def stats(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 2:
        return {}
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    dd = float((nav / nav.cummax() - 1).min())
    vol = float(nav.pct_change().dropna().std() * np.sqrt(252))
    m = nav.resample("ME").last().dropna()
    roll = [
        (m.iloc[i + 36] / m.iloc[i]) ** (1 / 3) - 1 for i in range(len(m) - 36)
    ] if len(m) > 37 else []
    return {
        "cagr": round(cagr * 100, 1),
        "max_dd": round(dd * 100, 1),
        "calmar": round(cagr / abs(dd), 2) if dd < 0 else np.nan,
        "vol": round(vol * 100, 1),
        "sharpe": round((cagr - 0.03) / vol, 2) if vol > 0 else np.nan,
        "3y_med": round(float(np.median(roll)) * 100, 1) if roll else np.nan,
        "3y_worst": round(float(np.min(roll)) * 100, 1) if roll else np.nan,
        "hit26": round(float(np.mean(np.array(roll) >= 0.26)) * 100, 1) if roll else np.nan,
    }


BIAS_NOTES = {
    "成长动量·个股": "⚠️ 固定 55 股（后视镜）→ 收益不可用",
    "成长动量·年度池": "公开成分池，价格覆盖 57-93% → 偏乐观",
    "成长动量·年度池·对照": "公开成分池 + 旧参数",
    "核心卫星·QQQ+残差动量": "残留动量卫星，需 shadow 验证",
    "双动量×满凯利": "⚠️ 2000 起 Calmar 0.01（窗口依赖），已淘汰",
    "QQQ+择时+波动目标": "2000 起 0.25，跨窗口稳健",
}


def _bias_note(name: str) -> str:
    return BIAS_NOTES.get(name, "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    args = ap.parse_args()

    reg = _registry()
    print(f"策略 {len(reg)} 个，加载数据…", flush=True)
    data = load_data(args.start, args.end)
    print(f"数据 {len(data)} 个 symbol", flush=True)

    eng = BacktestEngine(risk_free_rate=0.03, commission_rate=0.001, warmup_days=0)
    rows = []
    for i, (name, cls) in enumerate(reg.items(), 1):
        try:
            strat = cls()
            is_fast = hasattr(strat, "prepare")
            # 必须走 run_comparison：它会把策略类上的 hedge_monthly_cost / use_bs_cost /
            # hedge_vol 等参数传给引擎。直接 eng.run() 会让所有对冲策略变成"没买保险"。
            res = eng.run_comparison(
                [strat],
                data,
                start_date=args.start,
                end_date=args.end,
                pass_full_data=is_fast,
            )[0]
            nav = res.equity_curve
            if nav is None or len(nav) < 2:
                print(f"[{i}/{len(reg)}] {name}: 无结果", flush=True)
                continue
            nav = nav.copy()
            nav.index = pd.to_datetime(nav.index)
            row = {
                "strategy": name,
                "category": getattr(cls, "category", ""),
                "note": _bias_note(name),
                **stats(nav),
            }
            rows.append(row)
            print(
                f"[{i}/{len(reg)}] {name:22s} CAGR {row['cagr']:6.1f}%  DD {row['max_dd']:7.1f}%  "
                f"Calmar {row['calmar']:5.2f}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(reg)}] {name}: 失败 {type(e).__name__} {e}", flush=True)

    df = pd.DataFrame(rows).sort_values("calmar", ascending=False)
    df["window"] = f"{args.start}~{args.end}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\n[written] {OUT}")
    print(df[["strategy", "cagr", "max_dd", "calmar", "3y_med", "3y_worst"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
