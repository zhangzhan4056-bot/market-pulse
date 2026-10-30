"""检验「保险资金给国家队接盘」这个假设

问题拆成三层：
1. 保险资金是在指数跌的时候加仓（逆势/配置型），还是涨的时候加仓（顺势/接盘型）？
2. 历史上"大盘大跌"之后的 1-3 个月，保险的权益配置比例是否上升？
3. 由此反推：如果国家队在高位撤退，保险会不会成为对手方？

数据：
- 保险业经营数据（月度，全国）：银行存款 / 投资 / 资产总额
  来源 akshare macro_china_insurance（金融监管总局口径）
- 沪深300 月线

局限：官方只披露"投资"总额（含债券、股票、基金），不单列股票。
因此用「投资/资产总额」的环比变化作为权益配置方向的**代理变量**，
它能捕捉"保险把钱从存款挪进投资"的动作，但不能区分股票和债券。

用法： python3 scripts/research/insurance_flow_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_insurance() -> pd.DataFrame:
    import warnings

    import akshare as ak

    warnings.filterwarnings("ignore")
    df = ak.macro_china_insurance()
    df = df[df["省市地区"] == "全国"].copy()
    # 统计时间形如 "2026.9"
    ym = df["统计时间"].astype(str).str.split(".", expand=True)
    df["date"] = pd.to_datetime(
        dict(year=ym[0].astype(int), month=ym[1].astype(int), day=1)
    )
    for col in ("银行存款", "投资", "资产总额"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # 对齐到月末，和沪深300 月线一致（原始数据是月初）
    df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
    df = df.sort_values("date").set_index("date")
    # 资产总额/投资/存款都是存量，只在部分月份披露 → 前值填充到月频
    df[["资产总额", "投资", "银行存款"]] = df[["资产总额", "投资", "银行存款"]].ffill()
    df["invest_ratio"] = df["投资"] / df["资产总额"]
    df["deposit_ratio"] = df["银行存款"] / df["资产总额"]
    # 合理性过滤：保险投资占比历史上在 20%-50% 之间，超出说明分母错配
    df = df[(df["invest_ratio"] > 0.15) & (df["invest_ratio"] < 0.70)]
    return df.reset_index()[["date", "invest_ratio", "deposit_ratio", "资产总额"]]


def load_index() -> pd.Series:
    from core.data.storage import DataStorage

    st = DataStorage()
    df = st.load("000300")
    if df is None or df.empty:
        return pd.Series(dtype=float)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["close"].sort_index()
    return s.resample("ME").last()


def main() -> int:
    ins = load_insurance()
    print(f"保险数据 {len(ins)} 期，{ins.date.min().date()} ~ {ins.date.max().date()}")
    print("⚠️ 该数据源 2020 年后不再更新「投资」字段，故样本截至 2019 年 —— "
          "结论只能反映历史行为，不能直接套用到 2026 年")
    print(f"投资占比 最新 {ins.invest_ratio.iloc[-1]:.1%}，"
          f"历史区间 {ins.invest_ratio.min():.1%} ~ {ins.invest_ratio.max():.1%}")

    idx = load_index()
    if idx.empty:
        print("缺沪深300 数据")
        return 1
    idx_m = idx.resample("ME").last()
    ret = idx_m.pct_change()

    df = ins.copy()
    df["d_invest"] = df["invest_ratio"].diff()
    df = df.set_index("date")
    df["idx_ret"] = ret.reindex(df.index)
    df = df.dropna(subset=["d_invest", "idx_ret"])
    # 剔除口径断裂造成的离群值（如 2019-01 的 -26pp 是统计口径调整，不是真实减配）
    n0 = len(df)
    df = df[df["d_invest"].abs() < 0.05]
    if len(df) < n0:
        print(f"\n剔除 {n0 - len(df)} 个离群月（|Δ投资占比| > 5pp，多为口径调整）")

    print(f"\n样本 {len(df)} 个月（{df.index.min().date()} ~ {df.index.max().date()}）")

    # 1) 相关性：本期加仓 vs 过去 N 个月累计涨跌
    print("\n=== 保险加仓方向 vs 过去涨跌（正=顺势/追涨，负=逆势/配置）===")
    for n in (1, 3, 6, 12):
        past = (1 + df["idx_ret"]).rolling(n).apply(np.prod, raw=True) - 1
        sub = pd.DataFrame({"d": df["d_invest"], "past": past}).dropna()
        corr = sub["d"].corr(sub["past"])
        print(f"  过去 {n:2d} 个月累计涨跌 → 本月投资占比变化: 相关 {corr:+.2f}  ({len(sub)} 期)")

    # 2) 大跌后的行为
    print("\n=== 沪深300 单月跌超 5% 之后，保险下一个月的动作 ===")
    big_drop = df[df["idx_ret"] < -0.05]
    nxt = df["d_invest"].shift(-1).reindex(big_drop.index).dropna()
    if len(nxt):
        print(f"  样本 {len(nxt)} 次；次月加仓 {int((nxt > 0).sum())} 次 / 减仓 {int((nxt < 0).sum())} 次")
        print(f"  次月平均变化 {nxt.mean() * 100:+.2f}pp（全样本均值 {df['d_invest'].mean() * 100:+.2f}pp）")

    # 3) 大涨之后（接盘场景）
    print("\n=== 沪深300 单月涨超 5% 之后，保险下一个月的动作 ===")
    big_up = df[df["idx_ret"] > 0.05]
    nxt_up = df["d_invest"].shift(-1).reindex(big_up.index).dropna()
    if len(nxt_up):
        print(f"  样本 {len(nxt_up)} 次；次月加仓 {int((nxt_up > 0).sum())} 次 / 减仓 {int((nxt_up < 0).sum())} 次")
        print(f"  次月平均变化 {nxt_up.mean() * 100:+.2f}pp")

    # 4) 最近 12 个月
    print("\n=== 最近 12 个月 ===")
    tail = df.tail(12)[["invest_ratio", "d_invest", "idx_ret"]]
    tail = tail.assign(
        invest=tail["invest_ratio"].map("{:.1%}".format),
        d=tail["d_invest"].map(lambda x: f"{x * 100:+.2f}pp"),
        ret=tail["idx_ret"].map("{:+.1%}".format),
    )[["invest", "d", "ret"]]
    print(tail.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
