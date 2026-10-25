"""每月择时信号检查（生产：QQQ+择时）

规则只有一条：
    SPY 过去 252 个交易日（≈12 个月）涨幅 > 0 → 持 QQQ
    否则 → 换 SHY（境内账户可用货基/短债 ETF）

什么时候看：每月**最后一个交易日收盘后**（或次月第一个交易日开盘前）。
不要盘中改、不要提前猜。

用法：
    python3 scripts/timing_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import argparse

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.data.notifier import FeishuNotifier  # noqa: E402
from core.data.storage import DataStorage  # noqa: E402
from core.strategy.timing_signal import action_text, latest_signal, signal_frame  # noqa: E402


def _push(cur: dict, flips: pd.DataFrame, title_prefix: str = "") -> bool:
    notifier = FeishuNotifier()
    if not notifier.is_configured():
        print("（FEISHU_WEBHOOK_URL 未配置，跳过推送）")
        return False
    risk_on = cur["risk_on"]
    elements = [
        {"tag": "markdown", "content": f"**信号日期**：{cur['date'].date()}"},
        {
            "tag": "markdown",
            "content": f"**SPY 12M**：{cur['spy12m'] * 100:+.1f}%　"
                       f"（>0 持 QQQ，≤0 换 SHY）",
        },
        {"tag": "hr"},
        {"tag": "markdown", "content": f"**本月动作**：{action_text(risk_on)}"},
    ]
    if not flips.empty:
        lines = [
            f"- {r.date.date()}　{'→ 买 QQQ' if r.risk_on else '→ 换 SHY'}　(SPY 12M {r.spy12m * 100:+.1f}%)"
            for r in flips.tail(3).itertuples()
        ]
        elements += [
            {"tag": "hr"},
            {"tag": "markdown", "content": "**最近信号翻转**\n" + "\n".join(lines)},
        ]
    elements.append({"tag": "hr"})
    elements.append({
        "tag": "markdown",
        "content": "纪律：月末收盘后确认 → 次月首个交易日执行 → 整月不动。"
                   "不提前猜、不盘中改。",
    })
    title = f"{title_prefix}择时信号：{'持 QQQ' if risk_on else '换 SHY'}"
    return notifier.send_card(title=title, elements=elements,
                              severity="info" if risk_on else "warning")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notify", action="store_true", help="同时推送到飞书")
    args = ap.parse_args()

    st = DataStorage()
    spy = st.load("SPY")
    if spy is None or spy.empty:
        print("没有 SPY 数据，先跑 daily_sync")
        return 1
    spy = spy.copy()
    spy["date"] = pd.to_datetime(spy["date"])
    s = spy.set_index("date")["close"]

    sig = signal_frame(s)
    cur = latest_signal(s)
    if cur is None:
        print("历史不足 252 个交易日，无法计算信号")
        return 1

    flips = sig[sig.risk_on != sig.risk_on.shift()]
    print("=" * 56)
    print(f"检查日期：{cur['date'].date()}（每月首个交易日看一次）")
    print(f"SPY 12M ：{cur['spy12m'] * 100:+.1f}%")
    print(f"当前动作：{action_text(cur['risk_on'])}")
    print("=" * 56)
    print("\n最近 5 次信号翻转：")
    for r in flips.tail(5).itertuples():
        print(f"  {r.date.date()}  {'→ 买 QQQ' if r.risk_on else '→ 换 SHY'}   (SPY 12M {r.spy12m * 100:+.1f}%)")

    grp = (sig.risk_on != sig.risk_on.shift()).cumsum()
    spans = sig.groupby(grp).agg(start=("date", "first"), on=("risk_on", "first"))
    months = ((sig.groupby(grp).date.last() - spans.start).dt.days / 30.4 + 1)
    print(
        f"\n历史：{len(spans) - 1} 次翻转，平均持有 {months.mean():.0f} 个月，"
        f"中位 {months.median():.0f}，最长 {months.max():.0f}；"
        f"空仓时间占比 {months[~spans.on].sum() / months.sum():.0%}"
    )
    print("\n执行纪律：月末收盘后确认 → 次月首个交易日执行 → 整月不动。")

    if args.notify:
        ok = _push(cur, flips)
        print("\n飞书已推送" if ok else "\n飞书未推送")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
