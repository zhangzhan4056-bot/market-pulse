"""P3: 策略回测（策略发现）

对比多种资产配置策略的历史表现，发现最优策略组合。
"""

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import streamlit as st
import pandas as pd

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.data.config import CASH_PROXY, STRATEGY_UNIVERSE, get_api_key
from core.data.manager import DataManager
from core.strategy import strategies as _strat_mod
from core.strategy.strategies import STRATEGY_CATEGORIES
from core.backtest import BacktestEngine, BacktestResult
from core.strategy import pit_momentum as _pit_mod
from app.components.charts import create_multi_line_chart, create_drawdown_chart
from app.components.tooltips import (
    ANNUAL_RETURN, TOTAL_RETURN, MAX_DRAWDOWN,
    SHARPE_RATIO, VOLATILITY, WIN_RATE, tip_icon,
)

# 默认只跑核心对比组（全部 26 个跑一遍要 30-60 秒；其余按需勾选）
DEFAULT_SELECTED = {
    "QQQ+择时+波动目标",   # 生产
    "双速趋势·12M+50日线",  # 趋势候选（分时段全胜）
    "QQQ+择时",            # 对照
    "满仓QQQ长期持有",      # 基准
    "双动量×凯利",          # 凯利配比（双动量系列只留这个）
}
DEFAULT_START = datetime(2006, 1, 1)

# 云端没有 API key / 磁盘是临时的：补数只会卡住页面，必须跳过
_IS_CLOUD = os.environ.get("MARKET_PULSE_CLOUD") == "1"
_API_OK = bool(get_api_key())
_CAN_REFRESH = _API_OK and not _IS_CLOUD

# 页面配置
st.set_page_config(
    page_title="策略回测 - Market Pulse",
    page_icon=" ",
    layout="wide",
)

# 策略注册表（按分类排序）
# 策略注册表：**按属性名解析**，缺类时跳过而不是整页报错
#
# 为什么不用 `from ... import XxxStrategy`：
# 1) Streamlit 只在页面脚本重跑时重载本文件，不会重载已 import 的 core 模块；
#    改了 strategies.py 却忘了重启服务时，硬 import 会让整页白屏。
# 2) 新增/重命名策略时，这里漏改一个名字只会少一个选项，不会炸整个页面。
_REGISTRY_SPEC = {
    "趋势跟踪策略": "TrendFollowingStrategy",
    "TSMOM 趋势跟随": "TimeSeriesMomentumStrategy",
    "CTA 突破跟随": "CTABreakoutStrategy",
    "动量吊灯跟随": "MomentumChandelierStrategy",
    "双动量策略": "DualMomentumStrategy",
    "回撤控制策略": "DrawdownControlStrategy",
    "双动量×凯利": "DualMomentumKellyStrategy",
    "双动量×满凯利": "DualMomentumFullKellyStrategy",
    "凯利·门槛8%": "DualMomentumKellyFilterStrategy",
    "凯利·70/30 CTA": "DualMomentumKellyCTASleeveStrategy",
    "凯利·70/30 反脆弱": "DualMomentumKellyHedgeSleeveStrategy",
    "成长动量·年度池": "StockMomentumYearlyStrategy",
    "成长动量·年度池·对照": "YearlySP500PoolStrategy",
    "QQQ+择时": "QQQTimingStrategy",
    "QQQ+择时+波动目标": "VolTargetQQQStrategy",
    "双速趋势·12M+50日线": "DualSpeedTrendStrategy",
    "核心卫星·QQQ+残差动量": "CoreSatelliteStrategy",
    "残差动量·卫星": "ResidualMomentumStrategy",
    "动态龙头·成交额+动量": "LeaderMomentumStrategy",
    "满仓QQQ长期持有": "QQQBuyHoldStrategy",
    "满仓SPY长期持有": "SPYBuyHoldStrategy",
    "风险平价策略": "RiskParityStrategy",
    "低相关性组合策略": "MinCorrelationStrategy",
    "尾部风险平价": "TailRiskParityStrategy",
    "回撤约束优化": "DrawdownConstraintStrategy",
    "反脆弱策略": "AntifragileStrategy",
    "反脆弱激进版": "AntifragileAggressiveStrategy",
    "反脆弱周频版": "AntifragileWeeklyStrategy",
}

STRATEGY_REGISTRY: Dict[str, type] = {}
_MISSING_STRATEGIES: List[str] = []
def _resolve_strategy(attr: str):
    """先在 strategies 里找，再在 pit_momentum 里找（年度池/残差系列在后者）"""
    return getattr(_strat_mod, attr, None) or getattr(_pit_mod, attr, None)


for _label, _attr in _REGISTRY_SPEC.items():
    _cls = _resolve_strategy(_attr)
    if _cls is None:
        _MISSING_STRATEGIES.append(f"{_label}({_attr})")
    else:
        STRATEGY_REGISTRY[_label] = _cls

# 按分类分组的策略顺序
CATEGORY_ORDER = ["趋势跟随", "趋势动量", "风险配置", "反脆弱"]


def get_data_manager():
    return DataManager()


def load_all_assets(
    dm: DataManager,
    start_date: str,
    end_date: str,
    extra_symbols: Optional[List[str]] = None,
    growth_symbols: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """加载资产数据（默认 STRATEGY_UNIVERSE；个股宇宙仅在选中策略需要时加载）"""
    all_symbols = dict(STRATEGY_UNIVERSE)
    if growth_symbols:
        for s in growth_symbols:
            all_symbols.setdefault(s, s)
    if extra_symbols:
        for s in extra_symbols:
            all_symbols.setdefault(s, s)

    data = {}
    for symbol in all_symbols:
        df = dm.load(symbol, start_date, end_date)
        if not df.empty:
            data[symbol] = df

    return data


@st.cache_data(ttl=1800, show_spinner=False)
def _load_all_assets_cached(
    start: str, end: str, growth: tuple, extra: tuple
) -> Dict[str, pd.DataFrame]:
    """带缓存的资产加载（key 用不可变的 tuple；TTL 30 分钟）

    原来每次重跑都要从 SQLite 拉 600+ 只票，首屏 5-10 秒；缓存后切换参数几乎瞬时。
    """
    dm = get_data_manager()
    return load_all_assets(
        dm,
        start_date=start,
        end_date=end,
        growth_symbols=list(growth) or None,
        extra_symbols=list(extra) or None,
    )


def _growth_symbols_for(strategy_names: List[str]) -> List[str]:
    """收集选中策略的个股池（含 SPY/QQQ/SHY 防御腿）。"""
    needed = set()
    for name in strategy_names:
        cls = STRATEGY_REGISTRY.get(name)
        su = getattr(cls, "stock_universe", None) if cls else None
        if su:
            needed.update(su.keys())
            needed.update(getattr(cls, "full_universe", {}).keys())
    return sorted(needed)


def _ensure_cash_proxy(data: Dict[str, pd.DataFrame], start_date: str, dm) -> Optional[str]:
    """SHY 真数据 2002-07 才有；更早的回测用 SHY_SYNTH（FRED 3M 国库券合成）补齐。

    否则 2000-2002 的回测里「闲钱」不产生收益，个股仓位也会因为缺现金腿而不完整。
    """
    cash = CASH_PROXY
    if cash not in data or data[cash].empty:
        return None
    first = pd.to_datetime(data[cash]["date"]).min()
    if first <= pd.Timestamp(start_date):
        return None
    synth = dm.load("SHY_SYNTH", end_date=first.strftime("%Y-%m-%d"))
    if synth is None or synth.empty:
        return f"⚠️ {cash} 只有 {first.date()} 起的数据，且没有可用的合成现金序列"
    head = synth[pd.to_datetime(synth["date"]) < first]
    if head.empty:
        return None
    merged = pd.concat([head, data[cash]], ignore_index=True).sort_values("date")
    data[cash] = merged.reset_index(drop=True)
    return (
        f"ℹ️ {cash} 真实数据从 {first.date()} 起，之前用 SHY_SYNTH（FRED 3M 国库券合成）补齐"
    )


def _universe_coverage(
    strategy_names: List[str], data: Dict[str, pd.DataFrame], start_date: str
) -> tuple:
    """覆盖率 = 「**当年成分**中已有数据的比例」。

    注意分母：年度池/残差这类策略的 `get_all_symbols()` 返回的是**全历史并集**（1000+ 只），
    拿它当分母会算出 41% 这种虚低值。真正可选的只有"当年成分"（约 500 只），
    所以有 `universe.members_at()` 时必须用它当分母。
    """
    start = pd.Timestamp(start_date)
    notes: List[str] = []
    coverages = []
    for name in strategy_names:
        cls = STRATEGY_REGISTRY.get(name)
        if cls is None:
            continue
        try:
            inst = cls()
            symbols = list(inst.get_all_symbols())
        except Exception:
            continue
        # 当年成分优先（年度池/残差动量）
        denom = None
        uni = getattr(inst, "universe", None)
        if uni is not None and hasattr(uni, "members_at"):
            try:
                denom = uni.members_at(start)
            except Exception:
                denom = None
        if denom:
            pool = list(denom)
            basis = "当年成分"
        else:
            pool = symbols
            basis = "策略宇宙"

        present = [s for s in pool if s in data and not data[s].empty]
        if not present:
            notes.append(f"⚠️ {name}：{basis}内没有任何数据")
            continue
        firsts = {s: pd.to_datetime(data[s]["date"]).min() for s in present}
        ready = [s for s, d in firsts.items() if d <= start]
        ratio = len(ready) / len(pool)
        coverages.append(ratio)
        if ratio < 0.5:
            ordered = sorted(firsts.values())
            target = int(len(pool) * 0.8)
            hint = ordered[min(target, len(ordered) - 1)]
            notes.append(
                f"⚠️ {name}：{start.date()} 的{basis} {len(pool)} 只中只有 {len(ready)} 只有价格"
                f"（{ratio:.0%}），回测会明显失真；建议起始 ≥ {hint.date()}"
            )
        else:
            notes.append(
                f"ℹ️ {name}：{start.date()} 的{basis} {len(pool)} 只中 {len(ready)} 只有价格"
                f"（{ratio:.0%}）；缺的多是退市票（免费数据拿不到），回撤偏乐观"
            )
    overall = min(coverages) if coverages else 1.0
    return notes, overall


@st.cache_data(ttl=3600, show_spinner=False)
def _run_backtests_cached(
    names: tuple, start: str, end: str, rf: float, commission: float, day: str
):
    """按天缓存回测结果：同一天重复打开页面直接命中，切换参数才重算。

    `day` 参与 key → 每天自动失效，不会用到昨天的曲线。
    """
    return run_backtests(
        list(names),
        start_date=start,
        end_date=end,
        risk_free_rate=rf,
        commission_rate=commission,
        refresh_data=False,
    )


def run_backtests(
    strategy_names: List[str],
    start_date: str,
    end_date: str,
    risk_free_rate: float,
    commission_rate: float,
    refresh_data: bool = False,
) -> tuple:
    """运行回测，返回 (results, notes)。

    notes 是给界面看的数据完整性提示（覆盖率不足、现金腿补齐等）。
    """
    notes: List[str] = []
    dm = get_data_manager()

    # 预取：确保数据库覆盖回测区间 + 预热期
    # 策略需要 ~252 个交易日回望，用 370 天日历天确保覆盖
    warmup_calendar_days = 370
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    # 数据加载起始 = 用户起始 - warmup（给策略足够的回望数据）
    load_start = (start_dt - timedelta(days=warmup_calendar_days)).strftime("%Y-%m-%d")
    days_needed = (end_dt - start_dt).days + warmup_calendar_days + 30
    dm.prefetch_for_backtest(days_needed)
    # 成长动量用到美股个股：只补缺数/过旧的标的，避免每次全量连打 API
    # 加载：只要选了成长动量就要把个股宇宙读进来（本地库，快）
    need_stocks = any(name.startswith("成长动量") for name in strategy_names)
    stock_syms = _growth_symbols_for(strategy_names) if need_stocks else []
    if need_stocks and refresh_data and _CAN_REFRESH:
        try:
            stale = dm.us_stocks_need_refresh(load_start, end_date, symbols=stock_syms)
            if stale:
                # 600 只票里大量是已退市（最后数据停在 2019），补它们既慢又没用：
                # 8 秒/只 × 600 = 80 分钟，页面直接卡死。这里只补「还在交易」的，
                # 且单次上限 20 只，剩下的下次运行再补。
                # 只补「最近没更新」的票：起始日早导致的“历史覆盖不足”交给 research 补数脚本，
                # 否则每次运行都会重拉几十只，页面卡 3 分钟
                recent_cut = (end_dt - timedelta(days=7)).strftime("%Y-%m-%d")
                stale = [
                    s for s in stale
                    if (dm.storage.get_last_date(s) or "") < recent_cut
                ]
                alive_cut = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

                def _still_trading(sym: str) -> bool:
                    last = dm.storage.get_last_date(sym)
                    return last is not None and last >= alive_cut

                dead = [s for s in stale if not _still_trading(s)]
                stale = [s for s in stale if _still_trading(s)][:10]
                if dead:
                    notes.append(f"ℹ️ 跳过 {len(dead)} 只退市/停更票的补数（沿用已有历史）")
            if stale:
                import logging
                logging.getLogger(__name__).info(
                    f"补拉 {len(stale)} 只个股（其余已有覆盖）: {stale[:8]}..."
                )
                est_min = max(1, len(stale) * 8 // 60)
                st.info(f"首次需补拉 {len(stale)} 只个股，约 {est_min} 分钟…")
                dm.fetch_us_stocks(
                    outputsize=max(250, int(days_needed * 252 / 365)),
                    symbols=stale,
                )
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(f"预取美股个股失败: {e}")

    # 加载数据（缓存 30 分钟；勾选「回测前补最新数据」时会自动清缓存）
    if refresh_data:
        _load_all_assets_cached.clear()
    all_data = _load_all_assets_cached(
        load_start,
        end_date,
        tuple(sorted(stock_syms or [])),
        tuple(),
    )

    if not all_data:
        return [], ["⚠️ 数据为空，请先获取数据"]

    cash_note = _ensure_cash_proxy(all_data, start_date, dm)
    if cash_note:
        notes.append(cash_note)
    cov_notes, coverage = _universe_coverage(strategy_names, all_data, start_date)
    notes.extend(cov_notes)

    # 创建策略实例
    strategies = [STRATEGY_REGISTRY[name]() for name in strategy_names]

    # 运行回测：warmup=0，页面已通过 load_start 提供足够的历史数据
    engine = BacktestEngine(
        risk_free_rate=risk_free_rate,
        commission_rate=commission_rate,
        warmup_days=0,
    )
    # 年度池/PIT 这类「600 只票」的策略有 prepare()，必须走 pass_full_data 快路径，
    # 否则每次调仓都要对所有票做 boolean mask，一次回测要 5-7 分钟
    fast = [s_ for s_ in strategies if hasattr(s_, "prepare")]
    slow = [s_ for s_ in strategies if not hasattr(s_, "prepare")]
    results = []
    if slow:
        results += engine.run_comparison(slow, all_data, start_date, end_date)
    if fast:
        results += engine.run_comparison(
            fast, all_data, start_date, end_date, pass_full_data=True
        )

    # 实际起始日（引擎以 SPY 交易日历为准，可能晚于用户选择）
    starts = [
        pd.to_datetime(r.equity_curve.index[0]).date()
        for r in results
        if not r.equity_curve.empty
    ]
    if starts and (pd.Timestamp(min(starts)) - pd.Timestamp(start_date)).days > 7:
        notes.append(
            f"ℹ️ 实际回测起点 {min(starts)}（晚于所选 {start_date}：该策略宇宙当时还没数据）"
        )
    return results, notes


def render_equity_chart(results: List[BacktestResult]):
    """渲染收益曲线对比图"""
    equity_data = {}
    for r in results:
        if r.equity_curve.empty:
            continue
        df = pd.DataFrame({
            "date": r.equity_curve.index,
            "close": r.equity_curve.values,
        })
        equity_data[r.strategy_name] = df

    if equity_data:
        fig = create_multi_line_chart(
            equity_data, title="策略收益曲线对比（可缩放）", normalize=False, rangeslider=True
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"scrollZoom": True, "displaylogo": False},
        )
        st.caption(
            "拖动底部滑块或框选放大；双击图表 / 点「全部」回到初始区间。"
            "缩放只改视图，不重新拉数据或重算。"
        )

        # 区间观察：只对已算好的净值切片，不重跑回测
        first = min(df["date"].min() for df in equity_data.values())
        last = max(df["date"].max() for df in equity_data.values())
        c1, c2, c3 = st.columns([1, 1, 1])
        win_start = c1.date_input("观察起点", value=first.date(), min_value=first.date(), max_value=last.date(), key="zoom_start")
        win_end = c2.date_input("观察终点", value=last.date(), min_value=first.date(), max_value=last.date(), key="zoom_end")
        if c3.button("重置到全区间", key="zoom_reset"):
            st.session_state["zoom_start"] = first.date()
            st.session_state["zoom_end"] = last.date()
            st.rerun()

        if win_start >= win_end:
            st.warning("观察起点必须早于终点")
        else:
            rows = []
            for name, df in equity_data.items():
                seg = df[(df["date"].dt.date >= win_start) & (df["date"].dt.date <= win_end)]
                if len(seg) < 2:
                    continue
                nav = seg["close"].to_numpy(dtype=float)
                ret = nav[-1] / nav[0] - 1
                dd = float((nav / np.maximum.accumulate(nav) - 1).min())
                rows.append({
                    "策略": name,
                    "区间收益": f"{ret * 100:+.1f}%",
                    "区间最大回撤": f"{dd * 100:.1f}%",
                    "区间天数": len(seg),
                })
            if rows:
                st.markdown(f"**{win_start} → {win_end} 区间表现**（净值仍从全局起点归一，未重置）")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_drawdown_chart(results: List[BacktestResult]):
    """渲染回撤对比图"""
    dd_data = {}
    for r in results:
        if r.drawdown_curve.empty:
            continue
        dd_data[r.strategy_name] = r.drawdown_curve

    if dd_data:
        fig = create_drawdown_chart(dd_data, title="策略回撤对比")
        st.plotly_chart(fig, use_container_width=True)


def render_metrics_table(results: List[BacktestResult]):
    """渲染指标对比表格"""
    rows = []
    for r in results:
        strategy_cls = STRATEGY_REGISTRY.get(r.strategy_name)
        cat_label = ""
        if strategy_cls and strategy_cls.category in STRATEGY_CATEGORIES:
            cat_label = STRATEGY_CATEGORIES[strategy_cls.category]["label"]
        rows.append({
            "分类": cat_label,
            "策略": r.strategy_name,
            "年化收益": f"{r.annualized_return:+.2f}%",
            "总收益": f"{r.total_return:+.2f}%",
            "最大回撤": f"{r.max_drawdown:.2f}%",
            "夏普比率": f"{r.sharpe_ratio:.2f}",
            "年化波动率": f"{r.volatility:.2f}%",
            "月度胜率": f"{r.win_rate:.1f}%",
            "再平衡次数": r.num_rebalances,
        })

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={
                         "年化收益": st.column_config.TextColumn(help=ANNUAL_RETURN),
                         "总收益": st.column_config.TextColumn(help=TOTAL_RETURN),
                         "最大回撤": st.column_config.TextColumn(help=MAX_DRAWDOWN),
                         "夏普比率": st.column_config.TextColumn(help=SHARPE_RATIO),
                         "年化波动率": st.column_config.TextColumn(help=VOLATILITY),
                         "月度胜率": st.column_config.TextColumn(help=WIN_RATE),
                     })


def render_strategy_card(result: BacktestResult):
    """渲染单个策略详情卡片"""
    strategy_cls = STRATEGY_REGISTRY.get(result.strategy_name)
    cat_label = ""
    if strategy_cls and strategy_cls.category in STRATEGY_CATEGORIES:
        cat_label = STRATEGY_CATEGORIES[strategy_cls.category]["label"]

    # 策略名称 + 分类标签（大字）
    st.markdown(f"### {result.strategy_name}")
    if cat_label:
        st.caption(cat_label)

    # 策略描述
    if strategy_cls:
        st.caption(strategy_cls.description)

    # 反脆弱策略：显示对冲参数
    if strategy_cls and hasattr(strategy_cls, "hedge_monthly_cost"):
        otm_pct = strategy_cls.hedge_otm_threshold * 100
        vol_pct = getattr(strategy_cls, "hedge_vol", 0.20) * 100
        use_bs = getattr(strategy_cls, "use_bs_cost", False)
        freq = getattr(strategy_cls, "rebalance_freq", "M")
        freq_label = {"M": "月", "W": "周", "D": "日"}.get(freq, "月")
        freq_t = {"M": 12, "W": 52, "D": 252}.get(freq, 12)
        if use_bs:
            cost_desc = f"BS公允价值定价 (vol={vol_pct:.0f}%)"
        else:
            cost_pct = strategy_cls.hedge_monthly_cost * 100
            annual_cost = cost_pct * 12
            cost_desc = f"权利金 {cost_pct:.1f}%/月 ({annual_cost:.1f}%/年)"
        st.caption(
            f"对冲参数: {cost_desc}"
            f" · OTM {otm_pct:.0f}%"
            f" · {freq_label}频结算 (T=1/{freq_t})"
        )

    st.divider()

    # 核心指标 — 用 HTML 控制字号
    metrics_html = f"""
    <div style="display:flex; gap:24px; flex-wrap:wrap; margin:8px 0;">
        <div style="flex:1; min-width:120px;">
            <div style="font-size:13px; color:#888;">年化收益{tip_icon(ANNUAL_RETURN)}</div>
            <div style="font-size:18px; font-weight:600; color:{'#2ecc71' if result.annualized_return >= 0 else '#e74c3c'};">
                {result.annualized_return:+.2f}%
            </div>
        </div>
        <div style="flex:1; min-width:120px;">
            <div style="font-size:13px; color:#888;">最大回撤{tip_icon(MAX_DRAWDOWN)}</div>
            <div style="font-size:18px; font-weight:600; color:#e74c3c;">
                {result.max_drawdown:.2f}%
            </div>
        </div>
        <div style="flex:1; min-width:120px;">
            <div style="font-size:13px; color:#888;">夏普比率{tip_icon(SHARPE_RATIO)}</div>
            <div style="font-size:18px; font-weight:600;">{result.sharpe_ratio:.2f}</div>
        </div>
        <div style="flex:1; min-width:120px;">
            <div style="font-size:13px; color:#888;">总收益{tip_icon(TOTAL_RETURN)}</div>
            <div style="font-size:18px; font-weight:600; color:{'#2ecc71' if result.total_return >= 0 else '#e74c3c'};">
                {result.total_return:+.2f}%
            </div>
        </div>
        <div style="flex:1; min-width:120px;">
            <div style="font-size:13px; color:#888;">年化波动率{tip_icon(VOLATILITY)}</div>
            <div style="font-size:18px; font-weight:600;">{result.volatility:.2f}%</div>
        </div>
        <div style="flex:1; min-width:120px;">
            <div style="font-size:13px; color:#888;">月度胜率{tip_icon(WIN_RATE)}</div>
            <div style="font-size:18px; font-weight:600;">{result.win_rate:.1f}%</div>
        </div>
    </div>
    """
    st.markdown(metrics_html, unsafe_allow_html=True)

    # 权重历史
    if not result.weight_history.empty:
        with st.expander("查看持仓历史"):
            display_df = result.weight_history.copy()
            weight_cols = [c for c in display_df.columns if c != "date"]
            for col in weight_cols:
                display_df[col] = display_df[col].apply(
                    lambda x: f"{x:.1%}" if pd.notna(x) and x > 0 else ""
                )
            display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
            st.dataframe(display_df, use_container_width=True, hide_index=True)


def _render_strategy_status():
    """策略全景：读 scripts/strategy_status.py 产出的统一口径状态表"""
    path = Path(__file__).parent.parent / "data" / "research" / "runs" / "strategy_status.csv"
    if not path.exists():
        st.info("还没有状态表：运行 `python3 scripts/strategy_status.py`（约 3 分钟）")
        return
    try:
        df = pd.read_csv(path)
    except Exception:
        st.warning("状态表解析失败，重跑 scripts/strategy_status.py")
        return
    if df.empty:
        st.info("状态表为空")
        return
    st.caption(
        f"口径 **{df['window'].iloc[0]}**　按 Calmar 排序　"
        "（跑 `python3 scripts/strategy_status.py` 刷新，约 3 分钟）"
    )
    cols = [c for c in ["strategy", "category", "cagr", "max_dd", "calmar", "3y_med", "3y_worst", "note"] if c in df.columns]
    show = df[cols].rename(columns={
        "strategy": "策略", "category": "分类", "cagr": "年化%", "max_dd": "最大回撤%",
        "calmar": "Calmar", "3y_med": "3年滚动中位%", "3y_worst": "最差3年%", "note": "口径提示",
    })
    st.dataframe(show, use_container_width=True, hide_index=True)


def main():
    st.title("  策略回测")
    st.caption("策略发现与历史表现对比")

    from app.components.data_freshness import ensure_fresh, render_data_status

    render_data_status("SPY")

    if _MISSING_STRATEGIES:
        st.warning(
            "以下策略类在当前代码里找不到（已跳过，不影响其它策略）："
            + "、".join(_MISSING_STRATEGIES)
            + "　—— 通常是改了 `core/strategy/*.py` 后 Streamlit 进程未重启，"
            "刷新页面或重启 `streamlit run` 即可。"
        )

    with st.expander("  策略全景（全部策略状态，点开看）", expanded=False):
        _render_strategy_status()

    dm = get_data_manager()

    # 侧边栏：回测参数
    with st.sidebar:
        st.subheader("回测参数")

        col_start, col_end = st.columns(2)
        with col_start:
            backtest_start = st.date_input(
                "起始日期",
                value=DEFAULT_START,
                min_value=datetime(2005, 1, 1),
                max_value=datetime.now(),
            )
        with col_end:
            backtest_end = st.date_input(
                "结束日期",
                value=datetime.now(),
                min_value=backtest_start,
                max_value=datetime.now(),
            )
        st.caption(
            "**回测统一从 2006-01 起**：更早的年份 S&P 成分价格覆盖率 <55%（缺的大多是后来退市的票，"
            "免费数据源拿不到），2000-2002 连债腿都不全。\n\n"
            "数据覆盖：SPY/QQQ/CL/板块 ETF 1999-06｜EFA 2001-08｜TLT/IEF/SHY 2002-07｜"
            "GLD 2004-11｜EEM 2008-01｜个股 1999-06（55 股完整）｜A股行业 2009-2020｜日经 2022。\n\n"
            "⚠️ 生产策略是 **QQQ+择时**（只看 SPY 12M，不选股）。个股类策略（年度池/残差动量）都受"
            "「退市票拿不到价格」影响，收益偏乐观；固定 55 股的对照已从本页移除（后视镜，无实战意义）。"
        )
        days_option = (backtest_end - backtest_start).days

        risk_free_rate = st.number_input(
            "无风险利率 (%)",
            min_value=0.0,
            max_value=10.0,
            value=3.0,
            step=0.5,
        ) / 100

        commission_rate = st.number_input(
            "交易佣金 (%)",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
        ) / 100

        st.divider()

        st.subheader("策略选择")
        selected_strategies = []
        for cat_key in CATEGORY_ORDER:
            cat = STRATEGY_CATEGORIES[cat_key]
            st.markdown(f"**{cat['label']}** · {cat['subtitle']}")
            # 找出属于该分类的策略
            cat_strategies = [
                name for name, cls in STRATEGY_REGISTRY.items()
                if cls.category == cat_key
            ]
            for name in cat_strategies:
                if st.checkbox(
                    name, value=name in DEFAULT_SELECTED, key=f"cb_{name}"
                ):
                    selected_strategies.append(name)
            st.caption(cat["description"])
            # 反脆弱策略数据来源提示
            if cat_key == "反脆弱":
                st.warning(
                    "反脆弱策略参数说明：\n"
                    "- 标准版: 5% OTM, 月频结算, vol=20%\n"
                    "- 激进版: 3% OTM, 月频结算, vol=20%\n"
                    "- 周频版: 3% OTM, 周频结算 (T=1/52), vol=20%\n"
                    "- 日频版: 2% OTM, 日频结算 (T=1/252), vol=30%\n"
                    "所有策略均用 BS 公式动态计算权利金成本，赔付仅计内在价值（无时间价值虚增）。\n"
                    "买保险有成本，对冲策略收益低于纯双动量是正常的。",
                    icon="⚠️",
                )
            st.divider()

        refresh_data = st.checkbox(
            "回测前补最新数据（默认开）",
            value=_CAN_REFRESH,
            help="勾选后先补齐过旧的行情（个股策略最多补 10 只，8 秒/只）；"
                 "纯 ETF 策略下是秒级空操作。结果会按天缓存，重复打开页面不再重算。",
        )

        run_clicked = st.button("  重新计算（清缓存）", use_container_width=True, type="primary")

        # 数据诊断
        with st.expander("  数据诊断"):
            stats = dm.get_stats()
            if stats.empty:
                st.warning("数据库为空，请先获取数据")
            else:
                for _, row in stats.iterrows():
                    st.caption(f"{row['symbol']}: {row['first_date']} ~ {row['last_date']} ({row['rows']} 条)")

    # 主区域
    if not selected_strategies:
        st.info("请在侧边栏选择至少一个策略")
        return

    if run_clicked:
        # 手动重算 = 明确要求最新结果，清掉当天缓存
        _run_backtests_cached.clear()
        _load_all_assets_cached.clear()

    # 首次进入自动跑一遍；同一天再次打开直接命中缓存（毫秒级）
    need_stocks = any(name.startswith("成长动量") for name in selected_strategies)
    refresh_data = refresh_data and _CAN_REFRESH
    use_cache = not (refresh_data and need_stocks)
    today_key = datetime.now().strftime("%Y-%m-%d")

    # 兜底补数：打开页面就把 SPY/QQQ/SHY 补到最新交易日（缓存 30 分钟）
    if refresh_data:
        updated = ensure_fresh(["SPY", "QQQ", "SHY"])
        if updated:
            _load_all_assets_cached.clear()
            _run_backtests_cached.clear()

    with st.spinner("计算回测中（首次约 5-20 秒，之后同一天秒开）…"):
        if use_cache:
            results, data_notes = _run_backtests_cached(
                tuple(selected_strategies),
                backtest_start.strftime("%Y-%m-%d"),
                backtest_end.strftime("%Y-%m-%d"),
                risk_free_rate,
                commission_rate,
                today_key,
            )
        else:
            results, data_notes = run_backtests(
                selected_strategies,
                start_date=backtest_start.strftime("%Y-%m-%d"),
                end_date=backtest_end.strftime("%Y-%m-%d"),
                risk_free_rate=risk_free_rate,
                commission_rate=commission_rate,
                refresh_data=True,
            )

    st.caption(
        f"回测区间 **{backtest_start:%Y-%m-%d} → {backtest_end:%Y-%m-%d}**　"
        f"策略 {len(selected_strategies)} 个　"
        f"{'（缓存命中，改参数或点「重新计算」会重跑）' if use_cache else '（含数据补拉）'}"
    )

    for note in data_notes:
        if note.startswith("⚠️"):
            st.warning(note)
        else:
            st.info(note)

    if not results:
        st.error("回测失败：数据不足")
        return

    # 过滤有效结果
    valid_results = [r for r in results if not r.equity_curve.empty]
    if not valid_results:
        st.error("所有策略数据不足，无法生成回测结果")
        return

    # ============================================================
    # 策略表现对比
    # ============================================================
    st.subheader("  策略表现对比")

    # 反脆弱策略数据说明
    has_antifragile = any("反脆弱" in r.strategy_name for r in valid_results)
    if has_antifragile:
        st.info(
            "  **反脆弱策略说明**: 模拟 SPY put 期权，赔付采用简化 Black-Scholes 公式——"
            "SPY 跌幅超 OTM 阈值时产生凸性收益，跌幅越大收益加速增长。"
            "支持月/周/日三种结算频率，更高频可捕捉更细粒度的暴跌。"
            "如需精确回测，需接入付费期权数据源（ORATS、CBOE DataShop 等）。",
            icon="ℹ️",
        )

    render_equity_chart(valid_results)
    render_drawdown_chart(valid_results)

    st.divider()

    # ============================================================
    # 核心指标对比
    # ============================================================
    st.subheader("  核心指标对比")

    render_metrics_table(valid_results)

    # 最优策略提示
    if len(valid_results) > 1:
        best_sharpe = max(valid_results, key=lambda r: r.sharpe_ratio)
        best_return = max(valid_results, key=lambda r: r.annualized_return)
        lowest_dd = max(valid_results, key=lambda r: r.max_drawdown)  # 回撤是负值，max 即最小回撤

        col1, col2, col3 = st.columns(3)
        col1.info(f"**最高夏普**: {best_sharpe.strategy_name} ({best_sharpe.sharpe_ratio:.2f})")
        col2.info(f"**最高收益**: {best_return.strategy_name} ({best_return.annualized_return:+.2f}%)")
        col3.info(f"**最低回撤**: {lowest_dd.strategy_name} ({lowest_dd.max_drawdown:.2f}%)")

    st.divider()

    # ============================================================
    # 各策略详情
    # ============================================================
    st.subheader("  各策略详情")

    # 2 列布局
    cols = st.columns(2)
    for i, result in enumerate(valid_results):
        with cols[i % 2]:
            render_strategy_card(result)
            if i < len(valid_results) - 1:
                st.divider()


if __name__ == "__main__":
    main()
