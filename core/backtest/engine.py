"""回测引擎 - 模拟策略在历史数据上的表现"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from core.strategy.indicators import calc_drawdown
from core.data.config import CASH_PROXY


@dataclass
class BacktestResult:
    """回测结果"""

    strategy_name: str
    equity_curve: pd.Series  # index=date, value=组合净值 (起始=1.0)
    drawdown_curve: pd.Series  # index=date, value=回撤 (负值)
    daily_returns: pd.Series  # index=date, value=日收益率
    total_return: float  # 总收益率 (%)
    annualized_return: float  # 年化收益率 (%)
    max_drawdown: float  # 最大回撤 (%)
    sharpe_ratio: float  # 夏普比率
    volatility: float  # 年化波动率 (%)
    win_rate: float  # 月度胜率 (%)
    num_rebalances: int  # 再平衡次数
    weight_history: pd.DataFrame  # 每次再平衡的权重记录
    dd_brake_events: list = field(default_factory=list)  # 组合回撤刹车触发记录
    delist_events: list = field(default_factory=list)  # 退市/停价清仓记录


def _calc_option_payoff(
    drop: float, otm_threshold: float, cost: float, vol: float = 0.20,
    period_months: float = 1.0,
) -> float:
    """计算 OTM put 到期日赔付（仅内在价值，无时间价值）。

    Args:
        drop: 周期跌幅（**正值**，0.08 = 跌 8%）
        otm_threshold: OTM 虚值比例（0.05 = 5%）
        cost: 周期权利金（占组合比例）。**调用方已经扣除过，这里只做接口兼容，不再重复扣**
        vol: 未使用，保留接口兼容
        period_months: 未使用，保留接口兼容

    Returns:
        赔付占名义本金的比例。drop <= otm_threshold 时返回 0。

    注意（2026-10-26 修）：原实现返回 (put_value - premium)/S0，而调用方在此之前
    已经 `portfolio_value *= (1 - period_hedge_cost)`，等于把权利金扣了两次。
    """
    if drop <= otm_threshold:
        return 0.0  # 未触发，无赔付（成本已由调用方扣除）

    S0 = 100.0
    K = S0 * (1 - otm_threshold)
    S1 = S0 * (1 - drop)

    # 到期日 put 内在价值（欧式期权到期结算，无时间价值）
    put_value = max(K - S1, 0.0)
    return put_value / S0


def _bs_put_premium(
    spot: float, strike: float, vol: float, period_months: float, r: float = 0.03,
) -> float:
    """计算 BS put 权利金（占 spot 比例）。

    用于动态计算每周期对冲成本，替代固定比例成本。
    """
    import math

    T = period_months / 12.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(spot / strike) + (r + 0.5 * vol ** 2) * T) / (vol * sqrt_T)
    d2 = d1 - vol * sqrt_T

    def _norm_cdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    put_value = strike * math.exp(-r * T) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
    return put_value / spot


class BacktestEngine:
    """回测引擎 - 月度再平衡，按日计算组合收益"""

    def __init__(
        self,
        risk_free_rate: float = 0.03,
        commission_rate: float = 0.001,
        warmup_days: int = 252,
    ):
        """
        Args:
            risk_free_rate: 无风险利率，默认 3%
            commission_rate: 交易佣金率，默认 0.1%
            warmup_days: 指标预热天数，跳过前 N 天
        """
        self.risk_free_rate = risk_free_rate
        self.commission_rate = commission_rate
        self.warmup_days = warmup_days

    # 再平衡频率 → 周期长度（月）
    _FREQ_TO_MONTHS = {"M": 1.0, "W": 1.0 / 4.33, "D": 1.0 / 21.0, "Q": 3.0}

    def run(
        self,
        strategy,
        all_data: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
        hedge_monthly_cost: Optional[float] = None,
        hedge_otm_threshold: float = 0.05,
        hedge_leverage: float = 15.0,
        hedge_notional: float = 1.0,
        hedge_vol: float = 0.20,
        use_bs_cost: bool = False,
        rebalance_freq: str = "M",
        portfolio_dd_brake: bool = False,
        dd_halve: float = -0.10,
        dd_flatten: float = -0.15,
        dd_restore: Optional[float] = None,
        dd_brake_intraday: bool = False,
        delist_stale_days: Optional[int] = None,
        pass_full_data: bool = False,
    ) -> BacktestResult:
        """执行单个策略的回测

        Args:
            strategy: BaseStrategy 实例
            all_data: {symbol: DataFrame} 完整历史数据
            start_date: 回测开始日期 "YYYY-MM-DD"
            end_date: 回测结束日期 "YYYY-MM-DD"
            hedge_monthly_cost: 尾部对冲月成本比例（如 0.004 = 0.4%），None 表示无对冲
            hedge_otm_threshold: OTM put 虚值比例（如 0.05 = 5% OTM）
            hedge_leverage: 向后兼容参数，非线性赔付函数不依赖此值
            hedge_vol: BS 公式年化波动率（默认 20%，日频建议 30%）
            hedge_notional: 对冲覆盖的名义本金比例（1.0=全组合；0.3=只保 30% 仓位）。
                成本按 hedge_monthly_cost / BS 公式收取，赔付按 hedge_notional 缩放。
                **成本名义必须等于赔付名义**，否则会凭空虚增收益。
            use_bs_cost: True=用 BS 公式动态计算权利金成本（更真实），False=用固定 hedge_monthly_cost
            rebalance_freq: 再平衡频率 "M"(月) / "W"(周) / "D"(日)
            delist_stale_days: None=现状（退市股冻在最后价）；N>0=序列真结束（全量最后一根 bar）
                且最后价距当日超过 N 个交易日才清仓进现金代理。中段缺数（后面还有 bar）
                是数据洞，不触发清仓——恢复日一次性补上区间收益，比误判退市更接近真实持有
            portfolio_dd_brake: 是否启用组合回撤红线（风控：-10% 减半 / -15% 清仓）
            dd_halve: 减半阈值（负值，-0.10 = 回撤 10%）
            dd_flatten: 清仓阈值（负值，-0.15 = 回撤 15%）
            dd_restore: 恢复阈值。None=再平衡日直接按当前 DD 定档；
                给负值（如 -0.05）=已减仓后需 DD 收窄到该值以内才允许提高风险档
            dd_brake_intraday: True=月内每日检查紧急减仓；False=只在再平衡日评估
            pass_full_data: True=不再每次调仓复制「≤T」的 DataFrame，直接把全量数据交给
                策略，由策略自己按日期切片（策略需实现 prepare()/自行保证无前视）。
                600+ 只 × 300+ 次调仓时，光这一步 boolean mask 就要几分钟

        Returns:
            BacktestResult 回测结果
        """
        # 获取交易日序列（以 SPY 为基准）
        ref_symbol = "SPY" if "SPY" in all_data else list(all_data.keys())[0]
        ref_df = all_data[ref_symbol]
        trading_dates = ref_df[
            (ref_df["date"] >= start_date) & (ref_df["date"] <= end_date)
        ]["date"].reset_index(drop=True)

        if len(trading_dates) < 2:
            return self._empty_result(strategy.name)

        # 跳过预热期
        if len(trading_dates) > self.warmup_days:
            trading_dates = trading_dates.iloc[self.warmup_days:]
            trading_dates = trading_dates.reset_index(drop=True)

        # 获取再平衡日期
        rebalance_dates = self._get_rebalance_dates(trading_dates, freq=rebalance_freq)

        # 按频率换算周期参数
        period_months = self._FREQ_TO_MONTHS.get(rebalance_freq, 1.0)

        if not rebalance_dates:
            return self._empty_result(strategy.name)

        # 初始化
        portfolio_value = 1.0
        peak_value = 1.0
        current_weights = {}  # {symbol: weight}
        equity_records = []
        return_records = []
        weight_history = []
        hedge_costs = []
        hedge_payoffs = []
        dd_brake_events = []
        delist_events = []
        cash_proxy = CASH_PROXY
        risk_scale = 1.0  # 1.0=满配 / 0.5=已减半 / 0.0=已清仓

        def _fill_cash(weights: Dict[str, float]) -> Dict[str, float]:
            if cash_proxy not in all_data:
                return weights
            total_w = sum(weights.values()) if weights else 0.0
            if total_w < 1.0 - 1e-9:
                weights = dict(weights) if weights else {}
                weights[cash_proxy] = weights.get(cash_proxy, 0.0) + (1.0 - total_w)
                if weights[cash_proxy] <= 1e-9:
                    del weights[cash_proxy]
            return weights

        def _scale_risk(weights: Dict[str, float], scale: float) -> Dict[str, float]:
            """按 scale 压缩风险仓位，释放的资金进现金代理。scale=0 清仓"""
            new_w: Dict[str, float] = {}
            released = 0.0
            for s, w in (weights or {}).items():
                if s == cash_proxy:
                    new_w[s] = new_w.get(s, 0.0) + w
                else:
                    new_w[s] = new_w.get(s, 0.0) + w * scale
                    released += w * (1.0 - scale)
            if released > 1e-9:
                new_w[cash_proxy] = new_w.get(cash_proxy, 0.0) + released
            return {s: w for s, w in new_w.items() if w > 1e-9}

        def _dd_target_scale(dd: float) -> float:
            if dd <= dd_flatten:
                return 0.0
            if dd <= dd_halve:
                return 0.5
            return 1.0

        def _apply_dd_brake(weights: Dict[str, float], date, is_rebalance: bool = False):
            """组合回撤红线。再平衡日对新权重按当前 DD 定档；月内只降不升。"""
            nonlocal peak_value, risk_scale
            peak_value = max(peak_value, portfolio_value)
            if peak_value <= 0:
                return weights
            dd = portfolio_value / peak_value - 1.0
            target = _dd_target_scale(dd)

            if is_rebalance:
                # 滞后恢复（可选）：已减仓后，DD 收窄到 dd_restore 以内才允许提高风险档位
                # 注意：清仓后净值冻结，DD 不会自己修复——用 dd_restore 有死锁风险，
                # 默认 None（每次再平衡按当前 DD 重新定档）
                if dd_restore is not None and risk_scale < 1.0 and dd <= dd_restore:
                    target = min(target, risk_scale)
                if target < 1.0:
                    dd_brake_events.append(
                        {
                            "date": date,
                            "action": "flatten" if target == 0.0 else "halve",
                            "dd": dd,
                        }
                    )
                    risk_scale = target
                    return _scale_risk(weights, target)
                risk_scale = 1.0
                return weights

            # 月内：只允许进一步减仓，不提前恢复
            if target < risk_scale:
                dd_brake_events.append(
                    {
                        "date": date,
                        "action": "flatten" if target == 0.0 else "halve",
                        "dd": dd,
                    }
                )
                factor = target / risk_scale if risk_scale > 0 else 0.0
                risk_scale = target
                return _scale_risk(weights, factor)
            return weights

        # 构建各资产的日期索引，加速查找
        asset_indexed = {}
        for symbol, df in all_data.items():
            if not df.empty:
                asset_indexed[symbol] = df.set_index("date")["close"]

        # numpy 面板：逐日取价从「对整条索引做布尔掩码」改成 searchsorted（O(log n)）
        asset_np = {}
        for symbol, df in all_data.items():
            if df.empty:
                continue
            asset_np[symbol] = (
                pd.to_datetime(df["date"]).to_numpy(dtype="datetime64[ns]"),
                df["close"].to_numpy(dtype=float),
            )

        def _last_close(symbol: str, when) -> Optional[float]:
            """≤ when 的最后一根收盘价；无数据返回 None。"""
            item = asset_np.get(symbol)
            if item is None:
                return None
            dates, close = item
            i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(when)), side="right")) - 1
            return None if i < 0 else float(close[i])

        def _last_bar_idx(symbol: str, when) -> int:
            item = asset_np.get(symbol)
            if item is None:
                return -1
            dates, _ = item
            return int(np.searchsorted(dates, np.datetime64(pd.Timestamp(when)), side="right")) - 1

        # 提速路径：让策略一次性预计算（PIT 的 numpy 面板），之后每次调仓不再全表过滤
        if pass_full_data and hasattr(strategy, "prepare"):
            strategy.prepare(all_data)

        # SPY 价格索引（用于计算月度收益 + 对冲收益）
        spy_series = asset_indexed.get("SPY")
        spy_period_start_price = None  # 上一再平衡日的 SPY 价格

        # 逐再平衡周期模拟
        for i, rebal_date in enumerate(rebalance_dates):
            # --- 尾部对冲逻辑 ---
            period_hedge_cost = 0.0
            period_hedge_payoff = 0.0

            if hedge_monthly_cost is not None and spy_series is not None:
                if use_bs_cost:
                    # BS 公允价值模式：用公式计算 OTM put 权利金
                    # K = S × (1 - otm_threshold)，与赔付函数使用相同的行权价
                    spy_price_available = spy_series[spy_series.index <= rebal_date]
                    if len(spy_price_available) > 0:
                        spy_spot = spy_price_available.iloc[-1]
                        otm_strike = spy_spot * (1 - hedge_otm_threshold)
                        period_hedge_cost = _bs_put_premium(
                            spy_spot, otm_strike, hedge_vol, period_months,
                        )
                    else:
                        period_hedge_cost = hedge_monthly_cost * period_months
                else:
                    # 固定成本模式：月成本 × 周期长度
                    period_hedge_cost = hedge_monthly_cost * period_months
                portfolio_value *= (1 - period_hedge_cost)
                hedge_costs.append({"date": rebal_date, "cost": period_hedge_cost})

                # 计算 SPY 周期跌幅，调用非线性赔付函数
                if spy_period_start_price is not None:
                    spy_available = spy_series[spy_series.index <= rebal_date]
                    if len(spy_available) > 0:
                        spy_current = spy_available.iloc[-1]
                        spy_period_return = (spy_current / spy_period_start_price) - 1

                        # SPY 跌幅超过 OTM 阈值 → 期权产生收益
                        if spy_period_return < -hedge_otm_threshold:
                            max_dd = abs(spy_period_return)
                            period_hedge_payoff = _calc_option_payoff(
                                max_dd, hedge_otm_threshold, period_hedge_cost,
                                vol=hedge_vol, period_months=period_months,
                            ) * hedge_notional
                            portfolio_value *= (1 + period_hedge_payoff)
                            hedge_payoffs.append({
                                "date": rebal_date,
                                "spy_return": spy_period_return,
                                "payoff": period_hedge_payoff,
                            })

                # 记录本周期起始 SPY 价格
                spy_available = spy_series[spy_series.index <= rebal_date]
                if len(spy_available) > 0:
                    spy_period_start_price = spy_available.iloc[-1]

            # 策略计算目标权重（按策略宇宙过滤，避免个股数据污染 ETF 策略）
            if pass_full_data and hasattr(strategy, "prepare"):
                data_window = all_data  # 策略已 prepare，自行按日期切片
            else:
                allowed = (
                    set(strategy.get_all_symbols())
                    if hasattr(strategy, "get_all_symbols")
                    else None
                )
                data_window = {
                    sym: df[df["date"] <= rebal_date]
                    for sym, df in all_data.items()
                    if not df.empty and (allowed is None or sym in allowed)
                }
            try:
                new_weights = strategy.generate_weights(rebal_date, data_window)
            except Exception:
                new_weights = current_weights

            # 组合回撤红线：用引擎真实净值（含佣金）算 DD，对新权重只降不升
            if portfolio_dd_brake:
                new_weights = _apply_dd_brake(new_weights, rebal_date, is_rebalance=True)
            else:
                peak_value = max(peak_value, portfolio_value)

            # 闲钱进短债：未配满仓位买入 CASH_PROXY，避免 0% 闲置拖累
            new_weights = _fill_cash(new_weights)

            # 记录权重
            weight_record = {"date": rebal_date}
            weight_record.update(new_weights)
            weight_history.append(weight_record)

            # 计算换手成本
            all_symbols = set(list(current_weights.keys()) + list(new_weights.keys()))
            turnover = sum(
                abs(new_weights.get(s, 0) - current_weights.get(s, 0))
                for s in all_symbols
            )
            cost = turnover * self.commission_rate
            portfolio_value *= (1 - cost)

            prior_weights = current_weights   # 上一周期实际持有的权重（算区间收益必须用它）
            current_weights = new_weights

            # 再平衡后立即记录权益点（确保成本扣除和权重变化被捕捉）
            equity_records.append({"date": rebal_date, "value": portfolio_value})
            peak_value = max(peak_value, portfolio_value)

            # 确定本周期结束日期
            if i + 1 < len(rebalance_dates):
                period_end = rebalance_dates[i + 1]
            else:
                period_end = trading_dates.iloc[-1]

            # 本周期内的交易日（不含再平衡日，避免与上面的权益点重复）
            period_mask = (trading_dates > rebal_date) & (trading_dates < period_end)
            period_dates = trading_dates[period_mask]

            # 日频模式：period_dates 为空，直接计算再平衡日之间的收益
            # ⚠️ 必须用 prior_weights（上一期持有），不能用刚算出的 new_weights：
            # new_weights 是基于「截至 rebal_date 的收盘价」算的，再拿它去解释
            # prev_rebal→rebal_date 这段收益就是前视（2026-11 发现并修复）
            if len(period_dates) == 0 and i > 0:
                prev_rebal = rebalance_dates[i - 1]
                daily_return = 0.0
                for symbol, weight in prior_weights.items():
                    if weight == 0 or symbol not in asset_np:
                        continue
                    curr_price = _last_close(symbol, rebal_date)
                    prev_price = _last_close(symbol, prev_rebal)
                    if curr_price is None or prev_price is None or prev_price <= 0:
                        continue
                    daily_return += weight * (curr_price / prev_price - 1)
                portfolio_value *= (1 + daily_return)
                peak_value = max(peak_value, portfolio_value)
                if portfolio_dd_brake and dd_brake_intraday:
                    current_weights = _apply_dd_brake(current_weights, rebal_date)
                equity_records[-1]["value"] = portfolio_value
                return_records.append({"date": rebal_date, "return": daily_return})

            # 按日计算组合收益
            prev_date = rebal_date
            for date in period_dates:
                # 退市/停价：仅当序列真结束（全量最后一根 bar 早于当日）且
                # 最后价距今超过 delist_stale_days 个交易日 → 清仓进现金代理。
                # 后面还有 bar = 数据洞/仍在交易，不触发（否则 2005-08 缺数会被反复误清仓）
                if delist_stale_days is not None and current_weights:
                    stale_symbols = []
                    for symbol, weight in current_weights.items():
                        if weight <= 0 or symbol == cash_proxy or symbol not in asset_np:
                            continue
                        dates_arr, _ = asset_np[symbol]
                        if len(dates_arr) == 0:
                            stale_symbols.append(symbol)
                            continue
                        if dates_arr[-1] >= np.datetime64(date):
                            continue
                        idx = _last_bar_idx(symbol, date)
                        if idx < 0:
                            stale_symbols.append(symbol)
                            continue
                        last_bar = pd.Timestamp(dates_arr[idx])
                        if last_bar < date:
                            gap = int(((trading_dates > last_bar) & (trading_dates <= date)).sum())
                            if gap > delist_stale_days:
                                stale_symbols.append(symbol)
                    if stale_symbols:
                        new_w = dict(current_weights)
                        for symbol in stale_symbols:
                            w = new_w.get(symbol, 0.0)
                            if w <= 0:
                                continue
                            new_w[symbol] = 0.0
                            new_w[cash_proxy] = new_w.get(cash_proxy, 0.0) + w
                            delist_events.append(
                                {
                                    "date": date,
                                    "symbol": symbol,
                                    "action": "cashout",
                                    "weight": w,
                                }
                            )
                        current_weights = {s: w for s, w in new_w.items() if w > 1e-9}

                daily_return = 0.0
                for symbol, weight in current_weights.items():
                    if weight == 0 or symbol not in asset_np:
                        continue
                    if _last_bar_idx(symbol, date) < 1:
                        continue
                    today_price = _last_close(symbol, date)
                    prev_price = _last_close(symbol, prev_date)
                    if today_price is None or prev_price is None or prev_price <= 0:
                        continue
                    daily_return += weight * (today_price / prev_price - 1)

                portfolio_value *= (1 + daily_return)
                peak_value = max(peak_value, portfolio_value)
                if portfolio_dd_brake and dd_brake_intraday:
                    # 月内紧急刹车：触发即按当日收盘减仓，不等下月再平衡
                    prev_weights = current_weights
                    current_weights = _apply_dd_brake(current_weights, date)
                    if current_weights is not prev_weights:
                        # 紧急调仓也计佣金
                        _symbols = set(list(prev_weights.keys()) + list(current_weights.keys()))
                        _turnover = sum(
                            abs(current_weights.get(s, 0) - prev_weights.get(s, 0))
                            for s in _symbols
                        )
                        portfolio_value *= (1 - _turnover * self.commission_rate)
                equity_records.append({"date": date, "value": portfolio_value})
                return_records.append({"date": date, "return": daily_return})
                prev_date = date

        if not equity_records:
            return self._empty_result(strategy.name)

        # 构建结果
        equity_df = pd.DataFrame(equity_records).set_index("date")
        equity_curve = equity_df["value"]
        daily_returns = pd.DataFrame(return_records).set_index("date")["return"]
        drawdown_curve = calc_drawdown(equity_curve)

        # 计算指标
        metrics = self._calc_metrics(equity_curve, daily_returns)

        return BacktestResult(
            strategy_name=strategy.name,
            equity_curve=equity_curve,
            drawdown_curve=drawdown_curve,
            daily_returns=daily_returns,
            num_rebalances=len(weight_history),
            weight_history=pd.DataFrame(weight_history),
            dd_brake_events=dd_brake_events,
            delist_events=delist_events,
            **metrics,
        )

    def run_comparison(
        self,
        strategies: list,
        all_data: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
        pass_full_data: bool = False,
    ) -> List[BacktestResult]:
        """批量运行多个策略

        如果策略对象有 hedge_monthly_cost 属性，自动启用尾部对冲。
        """
        results = []
        for strategy in strategies:
            hedge_cost = getattr(strategy, "hedge_monthly_cost", None)
            hedge_otm = getattr(strategy, "hedge_otm_threshold", 0.05)
            hedge_lev = getattr(strategy, "hedge_leverage", 15.0)
            hedge_vol = getattr(strategy, "hedge_vol", 0.20)
            use_bs = getattr(strategy, "use_bs_cost", False)
            hedge_notional = getattr(strategy, "hedge_notional", 1.0)
            rebal_freq = getattr(strategy, "rebalance_freq", "M")
            dd_brake = getattr(strategy, "portfolio_dd_brake", False)
            result = self.run(
                strategy, all_data, start_date, end_date,
                hedge_monthly_cost=hedge_cost,
                hedge_otm_threshold=hedge_otm,
                hedge_leverage=hedge_lev,
                hedge_vol=hedge_vol,
                use_bs_cost=use_bs,
                hedge_notional=hedge_notional,
                rebalance_freq=rebal_freq,
                portfolio_dd_brake=dd_brake,
                dd_halve=getattr(strategy, "dd_halve", -0.15),
                dd_flatten=getattr(strategy, "dd_flatten", -0.20),
                dd_restore=getattr(strategy, "dd_restore", None),
                dd_brake_intraday=getattr(strategy, "dd_brake_intraday", False),
                delist_stale_days=getattr(strategy, "delist_stale_days", None),
                pass_full_data=pass_full_data,
            )
            results.append(result)
        return results

    def _get_rebalance_dates(
        self, trading_dates: pd.Series, freq: str = "M"
    ) -> List[pd.Timestamp]:
        """获取再平衡日期

        Args:
            freq: "M"=每月首日, "W"=每周首日, "Q"=每季首日, "D"=每日
        """
        dates = pd.to_datetime(trading_dates)
        df = pd.DataFrame({"date": dates})

        if freq == "D":
            return df["date"].tolist()
        elif freq == "W":
            df["year_week"] = df["date"].dt.to_period("W")
            return df.groupby("year_week")["date"].first().tolist()
        elif freq == "Q":
            df["year_q"] = df["date"].dt.to_period("Q")
            return df.groupby("year_q")["date"].first().tolist()
        else:  # "M"
            df["year_month"] = df["date"].dt.to_period("M")
            return df.groupby("year_month")["date"].first().tolist()

    def _calc_metrics(
        self, equity_curve: pd.Series, daily_returns: pd.Series
    ) -> dict:
        """计算回测指标"""
        trading_days = len(daily_returns)
        if trading_days == 0:
            return {
                "total_return": 0.0,
                "annualized_return": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "volatility": 0.0,
                "win_rate": 0.0,
            }

        # 总收益率
        total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100

        # 年化收益率
        years = trading_days / 252
        if years > 0 and equity_curve.iloc[0] > 0:
            annualized_return = (
                (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / years) - 1
            ) * 100
        else:
            annualized_return = 0.0

        # 最大回撤
        peak = equity_curve.cummax()
        drawdown = (equity_curve - peak) / peak
        max_drawdown = drawdown.min() * 100

        # 年化波动率
        annual_vol = daily_returns.std() * np.sqrt(252) * 100

        # 夏普比率
        if annual_vol > 0:
            sharpe = (annualized_return / 100 - self.risk_free_rate) / (
                annual_vol / 100
            )
        else:
            sharpe = 0.0

        # 月度胜率
        monthly_returns = daily_returns.resample("ME").apply(
            lambda x: (1 + x).prod() - 1
        )
        if len(monthly_returns) > 0:
            win_rate = (monthly_returns > 0).sum() / len(monthly_returns) * 100
        else:
            win_rate = 0.0

        return {
            "total_return": round(total_return, 2),
            "annualized_return": round(annualized_return, 2),
            "max_drawdown": round(max_drawdown, 2),
            "sharpe_ratio": round(sharpe, 2),
            "volatility": round(annual_vol, 2),
            "win_rate": round(win_rate, 1),
        }

    def _empty_result(self, strategy_name: str) -> BacktestResult:
        """返回空结果（数据不足时）"""
        empty_series = pd.Series(dtype=float)
        return BacktestResult(
            strategy_name=strategy_name,
            equity_curve=empty_series,
            drawdown_curve=empty_series,
            daily_returns=empty_series,
            total_return=0.0,
            annualized_return=0.0,
            max_drawdown=0.0,
            sharpe_ratio=0.0,
            volatility=0.0,
            win_rate=0.0,
            num_rebalances=0,
            weight_history=pd.DataFrame(),
        )
