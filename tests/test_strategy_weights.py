"""策略权重单测：择时/波动目标/凯利 的核心逻辑

这些是生产策略的"宪法"，任何改动都必须先过这些断言。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.strategy.strategies import (
    DualMomentumKellyStrategy,
    QQQTimingStrategy,
    VolTargetQQQStrategy,
)


def _frame(closes: list[float], start="2015-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"date": dates, "close": closes})


def _ramp(start: float, end: float, n: int = 300) -> list[float]:
    return list(np.linspace(start, end, n))


# ---------------------------------------------------------------- QQQ+择时


def test_timing_risk_on_goes_qqq():
    data = {"SPY": _frame(_ramp(100, 150)), "QQQ": _frame(_ramp(100, 150)), "SHY": _frame([100.0] * 300)}
    w = QQQTimingStrategy().generate_weights(pd.Timestamp("2016-03-01"), data)
    assert w == {"QQQ": 1.0}


def test_timing_risk_off_goes_shy():
    data = {"SPY": _frame(_ramp(150, 100)), "QQQ": _frame(_ramp(150, 100)), "SHY": _frame([100.0] * 300)}
    w = QQQTimingStrategy().generate_weights(pd.Timestamp("2016-03-01"), data)
    assert w == {"SHY": 1.0}


def test_timing_short_history_defaults_to_qqq():
    data = {"SPY": _frame(_ramp(100, 110, 50)), "QQQ": _frame(_ramp(100, 110, 50)), "SHY": _frame([100.0] * 50)}
    w = QQQTimingStrategy().generate_weights(pd.Timestamp("2015-03-01"), data)
    assert w == {"QQQ": 1.0}


# ---------------------------------------------------------------- 波动率目标


def _vol_target_data(vol: float, n: int = 400) -> dict:
    rng = np.random.default_rng(0)
    rets = rng.normal(0, vol / np.sqrt(252), n)
    qqq = 100 * np.cumprod(1 + rets)
    return {
        "SPY": _frame(_ramp(100, 160, n)),
        "QQQ": _frame(list(qqq)),
        "SHY": _frame([100.0] * n),
    }


def test_vol_target_scales_down_in_high_vol():
    strat = VolTargetQQQStrategy()
    strat.use_timing = False
    high = strat.generate_weights(pd.Timestamp("2016-06-01"), _vol_target_data(0.60))
    low = strat.generate_weights(pd.Timestamp("2016-06-01"), _vol_target_data(0.10))
    assert high["QQQ"] < low["QQQ"]
    assert low["QQQ"] == pytest.approx(1.0)
    assert high["QQQ"] + high["SHY"] == pytest.approx(1.0)


def test_vol_target_respects_timing():
    strat = VolTargetQQQStrategy()
    data = _vol_target_data(0.15)
    data["SPY"] = _frame(_ramp(200, 100, 400))  # 12M 负
    assert strat.generate_weights(pd.Timestamp("2016-06-01"), data) == {"SHY": 1.0}


def test_vol_target_weights_sum_to_one():
    strat = VolTargetQQQStrategy()
    w = strat.generate_weights(pd.Timestamp("2016-06-01"), _vol_target_data(0.25))
    assert sum(w.values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in w.values())


# ---------------------------------------------------------------- 凯利


def test_kelly_respects_cap_and_budget():
    n = 300
    data = {}
    for i, sym in enumerate(["QQQ", "SPY", "TLT", "GLD", "EEM", "IWM"]):
        data[sym] = _frame(_ramp(100, 100 + 20 * (i + 1), n))
    strat = DualMomentumKellyStrategy()
    w = strat.generate_weights(pd.Timestamp("2016-03-01"), data)
    assert all(v <= strat.max_weight + 1e-9 for v in w.values())
    assert sum(w.values()) <= 1.0 + 1e-9
    assert all(v > 0 for v in w.values())


def test_kelly_empty_when_all_negative():
    data = {sym: _frame(_ramp(200, 100)) for sym in ["QQQ", "SPY", "TLT"]}
    strat = DualMomentumKellyStrategy()
    assert strat.generate_weights(pd.Timestamp("2016-03-01"), data) in ({}, {"SHY": 1.0})


# ---------------------------------------------------------------- 期权赔付


def test_option_payoff_is_intrinsic_minus_premium():
    from core.backtest.engine import _calc_option_payoff

    # 跌 10%、5% OTM → put 内在价值 = 5%（占名义本金）；权利金由调用方单独扣
    assert _calc_option_payoff(0.10, 0.05, 0.005) == pytest.approx(0.05, abs=1e-6)
    # 跌不到 5% → 不行权，赔付为 0（只亏权利金）
    assert _calc_option_payoff(0.02, 0.05, 0.005) == pytest.approx(0.0, abs=1e-9)
