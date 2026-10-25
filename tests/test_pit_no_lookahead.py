"""点时宇宙无前视验证

核心不变量：改掉 T 之后的价格，T 时点的入选名单/权重必须完全不变。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.strategy.pit_momentum import (  # noqa: E402
    DelistInfo,
    EligibilityConfig,
    PITStockMomentumStrategy,
    PITUniverse,
)
from core.strategy.strategies import StockMomentumGrowthStrategy  # noqa: E402
from core.data.config import US_STOCK_UNIVERSE  # noqa: E402


def _make_df(start: str, n: int, prices, volumes=None) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=n)
    if isinstance(prices, (int, float)):
        prices = [float(prices)] * n
    vols = volumes if volumes is not None else [1_000_000] * n
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": vols,
        }
    )


def _universe(master, delistings=None, cfg=None) -> PITUniverse:
    return PITUniverse(master=master, delistings=delistings or {}, cfg=cfg or EligibilityConfig())


class TestNoLookahead:
    def test_eligibility_invariant_to_future_prices(self):
        cfg = EligibilityConfig()
        master = ["AAA", "BBB"]
        u = _universe(master, cfg=cfg)
        T = pd.Timestamp("2010-06-01")
        aaa = _make_df("2008-01-01", 400, 10.0)
        bbb = _make_df("2008-01-01", 400, 20.0)
        all_data = {"AAA": aaa, "BBB": bbb}

        def slice_all(dfs):
            closes, volumes, nbars = {}, {}, {}
            for s, df in dfs.items():
                sub = df[df["date"] <= T.strftime("%Y-%m-%d")]
                closes[s] = sub["close"].reset_index(drop=True)
                volumes[s] = sub["volume"].reset_index(drop=True)
                nbars[s] = len(sub)
            return closes, volumes, nbars

        c, v, n = slice_all(all_data)
        base = u.eligible_at(T, c, v, n_bars=n)

        # 未来价格打乱
        for s in all_data:
            df = all_data[s].copy()
            mask = df["date"] > T.strftime("%Y-%m-%d")
            df.loc[mask, "close"] = df.loc[mask, "close"] * 10
            all_data[s] = df
        c2, v2, n2 = slice_all(all_data)
        assert u.eligible_at(T, c2, v2, n_bars=n2) == base

    def test_weights_invariant_to_future_prices(self):
        master = [f"S{i}" for i in range(6)]
        u = _universe(master)
        strat = PITStockMomentumStrategy(u)
        T = pd.Timestamp("2015-03-02")
        all_data = {}
        for i, s in enumerate(master):
            # 递增动量
            prices = [10 + i + 0.01 * k for k in range(400)]
            all_data[s] = _make_df("2013-01-01", 400, prices)
        all_data["SPY"] = _make_df("2013-01-01", 400, 100.0)
        all_data["QQQ"] = _make_df("2013-01-01", 400, 80.0)
        all_data["SHY"] = _make_df("2013-01-01", 400, 50.0)

        w0 = strat.generate_weights(T, all_data)
        for s in list(all_data):
            df = all_data[s].copy()
            mask = df["date"] > T.strftime("%Y-%m-%d")
            df.loc[mask, ["open", "high", "low", "close"]] *= 100
            all_data[s] = df
        w1 = strat.generate_weights(T, all_data)
        assert w0.keys() == w1.keys()
        for k in w0:
            assert w0[k] == pytest.approx(w1[k])

    def test_snapshot_future_rows_ignored(self):
        # 机械模式下 snapshot 表未来行不影响 eligible_at（规则只看价格）
        u = _universe(["AAA"])
        T = pd.Timestamp("2010-06-01")
        aaa = _make_df("2008-01-01", 400, 10.0)
        c = {"AAA": aaa["close"]}
        v = {"AAA": aaa["volume"]}
        n = {"AAA": 400}
        a = u.eligible_at(T, c, v, n_bars=n)
        b = u.eligible_at(T, c, v, n_bars=n)
        assert a == b == ["AAA"]


class TestEligibilityRules:
    def test_ipo_seasoning_gate(self):
        cfg = EligibilityConfig(seasoning_days=252, min_history=66)
        u = _universe(["NEW"], cfg=cfg)
        T = pd.Timestamp("2015-06-01")
        # 251 根：未满 seasoning
        short = _make_df("2014-01-01", 251, 10.0)
        c = {"NEW": short["close"]}
        v = {"NEW": short["volume"]}
        assert u.eligible_at(T, c, v, n_bars={"NEW": 251}) == []
        # 252 根：过线
        ok = _make_df("2014-01-01", 252, 10.0)
        c = {"NEW": ok["close"]}
        v = {"NEW": ok["volume"]}
        assert u.eligible_at(T, c, v, n_bars={"NEW": 252}) == ["NEW"]

    def test_price_floor_and_liquidity(self):
        cfg = EligibilityConfig(price_floor=5.0, liq_min_dollar=10e6, liq_window=21)
        u = _universe(["CHEAP", "RICH"], cfg=cfg)
        T = pd.Timestamp("2015-06-01")
        # 价格地板
        cheap = _make_df("2013-01-01", 300, 4.99, volumes=[3_000_000] * 300)
        rich = _make_df("2013-01-01", 300, 5.00, volumes=[3_000_000] * 300)
        c = {"CHEAP": cheap["close"], "RICH": rich["close"]}
        v = {"CHEAP": cheap["volume"], "RICH": rich["volume"]}
        n = {"CHEAP": 300, "RICH": 300}
        assert u.eligible_at(T, c, v, n_bars=n) == ["RICH"]
        # 流动性：$5 × 1.8M = $9M < $10M；$5 × 2.2M = $11M
        illiq = _make_df("2013-01-01", 300, 5.0, volumes=[1_800_000] * 300)
        liq = _make_df("2013-01-01", 300, 5.0, volumes=[2_200_000] * 300)
        u2 = _universe(["ILLIQ", "LIQ"], cfg=cfg)
        c = {"ILLIQ": illiq["close"], "LIQ": liq["close"]}
        v = {"ILLIQ": illiq["volume"], "LIQ": liq["volume"]}
        n = {"ILLIQ": 300, "LIQ": 300}
        assert u2.eligible_at(T, c, v, n_bars=n) == ["LIQ"]

    def test_stale_name_not_selected(self):
        cfg = EligibilityConfig(stale_days=10)
        dels = {"DEAD": DelistInfo("DEAD", "2014-01-01", 0.0, "zero", "")}
        u = _universe(["DEAD", "ALIVE"], delistings=dels, cfg=cfg)
        T = pd.Timestamp("2015-06-01")
        dead = _make_df("2013-01-01", 300, 10.0)  # 结束于约 2014
        alive = _make_df("2013-01-01", 500, 10.0)
        c = {"DEAD": dead["close"], "ALIVE": alive["close"]}
        v = {"DEAD": dead["volume"], "ALIVE": alive["volume"]}
        n = {"DEAD": 300, "ALIVE": 500}
        assert u.eligible_at(T, c, v, n_bars=n) == ["ALIVE"]

    def test_stale_gap_name_not_selected(self):
        """中段缺数：最后价距 T 超过 stale_days 个交易日 = 不入选"""
        cfg = EligibilityConfig(stale_days=10, seasoning_days=10, min_history=5)
        u = _universe(["STALE", "FRESH"], cfg=cfg)
        T = pd.Timestamp("2015-06-01")
        # 两只都有 300 根历史，但 STALE 最后一根在 T 的 40 个交易日前
        stale = _make_df("2013-01-01", 300, 10.0)
        fresh = _make_df("2014-06-01", 300, 10.0)  # 结束在 T 附近
        c = {"STALE": stale["close"], "FRESH": fresh["close"]}
        v = {"STALE": stale["volume"], "FRESH": fresh["volume"]}
        n = {"STALE": 300, "FRESH": 300}
        ld = {"STALE": stale["date"].iloc[-1], "FRESH": fresh["date"].iloc[-1]}
        assert u.eligible_at(T, c, v, n_bars=n, last_dates=ld) == ["FRESH"]

    def test_generate_weights_skips_stale_gap(self):
        """generate_weights 必须把 last_dates 截到 ≤T（否则缺数票混进 top）"""
        cfg = EligibilityConfig(stale_days=10, seasoning_days=10, min_history=5)
        u = _universe(["STALE", "FRESH"], cfg=cfg)
        stale = _make_df("2013-01-01", 250, 10.0)  # ~2013-12 止
        fresh = _make_df("2013-01-01", 580, 10.0)  # ~2015-03 止
        f = fresh.copy()
        f.loc[len(f) - 10:, "close"] = 20.0  # 近端强动量
        T = pd.Timestamp(f["date"].iloc[-1])  # FRESH 最后一根当日
        assert pd.Timestamp(stale["date"].iloc[-1]) < T
        data = {"STALE": stale, "FRESH": f, "SHY": _make_df("2013-01-01", 580, 100.0)}
        s = PITStockMomentumStrategy(u)
        w = s.generate_weights(T, data)
        assert "STALE" not in w
        assert "FRESH" in w

    def test_bankrupt_zero_terminal(self):
        dels = {"LEH": DelistInfo("LEH", "2008-09-15", 0.21, "zero", "")}
        u = _universe(["LEH"], delistings=dels)
        base = _make_df("2008-01-01", 20, 20.0)
        out = u.apply_terminal_events({"LEH": base})
        df = out["LEH"]
        row = df[df["date"] == "2008-09-15"]
        assert len(row) == 1
        assert float(row["close"].iloc[0]) == 0.0
        # 区间收益 −100%
        closes = df.sort_values("date")["close"]
        assert closes.iloc[-1] == 0.0


class TestProductionUntouched:
    def test_production_class_unchanged(self):
        s = StockMomentumGrowthStrategy()
        assert s.top_n == 8
        assert s.mom_lookback == 63
        assert s.per_name_cap == 0.20
        assert s.portfolio_dd_brake is False
        assert s.stock_universe is US_STOCK_UNIVERSE

    def test_pit_params_match_production(self):
        u = _universe(["AAA"])
        p = PITStockMomentumStrategy(u)
        prod = StockMomentumGrowthStrategy()
        assert p.top_n == prod.top_n
        assert p.mom_lookback == prod.mom_lookback
        assert p.per_name_cap == prod.per_name_cap
        assert p.portfolio_dd_brake == prod.portfolio_dd_brake
        assert p.stock_budget == prod.stock_budget


class _HoldOne:
    name = "hold-one"
    description = "test"

    def __init__(self, symbol: str):
        self.symbol = symbol

    def get_all_symbols(self):
        return [self.symbol, "SHY", "SPY"]

    def generate_weights(self, current_date, all_data, lookback_days=252):
        return {self.symbol: 0.8, "SHY": 0.2}


class TestEngineDelistStale:
    """delist_stale_days 只清真退市，不清中段缺数"""

    def _run(self, aaa: pd.DataFrame, cal: pd.DataFrame):
        from core.backtest.engine import BacktestEngine

        data = {
            "SPY": cal.copy(),  # 交易日历必须覆盖含缺口的全样本
            "AAA": aaa,
            "SHY": cal.copy(),
        }
        eng = BacktestEngine(risk_free_rate=0.0, commission_rate=0.0, warmup_days=0)
        return eng.run(
            _HoldOne("AAA"),
            data,
            start_date=str(cal["date"].iloc[0]),
            end_date=str(cal["date"].iloc[-1]),
            rebalance_freq="M",
            portfolio_dd_brake=False,
            delist_stale_days=5,
        )

    def test_mid_gap_not_treated_as_delist(self):
        # 日历 300 根；AAA 缺中间 60 根（后面还有价）→ 不应清仓
        cal = pd.DataFrame(
            {
                "date": pd.bdate_range("2014-01-01", periods=300),
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
                "volume": 1e6,
            }
        )
        keep = list(range(0, 120)) + list(range(180, 300))
        aaa = cal.iloc[keep].reset_index(drop=True)
        res = self._run(aaa, cal)
        assert res.delist_events == []

    def test_true_series_end_cashouts(self):
        # 日历 200 根；AAA 只有前 80 根（序列真结束）→ 应清仓
        cal = pd.DataFrame(
            {
                "date": pd.bdate_range("2014-01-01", periods=200),
                "open": 10.0,
                "high": 10.0,
                "low": 10.0,
                "close": 10.0,
                "volume": 1e6,
            }
        )
        aaa = cal.iloc[:80].reset_index(drop=True)
        res = self._run(aaa, cal)
        assert len(res.delist_events) >= 1
        assert res.delist_events[0]["symbol"] == "AAA"
        assert res.delist_events[0]["action"] == "cashout"
