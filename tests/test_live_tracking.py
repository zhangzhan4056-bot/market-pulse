"""实盘跟踪核心逻辑测试（纯函数，不碰数据库）"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.live_tracking import (  # noqa: E402
    AccountState,
    Flow,
    PriceBook,
    Trade,
    account_states,
    cash_at,
    drift_to_target,
    ensure_templates,
    load_flows,
    load_target,
    load_trades,
    positions_at,
    slippage_bp,
    twr_from_snapshots,
    weights_from_states,
)


class FakeStorage:
    """{symbol: {date: close}} → 假的 DataStorage"""

    def __init__(self, prices):
        self.prices = prices

    def load(self, symbol, start_date=None, end_date=None):
        if symbol not in self.prices:
            return pd.DataFrame()
        rows = [{"date": d, "close": c} for d, c in sorted(self.prices[symbol].items())]
        return pd.DataFrame(rows)


def _book(prices):
    return PriceBook(storage=FakeStorage(prices))


def _trade(d, acc, sym, side, qty, px, fee=0.0):
    return Trade(date=date.fromisoformat(d), account=acc, symbol=sym, side=side,
                 shares=qty, price=px, fee=fee)


# ---------------------------------------------------------------- 解析


def test_load_trades_skips_comment_and_sorts(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(
        "date,account,symbol,side,shares,price,fee,note\n"
        "#2026-01-01,tiger,XXX,buy,1,1,0,示例\n"
        "2026-02-01,tiger,MSFT,sell,5,300,0.5,\n"
        "2026-01-15,tiger,MSFT,buy,10,280,1.0,建仓\n",
        encoding="utf-8",
    )
    trades = load_trades(p)
    assert [t.date.isoformat() for t in trades] == ["2026-01-15", "2026-02-01"]
    assert trades[0].note == "建仓"
    assert trades[1].side == "sell"


def test_load_trades_rejects_bad_side(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("date,account,symbol,side,shares,price,fee,note\n2026-01-01,tiger,X,hold,1,1,0,\n")
    with pytest.raises(ValueError):
        load_trades(p)


def test_ensure_templates_creates_then_keeps(tmp_path):
    t = tmp_path / "trades.csv"
    f = tmp_path / "flows.csv"
    assert ensure_templates(t, f) == (True, True)
    assert ensure_templates(t, f) == (False, False)
    # 模板里的示例行是 # 注释，解析后应为空
    assert load_trades(t) == []
    assert load_flows(f) == []


# ---------------------------------------------------------------- 持仓/现金


def test_positions_netting_and_zero_cleanup():
    trades = [
        _trade("2026-01-02", "tiger", "MSFT", "buy", 10, 100),
        _trade("2026-01-03", "tiger", "MSFT", "buy", 5, 110),
        _trade("2026-01-04", "tiger", "MSFT", "sell", 15, 120),
        _trade("2026-01-05", "tiger", "CRM", "buy", 3, 200),
    ]
    pos = positions_at(trades)
    assert pos["tiger"] == {"CRM": 3.0}


def test_positions_respect_as_of_cutoff():
    trades = [
        _trade("2026-01-02", "tiger", "MSFT", "buy", 10, 100),
        _trade("2026-02-02", "tiger", "MSFT", "sell", 10, 120),
    ]
    assert positions_at(trades, date(2026, 1, 31))["tiger"] == {"MSFT": 10.0}
    assert positions_at(trades, date(2026, 2, 1))["tiger"] == {"MSFT": 10.0}  # 卖出还没发生
    assert positions_at(trades, date(2026, 2, 2)) == {}                      # 卖光后清空


def test_cash_flow_math():
    flows = [Flow(date(2026, 1, 1), "tiger", "deposit", 10000)]
    trades = [
        _trade("2026-01-02", "tiger", "MSFT", "buy", 10, 100, fee=1.0),   # -1001
        _trade("2026-01-03", "tiger", "MSFT", "sell", 4, 110, fee=0.5),   # +439.5
        _trade("2026-01-04", "tiger", "CRM", "buy", 2, 200),              # -400
    ]
    assert cash_at(trades, flows)["tiger"] == pytest.approx(10000 - 1001 + 439.5 - 400)


def test_account_states_equity_and_missing_price():
    flows = [Flow(date(2026, 1, 1), "tiger", "deposit", 10000)]
    trades = [_trade("2026-01-02", "tiger", "MSFT", "buy", 10, 100, fee=0.0)]
    prices = _book({"MSFT": {"2026-01-02": 100.0, "2026-01-31": 120.0}})
    st = account_states(trades, flows, prices, date(2026, 1, 31))["tiger"]
    assert st.cash == pytest.approx(9000)
    assert st.market_value == pytest.approx(1200)
    assert st.equity == pytest.approx(10200)
    assert st.missing_prices == []


def test_weights_and_missing_symbol():
    st = {
        "tiger": AccountState("tiger", cash=0.0, positions={"MSFT": 10}, market_value=1000, equity=1000),
        "domestic": AccountState("domestic", cash=500.0, positions={}, market_value=0.0, equity=500.0),
    }
    prices = _book({"MSFT": {"2026-01-31": 100.0}})
    w = weights_from_states(st, prices, date(2026, 1, 31))
    assert w["MSFT"] == pytest.approx(1000 / 1500)


# ---------------------------------------------------------------- 滑点


def test_slippage_signs():
    trades = [
        _trade("2026-01-05", "tiger", "MSFT", "buy", 10, 101.0),   # 比收盘贵 → 正滑点
        _trade("2026-01-06", "tiger", "MSFT", "sell", 10, 99.0),   # 比收盘便宜 → 正滑点
        _trade("2026-01-07", "tiger", "MSFT", "buy", 10, 100.0),   # 平价 → 0
    ]
    prices = _book({"MSFT": {"2026-01-05": 100.0, "2026-01-06": 100.0, "2026-01-07": 100.0}})
    slips = slippage_bp(trades, prices)
    assert slips[0]["slippage_bp"] == pytest.approx(100.0)
    assert slips[1]["slippage_bp"] == pytest.approx(100.0)
    assert slips[2]["slippage_bp"] == pytest.approx(0.0)
    assert all(s["exact_close"] for s in slips)


def test_slippage_falls_back_to_last_close():
    trades = [_trade("2026-01-06", "tiger", "MSFT", "buy", 10, 101.0)]  # 01-06 无 bar
    prices = _book({"MSFT": {"2026-01-05": 100.0, "2026-01-07": 102.0}})
    slips = slippage_bp(trades, prices)
    assert slips[0]["exact_close"] is False
    assert slips[0]["close"] == pytest.approx(100.0)  # 只能用 ≤ 当日的 01-05


# ---------------------------------------------------------------- 调仓单/偏差


def test_load_target_merges_tiger_and_domestic(tmp_path):
    d = tmp_path / "2026-10-20"
    d.mkdir()
    (d / "tiger.json").write_text(json.dumps({"weights": {"MSFT": 0.2, "SHY": 0.1}}))
    (d / "domestic.csv").write_text("symbol,name,weight\n000300,沪深300,0.15\n")
    target = load_target(date(2026, 10, 25), tmp_path)
    assert target == pytest.approx({"MSFT": 0.2, "SHY": 0.1, "000300": 0.15})


def test_load_target_ignores_future_dir(tmp_path):
    for name in ("2026-10-20", "2026-11-01"):
        d = tmp_path / name
        d.mkdir()
        (d / "tiger.json").write_text(json.dumps({"weights": {"MSFT": 0.2}}))
    target = load_target(date(2026, 10, 25), tmp_path)
    assert target == {"MSFT": 0.2}


def test_drift_sorted_by_abs_and_delta_value():
    live = {"MSFT": 0.30, "CRM": 0.10}
    target = {"MSFT": 0.20, "CRM": 0.20, "SHY": 0.60}
    rows = drift_to_target(live, target, 1000.0)
    assert rows[0]["symbol"] == "SHY"
    assert rows[0]["delta_value"] == pytest.approx(600.0)
    m = next(r for r in rows if r["symbol"] == "MSFT")
    assert m["drift"] == pytest.approx(0.10)
    assert m["delta_value"] == pytest.approx(-100.0)


# ---------------------------------------------------------------- TWR


def test_twr_single_period_no_flow():
    snaps = [
        {"date": "2026-01-31", "total_equity": 100.0, "accounts": {"tiger": {"equity": 100.0}}},
        {"date": "2026-02-28", "total_equity": 110.0, "accounts": {"tiger": {"equity": 110.0}}},
    ]
    assert twr_from_snapshots(snaps, []) == pytest.approx(0.10)


def test_twr_excludes_external_deposit():
    snaps = [
        {"date": "2026-01-31", "total_equity": 100.0, "accounts": {"tiger": {"equity": 100.0}}},
        {"date": "2026-02-28", "total_equity": 210.0, "accounts": {"tiger": {"equity": 210.0}}},
    ]
    flows = [Flow(date(2026, 2, 10), "tiger", "deposit", 100.0)]
    # 入金 100 不算收益 → 仍应约等于 +10%
    assert twr_from_snapshots(snaps, flows) == pytest.approx(0.10)


def test_twr_needs_two_snapshots():
    assert twr_from_snapshots([{"date": "2026-01-31", "total_equity": 1.0, "accounts": {}}], []) is None
