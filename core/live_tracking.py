"""实盘跟踪核心逻辑 — 成交/资金流 → 持仓/现金/权重 → 与模型和调仓单对比

设计原则：
1. **只读**：不写数据库、不动生产策略；所有输入是 CSV，所有输出是报告/快照。
2. **可复现**：快照落 `data/live/snapshots/<date>.json`，净值曲线由快照串起来。
3. **无基线也能用**：只要有 deposit 记录就能算现金与净值；没有历史快照就只报权重偏差和滑点。
4. **费用单列**：fee 计入现金，不摊进成交价，便于单独统计摩擦成本。

CSV 格式（表头必须完全一致，日期 YYYY-MM-DD）：

data/live_trades.csv
    date,account,symbol,side,shares,price,fee,note
    2026-10-21,tiger,CRM,buy,50,285.40,1.2,首月建仓

data/live_flows.csv
    date,account,type,amount,note
    2026-10-01,tiger,deposit,100000,初始入金

account 建议固定两个：`tiger` / `domestic`。
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import date as _date
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRADES = ROOT / "data" / "live_trades.csv"
DEFAULT_FLOWS = ROOT / "data" / "live_flows.csv"
DEFAULT_SNAPSHOT_DIR = ROOT / "data" / "live" / "snapshots"
DEFAULT_TARGET_DIR = ROOT / "data" / "target_weights"

TRADE_HEADER = ["date", "account", "symbol", "side", "shares", "price", "fee", "note"]
FLOW_HEADER = ["date", "account", "type", "amount", "note"]

CASH_PROXY = "SHY"


# ---------------------------------------------------------------- 数据结构


@dataclass
class Trade:
    date: _date
    account: str
    symbol: str
    side: str            # buy / sell
    shares: float
    price: float
    fee: float = 0.0
    note: str = ""

    @property
    def signed_shares(self) -> float:
        return self.shares if self.side == "buy" else -self.shares

    @property
    def gross(self) -> float:
        return self.shares * self.price


@dataclass
class Flow:
    date: _date
    account: str
    type: str            # deposit / withdraw
    amount: float
    note: str = ""

    @property
    def signed_amount(self) -> float:
        return self.amount if self.type == "deposit" else -self.amount


@dataclass
class AccountState:
    account: str
    cash: float = 0.0
    positions: Dict[str, float] = field(default_factory=dict)
    market_value: float = 0.0
    equity: float = 0.0
    missing_prices: List[str] = field(default_factory=list)


# ---------------------------------------------------------------- 解析


def _parse_date(value: str) -> _date:
    return datetime.strptime(str(value).strip()[:10], "%Y-%m-%d").date()


def _rows(path: Path, key_col: str = "date") -> List[dict]:
    """读 CSV，跳过空行和 # 注释；文件不存在返回空。"""
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            first = (row.get(key_col) or "").strip()
            if not first or first.startswith("#"):
                continue
            out.append(row)
    return out


def load_trades(path: Path = DEFAULT_TRADES) -> List[Trade]:
    trades = []
    for row in _rows(path):
        side = (row.get("side") or "").strip().lower()
        if side not in ("buy", "sell"):
            raise ValueError(f"live_trades.csv 里 side 只能是 buy/sell，收到 {side!r}")
        trades.append(
            Trade(
                date=_parse_date(row["date"]),
                account=(row.get("account") or "").strip().lower(),
                symbol=(row.get("symbol") or "").strip().upper(),
                side=side,
                shares=float(row["shares"]),
                price=float(row["price"]),
                fee=float(row.get("fee") or 0.0),
                note=(row.get("note") or "").strip(),
            )
        )
    return sorted(trades, key=lambda t: (t.date, t.account, t.symbol))


def load_flows(path: Path = DEFAULT_FLOWS) -> List[Flow]:
    flows = []
    for row in _rows(path):
        typ = (row.get("type") or "").strip().lower()
        if typ not in ("deposit", "withdraw"):
            raise ValueError(f"live_flows.csv 里 type 只能是 deposit/withdraw，收到 {typ!r}")
        flows.append(
            Flow(
                date=_parse_date(row["date"]),
                account=(row.get("account") or "").strip().lower(),
                type=typ,
                amount=float(row["amount"]),
                note=(row.get("note") or "").strip(),
            )
        )
    return sorted(flows, key=lambda f: f.date)


def ensure_templates(
    trades_path: Path = DEFAULT_TRADES, flows_path: Path = DEFAULT_FLOWS
) -> Tuple[bool, bool]:
    """不存在就建带表头的空文件；返回 (trades_created, flows_created)。"""
    created = []
    for path, header, sample in (
        (trades_path, TRADE_HEADER, ["2026-10-21", "tiger", "CRM", "buy", "50", "285.40", "1.2", "示例-删掉"]),
        (flows_path, FLOW_HEADER, ["2026-10-01", "tiger", "deposit", "100000", "示例-删掉"]),
    ):
        if path.exists():
            created.append(False)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(",".join(header) + "\n#" + ",".join(sample) + "\n", encoding="utf-8")
        created.append(True)
    return created[0], created[1]


# ---------------------------------------------------------------- 价格


class PriceBook:
    """按需加载 close 序列，asof 查询（只用 ≤ 当日的收盘价，不引入未来数据）。"""

    def __init__(self, storage=None):
        self._storage = storage
        self._cache: Dict[str, pd.Series] = {}

    def _series(self, symbol: str) -> Optional[pd.Series]:
        symbol = symbol.upper()
        if symbol not in self._cache:
            if self._storage is None:
                from core.data.storage import DataStorage

                self._storage = DataStorage()
            df = self._storage.load(symbol)
            if df is None or df.empty:
                self._cache[symbol] = pd.Series(dtype=float)
            else:
                s = df.copy()
                s["date"] = pd.to_datetime(s["date"])
                self._cache[symbol] = (
                    s.set_index("date")["close"].astype(float).sort_index()
                )
        s = self._cache[symbol]
        return s if len(s) else None

    def asof(self, symbol: str, when: _date) -> Optional[float]:
        s = self._series(symbol)
        if s is None:
            return None
        ts = pd.Timestamp(when)
        hist = s[s.index <= ts]
        if len(hist) == 0:
            return None
        return float(hist.iloc[-1])

    def close_on(self, symbol: str, when: _date) -> Optional[float]:
        """严格当日收盘（用于滑点：当日停牌/无 bar 返回 None）。"""
        s = self._series(symbol)
        if s is None:
            return None
        ts = pd.Timestamp(when)
        if ts not in s.index:
            return None
        return float(s.loc[ts])

    def last_date(self, symbol: str) -> Optional[_date]:
        s = self._series(symbol)
        if s is None:
            return None
        return s.index[-1].date()


# ---------------------------------------------------------------- 持仓/现金


def positions_at(trades: List[Trade], as_of: Optional[_date] = None) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for t in trades:
        if as_of is not None and t.date > as_of:
            continue
        acc = out.setdefault(t.account, {})
        acc[t.symbol] = acc.get(t.symbol, 0.0) + t.signed_shares
    # 清掉 0 股 + 清掉空账户
    cleaned = {
        a: {s: q for s, q in pos.items() if abs(q) > 1e-9}
        for a, pos in out.items()
    }
    return {a: pos for a, pos in cleaned.items() if pos}


def cash_at(
    trades: List[Trade], flows: List[Flow], as_of: Optional[_date] = None
) -> Dict[str, float]:
    cash: Dict[str, float] = {}
    for f in flows:
        if as_of is not None and f.date > as_of:
            continue
        cash[f.account] = cash.get(f.account, 0.0) + f.signed_amount
    for t in trades:
        if as_of is not None and t.date > as_of:
            continue
        delta = -t.gross - t.fee if t.side == "buy" else t.gross - t.fee
        cash[t.account] = cash.get(t.account, 0.0) + delta
    return cash


def account_states(
    trades: List[Trade],
    flows: List[Flow],
    prices: PriceBook,
    as_of: _date,
) -> Dict[str, AccountState]:
    pos = positions_at(trades, as_of)
    cash = cash_at(trades, flows, as_of)
    accounts = sorted(set(pos) | set(cash))
    out: Dict[str, AccountState] = {}
    for acc in accounts:
        st = AccountState(account=acc, cash=float(cash.get(acc, 0.0)))
        mv = 0.0
        for sym, qty in pos.get(acc, {}).items():
            px = prices.asof(sym, as_of)
            if px is None:
                st.missing_prices.append(sym)
                px = 0.0
            st.positions[sym] = qty
            mv += qty * px
        st.market_value = mv
        st.equity = st.cash + mv
        out[acc] = st
    return out


def weights_from_states(
    states: Dict[str, AccountState], prices: PriceBook, as_of: _date
) -> Dict[str, float]:
    total_equity = sum(s.equity for s in states.values())
    if total_equity <= 0:
        return {}
    mv: Dict[str, float] = {}
    for st in states.values():
        for sym, qty in st.positions.items():
            px = prices.asof(sym, as_of) or 0.0
            mv[sym] = mv.get(sym, 0.0) + qty * px
    return {s: v / total_equity for s, v in mv.items() if abs(v) > 1e-6}


# ---------------------------------------------------------------- 滑点


def slippage_bp(
    trades: List[Trade], prices: PriceBook, tol_days: int = 3
) -> List[dict]:
    """成交价 vs 当日收盘的偏离（bp）。

    买入：成交价高于收盘 = 正滑点（吃亏）；卖出：成交价低于收盘 = 正滑点。
    当日无 bar（停牌/盘中下单早于收盘）时，用 ≤ 交易日的最近收盘兜底，并标记。
    """
    out = []
    for t in trades:
        close = prices.close_on(t.symbol, t.date)
        exact = close is not None
        if close is None:
            close = prices.asof(t.symbol, t.date)
        if close is None or close <= 0:
            continue
        raw = (t.price / close - 1.0) * 1e4
        signed = raw if t.side == "buy" else -raw
        out.append(
            {
                "date": t.date.isoformat(),
                "account": t.account,
                "symbol": t.symbol,
                "side": t.side,
                "price": t.price,
                "close": close,
                "slippage_bp": signed,
                "exact_close": exact,
                "fee": t.fee,
                "notional": t.gross,
            }
        )
    return out


# ---------------------------------------------------------------- 调仓单


def latest_target_dir(as_of: Optional[_date] = None, root: Path = DEFAULT_TARGET_DIR) -> Optional[Path]:
    if not root.exists():
        return None
    dirs = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        try:
            d = _parse_date(p.name)
        except ValueError:
            continue
        if as_of is not None and d > as_of:
            continue
        dirs.append((d, p))
    if not dirs:
        return None
    return sorted(dirs)[-1][1]


def load_target(as_of: Optional[_date] = None, root: Path = DEFAULT_TARGET_DIR) -> Dict[str, float]:
    """读最新调仓单：tiger.json 的 weights + domestic.csv 的权重，合并成总权重。"""
    d = latest_target_dir(as_of, root)
    if d is None:
        return {}
    out: Dict[str, float] = {}
    tj = d / "tiger.json"
    if tj.exists():
        payload = json.loads(tj.read_text(encoding="utf-8"))
        for s, w in (payload.get("weights") or {}).items():
            out[s.upper()] = out.get(s.upper(), 0.0) + float(w)
    dc = d / "domestic.csv"
    if dc.exists():
        for row in _rows(dc, key_col="symbol"):
            sym = (row.get("symbol") or "").strip().upper()
            if not sym or sym.startswith("#"):
                continue
            try:
                w = float(row.get("weight") or 0.0)
            except ValueError:
                continue
            out[sym] = out.get(sym, 0.0) + w
    return out


def drift_to_target(
    live: Dict[str, float], target: Dict[str, float], total_equity: float
) -> List[dict]:
    rows = []
    for sym in sorted(set(live) | set(target)):
        lw = live.get(sym, 0.0)
        tw = target.get(sym, 0.0)
        rows.append(
            {
                "symbol": sym,
                "live_w": lw,
                "target_w": tw,
                "drift": lw - tw,
                "delta_value": (tw - lw) * total_equity,
            }
        )
    return sorted(rows, key=lambda r: -abs(r["drift"]))


# ---------------------------------------------------------------- 快照


def snapshot_payload(
    as_of: _date,
    states: Dict[str, AccountState],
    weights: Dict[str, float],
    prices: PriceBook,
) -> dict:
    return {
        "date": as_of.isoformat(),
        "total_equity": sum(s.equity for s in states.values()),
        "accounts": {
            acc: {
                "cash": st.cash,
                "market_value": st.market_value,
                "equity": st.equity,
                "positions": st.positions,
            }
            for acc, st in states.items()
        },
        "weights": weights,
        "prices": {s: prices.asof(s, as_of) for s in weights},
        "missing_prices": sorted({m for st in states.values() for m in st.missing_prices}),
    }


def write_snapshot(payload: dict, out_dir: Path = DEFAULT_SNAPSHOT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{payload['date']}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_snapshots(out_dir: Path = DEFAULT_SNAPSHOT_DIR) -> List[dict]:
    if not out_dir.exists():
        return []
    out = []
    for p in sorted(out_dir.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return out


def twr_from_snapshots(
    snapshots: List[dict], flows: List[Flow], accounts: Optional[List[str]] = None
) -> Optional[float]:
    """时间加权收益（Modified Dietz 简化版：外部现金流按期末权重 0.5 处理）。

    只统计 accounts 指定账户；不给则全部。样本 < 2 返回 None。
    """
    snaps = sorted(snapshots, key=lambda s: s["date"])
    if len(snaps) < 2:
        return None

    def _eq(snap) -> float:
        if not accounts:
            return float(snap["total_equity"])
        return float(sum(snap["accounts"].get(a, {}).get("equity", 0.0) for a in accounts))

    growth = 1.0
    for prev, cur in zip(snaps, snaps[1:]):
        e0, e1 = _eq(prev), _eq(cur)
        if e0 <= 0:
            continue
        d0, d1 = _parse_date(prev["date"]), _parse_date(cur["date"])
        net_flow = sum(
            f.signed_amount
            for f in flows
            if (not accounts or f.account in accounts) and d0 < f.date <= d1
        )
        growth *= (e1 - net_flow) / e0
    return growth - 1.0
