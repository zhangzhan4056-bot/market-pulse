"""点时回测补数：1999-06 → 今，母池 ∪ {SPY,QQQ,SHY}

直接调 TwelveDataFetcher，绕开 us_stocks_need_refresh（它拒绝向前扩历史）。
分段 <5000 根；断点续跑 data/research/backfill_state.json；
Twelve Data 失败时试 Yahoo / Stooq。

状态语义（2026-10 修正）：
  ok:*        已入库，续跑跳过
  empty       三源都返回「无数据」（真死票/IPO 前）
  error       网络/限流/超时，可重试，绝不写进 missing
  missing     仅当两段都 empty 才标 all；error 不判死

用法：
  python3 scripts/research/backfill_pit_prices.py --dry-run
  python3 scripts/research/backfill_pit_prices.py
  python3 scripts/research/backfill_pit_prices.py --only SPY,SHY
  python3 scripts/research/backfill_pit_prices.py --retry-failed   # 重试 empty/error
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.data.config import get_api_key  # noqa: E402
from core.data.storage import DataStorage  # noqa: E402
from core.data.twelvedata import TwelveDataFetcher  # noqa: E402
from core.strategy.pit_momentum import load_master  # noqa: E402

STATE_PATH = ROOT / "data" / "research" / "backfill_state.json"

# 每段 <5000 交易日
CHUNKS = [
    ("1999-06-01", "2013-06-30"),
    ("2013-07-01", "2026-12-31"),
]

FORCE_SYMBOLS = ["SPY", "QQQ", "SHY"]


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"chunks_done": {}, "missing": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False))


def _normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """storage.save 要求 date 为 datetime（Yahoo/Stooq 返回字符串）。"""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


def fetch_yahoo_daily(symbol: str, start: str, end: str):
    """Yahoo chart API。返回 (df|None, err|None)。"""
    p1 = int(datetime.strptime(start, "%Y-%m-%d").timestamp())
    p2 = int(datetime.strptime(end, "%Y-%m-%d").timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
        f"?period1={p1}&period2={p2}&interval=1d"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            payload = json.load(r)
    except Exception as e:
        return None, f"yahoo:{type(e).__name__}"
    try:
        result = payload["chart"]["result"][0]
        ts = result["timestamp"]
        q = result["indicators"]["quote"][0]
    except (KeyError, IndexError, TypeError):
        return None, "yahoo:no_result"
    rows = []
    for i, t in enumerate(ts or []):
        c = q["close"][i]
        if c is None:
            continue
        rows.append(
            {
                "date": pd.to_datetime(t, unit="s"),
                "open": q["open"][i] or c,
                "high": q["high"][i] or c,
                "low": q["low"][i] or c,
                "close": c,
                "volume": q["volume"][i] or 0,
            }
        )
    if not rows:
        return None, "yahoo:empty"
    return pd.DataFrame(rows), None


def fetch_stooq_daily(symbol: str):
    """Stooq 全历史 CSV。返回 (df|None, err|None)。"""
    url = f"https://stooq.com/q/d/l/?s={urllib.parse.quote(symbol.lower())}.us&i=d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception as e:
        return None, f"stooq:{type(e).__name__}"
    if not text or text.startswith("Warning") or "," not in text:
        return None, "stooq:empty"
    try:
        import io

        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return None, "stooq:parse"
    cols = {c.lower(): c for c in df.columns}
    need = ["date", "open", "high", "low", "close", "volume"]
    if any(k not in cols for k in need):
        return None, "stooq:cols"
    out = df[[cols[k] for k in need]].copy()
    out.columns = need
    return out, None


def fetch_chunk(td: TwelveDataFetcher, symbol: str, c0: str, end: str):
    """返回 (df|None, source, status, detail)。

    status: ok / empty / error
    empty = 三源确认无数据；error = 至少一源网络失败且无一源出数
    """
    errors = []
    df = None
    source = "twelvedata"
    try:
        df = td.get_time_series(symbol, start_date=c0, end_date=end, outputsize=5000)
        if df is not None and not df.empty:
            return _normalize_dates(df), "twelvedata", "ok", ""
        errors.append("twelvedata:empty")
    except Exception as e:
        msg = str(e)
        ak = get_api_key()
        if ak:
            msg = msg.replace(ak, "***")
        errors.append(f"twelvedata:{type(e).__name__}")
        print(f"  twelvedata ERR {msg}", flush=True)

    df, err = fetch_yahoo_daily(symbol, c0, end)
    if df is not None and not df.empty:
        return _normalize_dates(df), "yahoo", "ok", ""
    errors.append(err or "yahoo:empty")

    df, err = fetch_stooq_daily(symbol)
    if df is not None and not df.empty:
        df = df[(df["date"].astype(str) >= c0) & (df["date"].astype(str) <= end)]
        if not df.empty:
            return _normalize_dates(df), "stooq", "ok", ""
    errors.append(err or "stooq:empty")

    # 任一源是网络级失败 → error（可重试）；全是 empty → 真无数据
    if any(e.split(":")[-1] not in ("empty", "no_result") for e in errors):
        return None, "", "error", ";".join(errors)
    return None, "", "empty", ";".join(errors)


def _should_skip(done_val, missing_all: bool, retry_failed: bool) -> bool:
    if not done_val:
        return False
    if str(done_val).startswith("ok"):
        return True
    # empty / error / skipped_missing：默认跳过，--retry-failed 时重来
    if retry_failed:
        return False
    return missing_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--start", default="1999-06-01")
    ap.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个 symbol（调试）")
    ap.add_argument("--only", default="", help="逗号分隔，只补这些 symbol")
    ap.add_argument("--retry-failed", action="store_true", help="重试 empty/error 的段")
    args = ap.parse_args()

    master = load_master()
    if args.only:
        symbols = [s.strip().upper() for s in args.only.split(",") if s.strip()]
    else:
        # SPY/QQQ/SHY 优先（基准+现金代理）
        symbols = sorted(set(FORCE_SYMBOLS) | set(master))
    if args.limit:
        symbols = symbols[: args.limit]

    total_calls = len(symbols) * len(CHUNKS)
    print(f"symbols={len(symbols)} chunks={len(CHUNKS)} calls≈{total_calls}")
    print(f"wall≈{total_calls * 8 / 60:.0f} min @ 8/min")
    if args.dry_run:
        print(f"force={FORCE_SYMBOLS} chunks={CHUNKS}")
        return 0

    get_api_key()  # fail fast
    td = TwelveDataFetcher()
    storage = DataStorage()
    state = load_state()
    done = state.setdefault("chunks_done", {})
    missing = state.setdefault("missing", {})

    # 清掉历史误写进 chunks_done 的 API-key 键
    for bad in [k for k in done if "|" not in k]:
        print(f"[cleanup] drop bad key {bad[:8]}…", flush=True)
        done.pop(bad, None)
    save_state(state)

    for si, symbol in enumerate(symbols):
        # missing=all 只在两段都 empty 后才可信；否则清掉让重试
        if missing.get(symbol) == "all" and not args.retry_failed:
            both_empty = all(
                str(done.get(f"{symbol}|{c0}|{c1}", "")).startswith("empty")
                for c0, c1 in CHUNKS
            )
            if not both_empty:
                print(f"[cleanup] {symbol} missing=all 不成立，撤销", flush=True)
                missing.pop(symbol, None)

        for c0, c1 in CHUNKS:
            chunk_key = f"{symbol}|{c0}|{c1}"
            if _should_skip(done.get(chunk_key), missing.get(symbol) == "all", args.retry_failed):
                continue

            end = min(args.end, c1)
            print(f"[{si+1}/{len(symbols)}] {symbol} {c0}..{end}", flush=True)
            df, source, status, detail = fetch_chunk(td, symbol, c0, end)

            if status == "ok":
                storage.save(df, symbol, source=source)
                done[chunk_key] = f"ok:{source}:{len(df)}"
                print(
                    f"  saved {len(df)} rows source={source} "
                    f"{df['date'].iloc[0].date()}..{df['date'].iloc[-1].date()}",
                    flush=True,
                )
            else:
                done[chunk_key] = status  # empty / error
                print(f"  {status.upper()} {symbol} {detail}", flush=True)

            save_state(state)

            # 段级：两段都 empty 才标 missing=all；error 不判死
            if symbol not in FORCE_SYMBOLS:
                statuses = [
                    str(done.get(f"{symbol}|{a}|{b}", ""))
                    for a, b in CHUNKS
                ]
                if all(s == "empty" for s in statuses):
                    missing[symbol] = "all"
                    print(f"  -> missing=all（两段确认无数据）", flush=True)
                else:
                    missing.pop(symbol, None)

    save_state(state)
    n_ok = sum(1 for v in done.values() if str(v).startswith("ok"))
    n_empty = sum(1 for v in done.values() if v == "empty")
    n_err = sum(1 for v in done.values() if v == "error")
    print(f"done  ok_chunks={n_ok} empty={n_empty} error={n_err} missing_syms={len(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
