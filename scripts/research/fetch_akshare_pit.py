"""点时回测补数 · akshare 源（TD 429 时的兜底路径）

⚠️ **不要用 akshare 覆盖已有 Twelve Data 数据的 symbol**（2026-10 事故）：
akshare 是无复权价，且 2005-2008 有整段缺数、退市后还有 0 价尾部。一旦它的全史
upsert 覆盖了 TD 的复权行，同一只票的动量会被拆股假跳变打断（TSLA 2020-08-31
−77.5%），生产回测直接失真。本脚本默认拒绝覆盖有 TD 数据的 symbol；
要覆盖必须显式 `--overwrite`，且覆盖后应立刻用
`scripts/research/repull_twelvedata.py` 重拉。

- stock_us_daily 无复权价，与 Twelve Data 口径一致（SPY 重叠日 ratio≈1.0）
- META 拼接：FB（至 2022-06-08）+ META（2022-06-09 起）。FB 代码 2022-06 后是另一家公司
- 现金代理：FRED DGS3MO 合成 SHY_SYNTH，不覆盖生产 SHY
- 与 backfill_pit_prices 共用 backfill_state.json；只补非 ok 段

用法：
  python3 scripts/research/fetch_akshare_pit.py --dry-run
  python3 scripts/research/fetch_akshare_pit.py
  python3 scripts/research/fetch_akshare_pit.py --only SPY,SHW,META
  python3 scripts/research/fetch_akshare_pit.py --cash
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.data.storage import DataStorage  # noqa: E402
from core.strategy.pit_momentum import load_master  # noqa: E402

STATE_PATH = ROOT / "data" / "research" / "backfill_state.json"
CHUNKS = [
    ("1999-06-01", "2013-06-30"),
    ("2013-07-01", "2026-12-31"),
]
FORCE_SYMBOLS = ["SPY", "QQQ", "SHY"]

# META 历史代码切换
TICKER_STITCH = {
    "META": {"parts": [("FB", None, "2022-06-08"), ("META", "2022-06-09", None)]},
}

FRED_DGS3MO = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id=DGS3MO&cosd=1999-01-01&coed=2026-12-31"
)


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"chunks_done": {}, "missing": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False))


def fetch_akshare(symbol: str) -> pd.DataFrame:
    """无复权日线，date 转 datetime，升序。空表=无数据。"""
    import warnings

    warnings.filterwarnings("ignore")
    import akshare as ak

    df = ak.stock_us_daily(symbol=symbol)
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    for c in ["open", "high", "low", "close", "volume"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["date", "close"])
    return out.sort_values("date").reset_index(drop=True)


def fetch_stitched(symbol: str) -> pd.DataFrame:
    spec = TICKER_STITCH.get(symbol)
    if not spec:
        return fetch_akshare(symbol)
    parts = []
    for src, d0, d1 in spec["parts"]:
        df = fetch_akshare(src)
        if df.empty:
            continue
        if d0:
            df = df[df["date"] >= d0]
        if d1:
            df = df[df["date"] <= d1]
        if not df.empty:
            parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def fetch_cash_synth() -> pd.DataFrame:
    """FRED DGS3MO → 日频现金价指数（base=100）。

    日收益 = 前一日年化收益率 / 365（单利日计），周末无观测则沿用前值。
    """
    df = pd.read_csv(FRED_DGS3MO)
    date_col, val_col = df.columns[0], df.columns[1]
    df = df.rename(columns={date_col: "date", val_col: "yld"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["yld"] = pd.to_numeric(df["yld"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    # 收益率前向填充到日历日，再转交易日（有观测的日子）
    df["yld"] = df["yld"].ffill()
    px = 100.0
    rows = []
    for r in df.itertuples():
        y = 0.0 if pd.isna(r.yld) else float(r.yld)
        px *= 1.0 + y / 100.0 / 365.0
        rows.append({"date": r.date, "open": px, "high": px, "low": px, "close": px, "volume": 0.0})
    return pd.DataFrame(rows)


def source_counts(symbol: str) -> dict:
    """库里该 symbol 各来源的行数。"""
    import sqlite3

    from core.data.storage import DB_PATH

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT source, COUNT(*) FROM price_daily WHERE symbol = ? GROUP BY source",
            (symbol,),
        ).fetchall()
    return {r[0]: r[1] for r in rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--cash", action="store_true", help="只补 SHY_SYNTH")
    ap.add_argument("--sleep", type=float, default=0.15, help="两次 akshare 之间秒数")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="允许 akshare 覆盖已存在 Twelve Data 数据的 symbol（危险，默认拒绝）",
    )
    args = ap.parse_args()

    storage = DataStorage()
    state = load_state()
    done = state.setdefault("chunks_done", {})

    if args.cash or not args.only:
        print("== cash proxy SHY_SYNTH (DGS3MO) ==", flush=True)
        if args.dry_run:
            print("  [dry-run] skip fetch")
        else:
            cash = fetch_cash_synth()
            print(f"  synth rows={len(cash)} {cash['date'].iloc[0].date()}..{cash['date'].iloc[-1].date()}", flush=True)
            storage.save(cash, "SHY_SYNTH", source="fred_dgs3mo")
            print("  saved SHY_SYNTH", flush=True)

    if args.cash:
        return 0

    master = load_master()
    if args.only:
        symbols = [s.strip().upper() for s in args.only.split(",") if s.strip()]
    else:
        symbols = sorted(set(FORCE_SYMBOLS) | set(master))

    # 只处理仍有非 ok 段的 symbol
    pending = []
    for s in symbols:
        for c0, c1 in CHUNKS:
            key = f"{s}|{c0}|{c1}"
            if not str(done.get(key, "")).startswith("ok"):
                pending.append((s, c0, c1, key))
    print(f"pending_chunks={len(pending)} symbols≈{len({p[0] for p in pending})}", flush=True)

    if args.dry_run:
        for s, c0, c1, key in pending[:20]:
            print(f"  would fetch {key} (state={done.get(key)!r})")
        return 0

    # 按 symbol 聚合，一次拉全史再切段（akshare 无日期参数）
    by_sym: dict = {}
    for s, c0, c1, key in pending:
        by_sym.setdefault(s, []).append((c0, c1, key))

    for i, (s, chunks) in enumerate(by_sym.items(), 1):
        print(f"[{i}/{len(by_sym)}] {s}", flush=True)
        if not args.overwrite:
            counts = source_counts(s)
            n_td = counts.get("twelvedata", 0)
            if n_td > 0:
                print(
                    f"  SKIP 已有 {n_td} 行 twelvedata，拒绝 akshare 覆盖"
                    f"（混源会打断拆股复权；真要用加 --overwrite）",
                    flush=True,
                )
                continue
        try:
            df = fetch_stitched(s) if s in TICKER_STITCH else fetch_akshare(s)
        except Exception as e:
            print(f"  FETCH ERR {type(e).__name__} {e}", flush=True)
            for c0, c1, key in chunks:
                done[key] = "error"
            save_state(state)
            time.sleep(args.sleep)
            continue

        if df.empty:
            print(f"  EMPTY {s}", flush=True)
            for c0, c1, key in chunks:
                done[key] = "empty"
            state.setdefault("missing", {})[s] = "all"
            save_state(state)
            time.sleep(args.sleep)
            continue

        state.setdefault("missing", {}).pop(s, None)
        for c0, c1, key in chunks:
            end = c1
            seg = df[(df["date"] >= c0) & (df["date"] <= end)]
            if seg.empty:
                # 该段无数据（如 IPO 晚于 2013）→ empty，但不判 symbol 全死
                done[key] = "empty"
                print(f"  empty {key}", flush=True)
                continue
            storage.save(seg, s, source="akshare")
            done[key] = f"ok:akshare:{len(seg)}"
            print(
                f"  saved {len(seg)} {seg['date'].iloc[0].date()}..{seg['date'].iloc[-1].date()}",
                flush=True,
            )
        save_state(state)
        time.sleep(args.sleep)

    save_state(state)
    n_ok = sum(1 for v in done.values() if str(v).startswith("ok"))
    print(f"done ok_chunks={n_ok} / {len(done)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
