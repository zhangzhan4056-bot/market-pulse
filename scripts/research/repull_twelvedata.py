"""Twelve Data 复权价重拉（覆盖 akshare 污染数据）

背景：`fetch_akshare_pit.py` 用 akshare 全史 upsert，把 248/612 个 symbol 的
Twelve Data 行覆盖成「未复权 + 2005-2008 洞 + 0 价尾部」的数据，其中 10 只是
生产 55 股。本脚本用 Twelve Data 的 `start_date/end_date` 分段拉**复权**价，
在**同一个事务里 DELETE + INSERT**，确保 akshare 残留行被清掉且不会中途丢数据。

安全设计：
- 默认 dry-run，只有 `--apply` 才写库
- 每只票写 manifest（旧行数/来源/区间 → 新行数/区间）到
  data/research/repull_manifest.jsonl
- 断点续跑：data/research/repull_state.json（`<sym>|done` = ok 就跳过）
- 日志永不打印含 apikey 的 URL；异常信息里把 key 替换成 ***
- 拉不到（退市票）不动库，只记 skipped
- 写库前校验：拆股型跳变必须为 0，否则拒绝写（--force 可跳过）

用法：
    # 预演 10 只生产股（会真的请求，只是不写库；20 次请求 ≈ 2.5 分钟）
    python3 scripts/research/repull_twelvedata.py --production

    # 真正写库
    python3 scripts/research/repull_twelvedata.py --production --apply

    # 基准也要（SPY 补到 1999，才能真正 2000 起回测）
    python3 scripts/research/repull_twelvedata.py --benchmarks --apply

    # 库里所有「纯 akshare」标的（约 248 只，按 8 次/分钟 ≈ 60 分钟）
    python3 scripts/research/repull_twelvedata.py --from-db-akshare --apply

    # 只重试上次失败的
    python3 scripts/research/repull_twelvedata.py --from-db-akshare --apply --retry-failed
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.data.config import get_api_key  # noqa: E402
from core.data.storage import DB_PATH  # noqa: E402

STATE_PATH = ROOT / "data" / "research" / "repull_state.json"
MANIFEST_PATH = ROOT / "data" / "research" / "repull_manifest.jsonl"

BASE_URL = "https://api.twelvedata.com/time_series"
CHUNKS: List[Tuple[str, str]] = [
    ("1999-06-01", "2013-06-30"),
    ("2013-07-01", "2026-12-31"),
]
PRODUCTION_AKSHARE = ["TSLA", "TXN", "UNH", "V", "SBUX", "WMT", "WFC", "XOM", "T", "VZ"]
BENCHMARKS = ["SPY", "QQQ", "SHY"]

COLUMNS = ["date", "open", "high", "low", "close", "volume"]


class Unavailable(RuntimeError):
    """该 symbol 在当前套餐下拿不到（升级套餐 / 代码失效 / 已退市）。"""
SPLIT_RATIOS = (2, 3, 4, 5, 10, 15, 20)


# ---------------------------------------------------------------- 状态/日志


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"chunks": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False))


def _mask(msg: str, key: str) -> str:
    return str(msg).replace(key, "***")


def append_manifest(row: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- DB


def db_symbol_stats(symbol: str) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT COUNT(*), MIN(date), MAX(date) FROM price_daily WHERE symbol = ?",
            (symbol,),
        ).fetchone()
        sources = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT source FROM price_daily WHERE symbol = ?", (symbol,)
            ).fetchall()
        ]
    return {
        "rows": row[0] or 0,
        "min_date": row[1],
        "max_date": row[2],
        "sources": sorted(s for s in sources if s),
    }


def db_akshare_symbols() -> List[str]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT symbol FROM price_daily
            GROUP BY symbol
            HAVING SUM(CASE WHEN source = 'akshare' THEN 1 ELSE 0 END) = COUNT(*)
            ORDER BY symbol
            """
        ).fetchall()
    return [r[0] for r in rows]


def replace_symbol(df: pd.DataFrame, symbol: str, source: str = "twelvedata") -> Tuple[int, int]:
    """同一事务内 DELETE + INSERT，失败自动回滚。返回 (删除行数, 插入行数)。"""
    rec = df.copy()
    rec["date"] = pd.to_datetime(rec["date"]).dt.strftime("%Y-%m-%d")
    now = pd.Timestamp.now().isoformat(timespec="seconds")
    rows = [
        (
            symbol,
            r.date,
            float(r.open) if pd.notna(r.open) else None,
            float(r.high) if pd.notna(r.high) else None,
            float(r.low) if pd.notna(r.low) else None,
            float(r.close),
            float(r.volume) if pd.notna(r.volume) else 0.0,
            source,
            now,
        )
        for r in rec.itertuples()
    ]
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("DELETE FROM price_daily WHERE symbol = ?", (symbol,))
        deleted = cur.rowcount
        conn.executemany(
            """
            INSERT INTO price_daily
                (symbol, date, open, high, low, close, volume, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return deleted, len(rows)


# ---------------------------------------------------------------- 抓取


def fetch_chunk(symbol: str, start: str, end: str, key: str, timeout: int = 30) -> pd.DataFrame:
    params = {
        "symbol": symbol,
        "interval": "1day",
        "start_date": start,
        "end_date": end,
        "outputsize": 5000,
        "order": "ASC",
        "apikey": key,
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(_mask(f"请求异常 {type(e).__name__}", key)) from None

    try:
        payload = resp.json()
    except ValueError:
        raise RuntimeError(f"非 JSON 响应 HTTP {resp.status_code}") from None

    if not isinstance(payload, dict) or payload.get("status") == "error":
        msg = str(payload.get("message") if isinstance(payload, dict) else payload)
        # 上市晚于查询窗口：不是错误，属于「这段没数据」
        if "No data is available on the specified dates" in msg:
            return pd.DataFrame(columns=COLUMNS)
        # 套餐限制 / 代码失效：重试也没用，直接标记不可用
        if "available starting with" in msg or "parameter is missing or invalid" in msg:
            raise Unavailable(_mask(f"HTTP {resp.status_code}: {msg}", key))
        raise RuntimeError(_mask(f"API error HTTP {resp.status_code}: {msg}", key))

    values = payload.get("values") or []
    if not values:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.DataFrame(values)
    # Twelve Data 的日线字段叫 datetime（不是 date）
    if "datetime" in df.columns and "date" not in df.columns:
        df = df.rename(columns={"datetime": "date"})
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df.get("volume"), errors="coerce").fillna(0.0)
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    return df[COLUMNS].sort_values("date").drop_duplicates("date").reset_index(drop=True)


def fetch_symbol(
    symbol: str, key: str, sleep_sec: float
) -> Tuple[Optional[pd.DataFrame], List[str], bool]:
    """返回 (合并数据, 说明, 是否所有 chunk 都成功)。

    `ok_all=False` 时调用方**必须拒绝写库**：否则会先 DELETE 再写半截数据，
    把 2013 年后的好数据删掉（SHY 那次 429 就是这个坑）。
    """
    parts: List[pd.DataFrame] = []
    notes: List[str] = []
    ok_all = True
    unavailable = False
    for c0, c1 in CHUNKS:
        try:
            df = fetch_chunk(symbol, c0, c1, key)
        except Unavailable as e:
            notes.append(f"{c0}~{c1} UNPRICED(套餐/代码无效) {e}")
            ok_all = False
            unavailable = True
            break  # 第二段也不用试了，省一次请求
        except RuntimeError as e:
            notes.append(f"{c0}~{c1} ERROR {e}")
            ok_all = False
            time.sleep(sleep_sec)
            continue
        if df.empty:
            notes.append(f"{c0}~{c1} empty")
        else:
            notes.append(f"{c0}~{c1} ok:{len(df)}")
            parts.append(df)
        time.sleep(sleep_sec)
    if not parts:
        return None, notes, ok_all, unavailable
    out = pd.concat(parts, ignore_index=True).sort_values("date")
    return out.drop_duplicates("date").reset_index(drop=True), notes, ok_all, unavailable


# ---------------------------------------------------------------- 校验


def split_like_jumps(df: pd.DataFrame, tol: float = 0.03) -> List[Tuple[str, float]]:
    """未复权拆股的典型痕迹：单日回报精确等于 -(1-1/k)，k=2,3,4,5,10,15,20。"""
    if df is None or len(df) < 2:
        return []
    close = df["close"].to_numpy(float)
    dates = pd.to_datetime(df["date"]).to_numpy()
    ret = close[1:] / close[:-1] - 1
    out: List[Tuple[str, float]] = []
    for i, r in enumerate(ret, start=1):
        gap = (dates[i] - dates[i - 1]) / pd.Timedelta(days=1)
        if gap > 10:  # 跨数据洞的跳变不是拆股
            continue
        for k in SPLIT_RATIOS:
            if abs(r + (1 - 1.0 / k)) < tol:
                out.append((str(pd.Timestamp(dates[i]).date()), float(r)))
                break
    return out


# ---------------------------------------------------------------- 主流程


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="", help="逗号分隔")
    ap.add_argument("--production", action="store_true", help="10 只被 akshare 覆盖的生产股")
    ap.add_argument("--benchmarks", action="store_true", help="SPY/QQQ/SHY")
    ap.add_argument("--from-db-akshare", action="store_true", help="库里所有纯 akshare symbol")
    ap.add_argument("--only-master", action="store_true", help="只保留 PIT 母池/生产池里的（跳过 A 股指数等）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--apply", action="store_true", help="真正写库（默认只预演）")
    ap.add_argument("--retry-failed", action="store_true", help="不跳过已完成的 symbol")
    ap.add_argument("--force", action="store_true", help="即使还有拆股型跳变也写库")
    ap.add_argument("--sleep", type=float, default=8.5, help="请求间隔秒（免费计划 8 次/分钟，留余量）")
    args = ap.parse_args()

    key = get_api_key()

    symbols: List[str] = []
    if args.symbols:
        symbols += [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.production:
        symbols += PRODUCTION_AKSHARE
    if args.benchmarks:
        symbols += BENCHMARKS
    if args.from_db_akshare:
        symbols += db_akshare_symbols()
    symbols = sorted(dict.fromkeys(symbols))
    if args.only_master:
        from core.data.config import US_STOCK_UNIVERSE
        from core.strategy.pit_momentum import load_master

        allowed = set(load_master()) | set(US_STOCK_UNIVERSE) | set(BENCHMARKS)
        before = len(symbols)
        symbols = [s for s in symbols if s in allowed]
        print(f"--only-master: {before} → {len(symbols)} 只")
    if args.limit:
        symbols = symbols[: args.limit]
    if not symbols:
        print("没有指定标的。用 --production / --benchmarks / --symbols / --from-db-akshare")
        return 2

    state = load_state()
    done_map: Dict[str, str] = state.setdefault("chunks", {})
    mode = "APPLY" if args.apply else "PREVIEW"
    est_req = len(symbols) * len(CHUNKS)
    print(
        f"[{mode}] 目标 {len(symbols)} 只 / 约 {est_req} 次请求"
        f"（{args.sleep}s 间隔 ≈ {est_req * args.sleep / 60:.0f} 分钟）",
        flush=True,
    )

    replaced = cached = skipped = failed = refused = 0
    for i, sym in enumerate(symbols, 1):
        done_key = f"{sym}|done"
        if str(done_map.get(done_key, "")).startswith(("ok", "unavailable")) and not args.retry_failed:
            cached += 1
            print(f"[{i}/{len(symbols)}] {sym:6s} 已完成过，跳过（--retry-failed 可重拉）", flush=True)
            continue

        before = db_symbol_stats(sym)
        print(
            f"[{i}/{len(symbols)}] {sym:6s} 旧:{before['rows']:5d} 行 "
            f"{before['min_date']}~{before['max_date']} src={','.join(before['sources']) or '-'}",
            flush=True,
        )
        df, notes, ok_all, unavailable = fetch_symbol(sym, key, args.sleep)
        for n in notes:
            print(f"    {n}", flush=True)

        if df is None or df.empty:
            if unavailable:
                print("    SKIP 套餐/代码限制，拿不到；保留现有数据", flush=True)
                done_map[f"{sym}|done"] = "unavailable"
                skipped += 1
                save_state(state)
                continue
            had_error = any("ERROR" in n for n in notes)
            if had_error:
                print("    FAIL 请求失败（重跑会重试）", flush=True)
                done_map.pop(f"{sym}|done", None)
                failed += 1
            else:
                print("    SKIP 该标的无数据（退市票），库不动", flush=True)
                done_map[f"{sym}|done"] = "empty"
                skipped += 1
            save_state(state)
            continue

        jumps = split_like_jumps(df)
        print(
            f"    新:{len(df):5d} 行 {df['date'].min().date()}~{df['date'].max().date()}"
            f"  拆股型跳变:{len(jumps)}",
            flush=True,
        )
        if jumps:
            print(f"    ⚠️ 仍有跳变（可能不是拆股，需人工看）: {jumps[:5]}", flush=True)

        if not ok_all:
            print("    ❌ 有 chunk 失败，拒绝写库（避免删掉另一半好数据）；重跑会重试", flush=True)
            failed += 1
            save_state(state)
            continue

        if not args.apply:
            print("    预览：未写库", flush=True)
            continue

        if jumps and not args.force:
            print("    拒绝写库：仍有拆股型跳变（--force 可强制）", flush=True)
            done_map[f"{sym}|done"] = "refused"
            refused += 1
            save_state(state)
            continue

        deleted, inserted = replace_symbol(df, sym, "twelvedata")
        after = db_symbol_stats(sym)
        append_manifest(
            {
                "symbol": sym,
                "replaced_at": pd.Timestamp.now().isoformat(timespec="seconds"),
                "before": before,
                "after": after,
                "deleted_rows": deleted,
                "inserted_rows": inserted,
                "split_like_jumps": len(jumps),
            }
        )
        done_map[f"{sym}|done"] = f"ok:{inserted}"
        save_state(state)
        print(f"    ✅ 替换 {deleted} → {inserted} 行（source=twelvedata）", flush=True)
        replaced += 1

    print(
        f"\n完成：替换 {replaced} / 跳过已完成 {cached} / 无数据 {skipped} / "
        f"拒绝 {refused} / 失败 {failed}（{mode}）",
        flush=True,
    )
    if not args.apply:
        print("预演未写库；确认无误后加 --apply", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
