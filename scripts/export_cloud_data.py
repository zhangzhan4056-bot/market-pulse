"""导出云端用的精简行情数据（parquet）

云端 Streamlit 无法携带 556MB 的 SQLite，所以导出成 ~27MB 的 parquet，
应用启动时按需重建一个精简 DB。

用法：
    python3 scripts/export_cloud_data.py
产出：
    data/cloud/prices.parquet  (symbol, date, close, volume)
    data/cloud/macro.parquet   (indicator, date, value, source)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "market_pulse.db"
OUT = ROOT / "data" / "cloud"


def main() -> int:
    if not DB.exists():
        print(f"找不到 {DB}")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB))

    # 保留 OHLC（云端图表要用 K 线），但砍掉 2003 之前：回测统一从 2006 起，
    # 2003 只是给 252 日 warmup 留余量，再早的行永远用不到
    px = pd.read_sql(
        "SELECT symbol, date, open, high, low, close, volume FROM price_daily "
        "WHERE date >= '2003-01-01'",
        con,
    )
    px["date"] = pd.to_datetime(px["date"])
    px["symbol"] = px["symbol"].astype("category")
    for col in ("open", "high", "low", "close", "volume"):
        px[col] = px[col].astype("float32")
    px = px[px["close"] > 0]
    px.to_parquet(OUT / "prices.parquet", compression="zstd", index=False)

    mc = pd.read_sql("SELECT indicator, date, value, source FROM macro_daily", con)
    mc["date"] = pd.to_datetime(mc["date"])
    mc.to_parquet(OUT / "macro.parquet", compression="zstd", index=False)

    size = sum(f.stat().st_size for f in OUT.glob("*.parquet")) / 1e6
    print(f"导出完成：{len(px):,} 行 / {px.symbol.nunique()} 标的 / {size:.1f} MB → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
