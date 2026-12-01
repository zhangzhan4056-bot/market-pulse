"""云端启动引导：从 parquet 重建精简 SQLite

Streamlit Cloud 的磁盘是临时的，仓库里也不能放 556MB 的 DB。
这里在首次启动时用 data/cloud/*.parquet 重建一个可用的库（约 20-40 秒）。

用法：
    python3 scripts/bootstrap_cloud.py            # 默认写 data/market_pulse.db（不存在时）
    MARKET_PULSE_DB=/tmp/x.db python3 scripts/bootstrap_cloud.py
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT / "data" / "cloud"
DB = Path(os.environ.get("MARKET_PULSE_DB", ROOT / "data" / "market_pulse.db"))


def build(db_path: Path = DB) -> float:
    """从 parquet 建库，返回耗时秒数"""
    t0 = time.time()
    px = pd.read_parquet(CLOUD / "prices.parquet")
    mc = pd.read_parquet(CLOUD / "macro.parquet")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".building")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(str(tmp))
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    # 表结构必须和 core/data/storage.py 完全一致（含 updated_at），
    # 否则后续 storage.save() 会报 "no column named updated_at"
    con.execute(
        "CREATE TABLE price_daily (symbol TEXT NOT NULL, date TEXT NOT NULL, "
        "open REAL, high REAL, low REAL, close REAL, volume REAL, source TEXT, "
        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (symbol, date))"
    )
    px2 = px.copy()
    px2["date"] = px2["date"].dt.strftime("%Y-%m-%d")
    px2["source"] = "cloud"
    px2[["symbol", "date", "open", "high", "low", "close", "volume", "source"]].to_sql(
        "price_daily", con, if_exists="append", index=False, chunksize=200_000
    )
    con.execute(
        "CREATE TABLE macro_daily (indicator TEXT, date TEXT, value REAL, source TEXT, "
        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (indicator, date))"
    )
    mc2 = mc.copy()
    mc2["date"] = mc2["date"].dt.strftime("%Y-%m-%d")
    mc2.to_sql("macro_daily", con, if_exists="append", index=False)
    con.execute("CREATE INDEX idx_price_symbol ON price_daily(symbol)")
    con.commit()
    con.close()
    tmp.replace(db_path)
    return time.time() - t0


def ensure(db_path: Path = DB) -> bool:
    """DB 不存在且 parquet 在 → 建库。返回是否新建。"""
    if db_path.exists() and db_path.stat().st_size > 1_000_000:
        return False
    if not (CLOUD / "prices.parquet").exists():
        return False
    build(db_path)
    return True


if __name__ == "__main__":
    if ensure():
        print(f"已重建 {DB}（{DB.stat().st_size / 1e6:.0f} MB）")
    else:
        print("DB 已存在或缺少 parquet，跳过")
