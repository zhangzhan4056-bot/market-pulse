"""SQLite 存储层 - 数据持久化"""

import logging
import sqlite3
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

# 数据库路径
# 允许用环境变量指向别的库（云端引导建临时库 / 测试用）
DB_PATH = Path(
    os.environ.get(
        "MARKET_PULSE_DB",
        str(Path(__file__).parent.parent.parent / "data" / "market_pulse.db"),
    )
)

logger = logging.getLogger(__name__)


class DataStorage:
    """SQLite 数据存储"""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH
        self._ensure_db()

    def _ensure_db(self):
        """确保数据库和表存在"""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS price_daily (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume REAL,
                    source TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (symbol, date)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_symbol
                ON price_daily(symbol)
            """)

    def save(self, df: pd.DataFrame, symbol: str, source: str) -> int:
        """保存数据到数据库（upsert）

        Args:
            df: DataFrame，必须包含 date 列
            symbol: 资产 symbol
            source: 数据来源 (twelvedata/akshare)

        Returns:
            int: 写入/更新的行数
        """
        if df.empty:
            return 0

        # 准备数据
        records = df.copy()
        records["symbol"] = symbol
        records["source"] = source
        records["updated_at"] = datetime.now().isoformat()
        records["date"] = records["date"].dt.strftime("%Y-%m-%d")

        # upsert
        with sqlite3.connect(self.db_path) as conn:
            count = 0
            for _, row in records.iterrows():
                conn.execute("""
                    INSERT INTO price_daily (symbol, date, open, high, low, close, volume, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, date) DO UPDATE SET
                        open=excluded.open,
                        high=excluded.high,
                        low=excluded.low,
                        close=excluded.close,
                        volume=excluded.volume,
                        source=excluded.source,
                        updated_at=excluded.updated_at
                """, (
                    row["symbol"],
                    row["date"],
                    row.get("open"),
                    row.get("high"),
                    row.get("low"),
                    row.get("close"),
                    row.get("volume"),
                    row["source"],
                    row["updated_at"],
                ))
                count += 1
            return count

    def _price_columns(self) -> list:
        """price_daily 实际存在的列（本地全量库有 OHLCV，云端精简库可能只有 close/volume）"""
        cached = getattr(self, "_cols_cache", None)
        if cached is not None:
            return cached
        try:
            with sqlite3.connect(self.db_path) as con:
                cols = [r[1] for r in con.execute("PRAGMA table_info(price_daily)")]
        except sqlite3.Error:
            cols = []
        ordered = [c for c in ("date", "open", "high", "low", "close", "volume") if c in cols]
        self._cols_cache = ordered or ["date", "close"]
        return self._cols_cache

    def load(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """从数据库读取数据

        Args:
            symbol: 资产 symbol
            start_date: 开始日期 YYYY-MM-DD
            end_date: 结束日期 YYYY-MM-DD

        Returns:
            DataFrame

        口径（2026-10）：
        - 黑名单 symbol（core.data.config.BLACKLIST_SYMBOLS）直接返回空，避免脏数据进策略
        - 丢弃 close <= 0 的行：akshare 退市后会用 0 价把序列"续"上，导致引擎的
          真退市清仓永远不触发、持仓当天被记 −100%。真退市的 −100% 由
          PITUniverse.apply_terminal_events 在内存里补零 bar，不依赖库里的 0 价
        """
        from core.data.config import BLACKLIST_SYMBOLS

        if symbol.upper() in BLACKLIST_SYMBOLS:
            logger.warning("symbol %s 在黑名单里，返回空数据", symbol)
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        # 云端精简库只有 symbol/date/close/volume，这里按实际列自适应，
        # 避免"本地能跑、云端报 no such column: open"
        select_cols = self._price_columns()
        query = (
            f"SELECT {', '.join(select_cols)} FROM price_daily WHERE symbol = ? AND close > 0"
        )
        params: list = [symbol]

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date"

        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)

        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])

        return df

    def get_last_date(self, symbol: str) -> Optional[str]:
        """获取 symbol 的最新日期

        Returns:
            str: YYYY-MM-DD 格式，如果没有数据返回 None
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT MAX(date) FROM price_daily WHERE symbol = ?",
                (symbol,),
            )
            result = cursor.fetchone()
            return result[0] if result and result[0] else None

    def get_earliest_dates(self, symbols: list) -> Dict[str, Optional[str]]:
        """批量获取多个 symbol 的最早日期

        Returns:
            dict: {symbol: "YYYY-MM-DD" or None}
        """
        if not symbols:
            return {}
        placeholders = ",".join("?" for _ in symbols)
        query = f"""
            SELECT symbol, MIN(date) as earliest
            FROM price_daily
            WHERE symbol IN ({placeholders})
            GROUP BY symbol
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, symbols)
            rows = cursor.fetchall()
            result = {row[0]: row[1] for row in rows}
        # 没有数据的 symbol 返回 None
        return {s: result.get(s) for s in symbols}

    def get_stats(self) -> pd.DataFrame:
        """获取数据库统计信息"""
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query("""
                SELECT
                    symbol,
                    source,
                    COUNT(*) as rows,
                    MIN(date) as first_date,
                    MAX(date) as last_date
                FROM price_daily
                GROUP BY symbol, source
                ORDER BY symbol
            """, conn)
        return df
