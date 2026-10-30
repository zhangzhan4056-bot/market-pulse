"""每日采集 ETF 份额（识别"大额资金进出"的基础数据）

为什么必须每天跑：交易所只提供**最新快照**，没有历史查询接口。
今天不采，今天就永远缺了 —— 这是唯一有时间窗口的数据。

数据源：
- 上交所 http://query.sse.com.cn/commonQuery.do  (sqlId=COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L)
- 深交所 https://www.szse.cn/api/report/ShowReport/data (CATALOGID=1105)

表结构（新增，不破坏现有表）：
    etf_shares(date TEXT, code TEXT, name TEXT, shares_wan REAL, exchange TEXT,
               PRIMARY KEY (date, code))

用法：
    python3 scripts/fetch_etf_shares.py          # 采集并入库
    python3 scripts/fetch_etf_shares.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.data.storage import DB_PATH  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
SSE_URL = (
    "http://query.sse.com.cn/commonQuery.do?sqlId=COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L"
    "&isPagination=true&pageHelp.pageSize=3000&pageHelp.pageNo=1&pageHelp.beginPage=1"
    "&pageHelp.cacheSize=1&pageHelp.endPage=1"
)
SZSE_URL = (
    "https://www.szse.cn/api/report/ShowReport/data?SHOWTYPE=JSON&CATALOGID=1105"
    "&TABKEY=tab1&PAGESIZE=100&PAGENO={page}&txtQueryDate={date}"
)


def _get(url: str, referer: str | None = None) -> dict:
    headers = dict(UA)
    if referer:
        headers["Referer"] = referer
    req = urllib.request.Request(url, headers=headers)
    return json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))


def fetch_sse() -> list[dict]:
    data = _get(SSE_URL, referer="http://www.sse.com.cn/")
    out = []
    for r in data["pageHelp"]["data"]:
        try:
            shares = float(str(r["TOT_VOL"]).replace(",", ""))
        except (TypeError, ValueError):
            continue
        out.append({
            "date": r["STAT_DATE"],
            "code": r["SEC_CODE"],
            "name": r["SEC_NAME"],
            "shares_wan": shares,      # 万份
            "exchange": "SSE",
        })
    return out


def fetch_szse(date: str, max_pages: int = 60) -> list[dict]:
    """深交所要翻页（默认每页 20 条、共 1000+ 条）"""
    out = []
    for page in range(1, max_pages + 1):
        try:
            data = _get(SZSE_URL.format(date=date, page=page))
        except Exception:  # noqa: BLE001
            break
        page_rows = []
        for tab in data:
            page_rows += tab.get("data", []) or []
        if not page_rows:
            break
        for r in page_rows:
            if str(r.get("jjlb", "")).strip() != "ETF":
                continue
            m = re.search(r"code=(\d{6})", str(r.get("sys_key", "")))
            if not m:
                continue
            code = m.group(1)
            try:
                shares = float(str(r.get("dqgm", "")).replace(",", ""))
            except (TypeError, ValueError):
                continue
            name = str(r.get("jjjcurl", "")).split(">")[-2].split("<")[0] if "<u>" in str(r.get("jjjcurl", "")) else ""
            out.append({
                "date": date,
                "code": code,
                "name": name,
                "shares_wan": shares,
                "exchange": "SZSE",
            })
        if len(page_rows) < 20:
            break
    return out


def ensure_table(con: sqlite3.Connection) -> None:
    con.execute(
        "CREATE TABLE IF NOT EXISTS etf_shares ("
        "date TEXT NOT NULL, code TEXT NOT NULL, name TEXT, "
        "shares_wan REAL, exchange TEXT, PRIMARY KEY (date, code))"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = []
    try:
        rows += fetch_sse()
        print(f"上交所 {len(rows)} 只")
    except Exception as e:  # noqa: BLE001
        print(f"上交所失败: {type(e).__name__} {e}")

    # 深交所用最近交易日日期参数
    last_date = rows[0]["date"] if rows else None
    if last_date:
        try:
            sz = fetch_szse(last_date)
            rows += sz
            print(f"深交所 {len(sz)} 只")
        except Exception as e:  # noqa: BLE001
            print(f"深交所失败: {type(e).__name__} {e}")

    if not rows:
        print("没有数据")
        return 1

    # 关键宽基是否覆盖
    key = {"510300", "510050", "510500", "588000", "159919", "159915"}
    got = {r["code"] for r in rows}
    print(f"关键宽基覆盖: {len(key & got)}/{len(key)}  缺: {sorted(key - got)}")

    if args.dry_run:
        print(f"[dry-run] 将写入 {len(rows)} 行，日期 {rows[0]['date']}")
        return 0

    con = sqlite3.connect(str(DB_PATH))
    ensure_table(con)
    con.executemany(
        "INSERT OR REPLACE INTO etf_shares (date, code, name, shares_wan, exchange) "
        "VALUES (?, ?, ?, ?, ?)",
        [(r["date"], r["code"], r["name"], r["shares_wan"], r["exchange"]) for r in rows],
    )
    con.commit()
    total = con.execute("SELECT COUNT(DISTINCT date) FROM etf_shares").fetchone()[0]
    con.close()
    print(f"已写入 {len(rows)} 行；库中累计 {total} 个交易日")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
