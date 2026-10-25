"""从 SEC XBRL frames API 抓年度财务数据，算质量因子

数据源（免费，无需 key）：
- https://www.sec.gov/files/company_tickers.json       ticker → CIK
- https://data.sec.gov/api/xbrl/frames/us-gaap/<tag>/<unit>/CY<year>.json        年度流量（利润表）
- https://data.sec.gov/api/xbrl/frames/us-gaap/<tag>/<unit>/CY<year>Q4I.json     年末存量（资产负债表）

质量指标（每年一次，横截面排名后取均值）：
- ROE            = 净利润 / 股东权益
- 毛利率          = 毛利 / 营收
- 应计质量        = (净利润 − 经营现金流) / 总资产   （越低越好）
- 杠杆           = 总负债 / 总资产                 （越低越好）

点时口径：FY<Y> 的数据从 **<Y+1>-04-01** 起可用（年报 60-90 天内披露 + 缓冲）。

产出：
- data/research/fundamentals/ticker_cik.csv
- data/research/fundamentals/quality_annual.csv   (cik, fiscal_year, roe, gross_margin, accruals, leverage, quality)

用法：
    python3 scripts/research/fetch_sec_quality.py --start-year 2010 --end-year 2025
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "research" / "fundamentals"
UA = {"User-Agent": "MarketPulse research marketpulse.local"}
SLEEP = 0.2

FLOW_TAGS = {
    "NetIncomeLoss": "net_income",
    "Revenues": "revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue_alt",
    "GrossProfit": "gross_profit",
    "NetCashProvidedByUsedInOperatingActivities": "cfo",
}
STOCK_TAGS = {
    "StockholdersEquity": "equity",
    "Assets": "assets",
    "Liabilities": "liabilities",
}


def fetch(url: str, path: Path, tries: int = 3) -> Optional[dict]:
    """带重试的下载（SEC 端点在这台机器上时通时不通，实测 6/6 可恢复）"""
    if path.exists() and path.stat().st_size > 1000:
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, headers=UA, timeout=(5, 30))
            if r.status_code == 200 and len(r.content) > 1000:
                path.write_text(r.text)
                time.sleep(SLEEP)
                return r.json()
            print(f"  HTTP {r.status_code} (try {attempt}) {url[:70]}")
        except Exception as e:  # noqa: BLE001
            print(f"  {type(e).__name__} (try {attempt}) {url[:70]}")
        time.sleep(2 * attempt)
    return None


def frames_to_map(payload: Optional[dict], key: str) -> Dict[int, float]:
    """{cik: value}，同一 CIK 多条取最后一条"""
    out: Dict[int, float] = {}
    if not payload:
        return out
    for row in payload.get("data", []):
        cik = row.get("cik")
        val = row.get("val")
        if cik is None or val is None:
            continue
        out[int(cik)] = float(val)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2010)
    ap.add_argument("--end-year", type=int, default=2025)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) ticker → CIK
    # 首选 SEC 官方（www.sec.gov 常被墙），失败则用 jsDelivr 镜像的 jadchaar/sec-cik-mapper
    tick = fetch("https://www.sec.gov/files/company_tickers.json", OUT / "company_tickers.json")
    if tick:
        rows = [{"ticker": v["ticker"].upper(), "cik": int(v["cik_str"]), "name": v["title"]} for v in tick.values()]
    else:
        print("SEC 官方映射不可用，改用 jsDelivr 镜像…")
        m = fetch(
            "https://gcore.jsdelivr.net/gh/jadchaar/sec-cik-mapper@master/mappings/stocks/ticker_to_cik.json",
            OUT / "ticker_to_cik_raw.json",
        )
        if not m:
            print("拿不到 ticker→CIK 映射，退出")
            return 1
        rows = [{"ticker": k.upper(), "cik": int(v), "name": k.upper()} for k, v in m.items()]
    tk = pd.DataFrame(rows).drop_duplicates("ticker")
    tk.to_csv(OUT / "ticker_cik.csv", index=False)
    print(f"ticker→CIK: {len(tk)} 个")

    # 2) 逐年抓 frames
    records = []
    for year in range(args.start_year, args.end_year + 1):
        vals: Dict[str, Dict[int, float]] = {}
        for tag, name in FLOW_TAGS.items():
            p = fetch(
                f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{year}.json",
                OUT / "cache" / f"{tag}_CY{year}.json",
            )
            if p:
                m = frames_to_map(p, name)
                if name == "revenue" and not m:
                    continue
                vals[name] = m
        for tag, name in STOCK_TAGS.items():
            p = fetch(
                f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{year}Q4I.json",
                OUT / "cache" / f"{tag}_CY{year}Q4I.json",
            )
            if p:
                vals[name] = frames_to_map(p, name)

        revenue = vals.get("revenue") or {}
        revenue_alt = vals.get("revenue_alt") or {}
        n = 0
        for cik, ni in vals.get("net_income", {}).items():
            equity = vals.get("equity", {}).get(cik)
            assets = vals.get("assets", {}).get(cik)
            liab = vals.get("liabilities", {}).get(cik)
            rev = revenue.get(cik) or revenue_alt.get(cik)
            gp = vals.get("gross_profit", {}).get(cik)
            cfo = vals.get("cfo", {}).get(cik)
            roe = ni / equity if equity and equity > 0 else None
            gm = gp / rev if gp is not None and rev and rev > 0 else None
            accrual = (ni - cfo) / assets if cfo is not None and assets and assets > 0 else None
            lev = liab / assets if liab is not None and assets and assets > 0 else None
            if roe is None and gm is None and accrual is None and lev is None:
                continue
            records.append({
                "cik": cik, "fiscal_year": year, "net_income": ni, "revenue": rev,
                "equity": equity, "assets": assets, "roe": roe, "gross_margin": gm,
                "accruals": accrual, "leverage": lev,
            })
            n += 1
        print(f"  {year}: {n} 家有可用数据", flush=True)

    df = pd.DataFrame(records)
    if df.empty:
        print("没有数据")
        return 1

    # 3) 横截面排名 → 质量分（ROE/毛利越高越好，应计/杠杆越低越好）
    def rank(col: str, ascending: bool) -> pd.Series:
        return df.groupby("fiscal_year")[col].rank(pct=True, ascending=ascending)

    df["q_roe"] = rank("roe", False)
    df["q_gm"] = rank("gross_margin", False)
    df["q_acc"] = rank("accruals", True)
    df["q_lev"] = rank("leverage", True)
    df["quality"] = df[["q_roe", "q_gm", "q_acc", "q_lev"]].mean(axis=1)
    df.to_csv(OUT / "quality_annual.csv", index=False)
    print(f"\n[written] {OUT / 'quality_annual.csv'}  {len(df)} 行 / {df.cik.nunique()} 家公司 / {df.fiscal_year.nunique()} 年")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
