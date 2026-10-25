"""数据质量检查 — 把「能让回测失真」的问题变成可执行的红绿灯

检查项（每一项都对应一次真实事故）：
1. 黑名单 symbol 是否有残留数据
2. close <= 0 的行（akshare 退市尾部 0 价）
3. 拆股型跳变（未复权：单日 -50%/-33%/-25%…）
4. 2003-2010 中段断档 > 30 天（akshare 源自带洞）
5. 纯 akshare 来源的 symbol（混源/未复权风险）
6. 覆盖度：生产池 / PIT 母池 / 策略宇宙 的最早日期与缺失
7. 新鲜度：最后日期距今天数（非退市票）

用法：
    python3 scripts/check_data_quality.py               # 全库，文本报告
    python3 scripts/check_data_quality.py --json        # 追加 JSON 输出路径
    python3 scripts/check_data_quality.py --quiet       # 只打印致命项
    python3 scripts/check_data_quality.py --strict      # 有任何 warning 就 exit 1

退出码：0 = 通过；1 = 有 critical（黑名单有数 / 零价 / 拆股跳变 / 纯 akshare 占比超阈值）
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.data.config import (  # noqa: E402
    BLACKLIST_SYMBOLS,
    STRATEGY_UNIVERSE,
    US_STOCK_UNIVERSE,
)
from core.data.storage import DB_PATH  # noqa: E402
from core.strategy.pit_momentum import load_master  # noqa: E402

SPLIT_RATIOS = (2, 3, 4, 5, 10, 15, 20)
AKSHARE_SHARE_LIMIT = 0.05   # 纯 akshare symbol 占比上限


def load_prices() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT symbol, date, close, source FROM price_daily ORDER BY symbol, date", conn
        )
    df["date"] = pd.to_datetime(df["date"])
    return df


def check_blacklist(df: pd.DataFrame) -> List[str]:
    issues = []
    for s in sorted(BLACKLIST_SYMBOLS):
        n = int((df["symbol"] == s).sum())
        if n:
            issues.append(f"[CRITICAL] 黑名单 {s} 库里还有 {n} 行（读库会被过滤，建议删）")
    return issues


def check_nonpositive(df: pd.DataFrame) -> Tuple[List[str], Dict[str, int]]:
    bad = df[df["close"] <= 0]
    per = bad.groupby("symbol").size().sort_values(ascending=False).to_dict()
    issues = []
    if len(bad):
        issues.append(
            f"[CRITICAL] close<=0 共 {len(bad)} 行 / {len(per)} 只（读库已过滤，建议清理库）"
        )
    return issues, per


def check_splits(df: pd.DataFrame, min_move: float = 0.03) -> Tuple[List[str], Dict[str, List[str]]]:
    hits: Dict[str, List[str]] = {}
    for sym, g in df.groupby("symbol", sort=False):
        close = g["close"].to_numpy(float)
        if len(close) < 2:
            continue
        dates = g["date"].to_numpy()
        ret = close[1:] / close[:-1] - 1
        gap_days = (dates[1:] - dates[:-1]) / pd.Timedelta(days=1)
        for i, r in enumerate(ret):
            if gap_days[i] > 10:
                continue
            for k in SPLIT_RATIOS:
                if abs(r + (1 - 1.0 / k)) < min_move:
                    hits.setdefault(sym, []).append(f"{str(pd.Timestamp(dates[i + 1]).date())}({r:.1%})")
                    break
    issues = []
    if hits:
        top = sorted(hits.items(), key=lambda x: -len(x[1]))[:5]
        detail = ", ".join(f"{s}×{len(v)}" for s, v in top)
        issues.append(f"[CRITICAL] 拆股型跳变 {len(hits)} 只 / {sum(len(v) for v in hits.values())} 次（{detail}）")
    return issues, hits


def check_gaps(df: pd.DataFrame, start: str = "2003-01-01", end: str = "2010-01-01") -> Tuple[List[str], int]:
    sub = df[(df["date"] >= start) & (df["date"] <= end)]
    gaps = 0
    syms = set()
    for sym, g in sub.groupby("symbol", sort=False):
        if len(g) < 2:
            continue
        d = g["date"].diff().dt.days
        n = int((d > 30).sum())
        if n:
            gaps += n
            syms.add(sym)
    issues = []
    if gaps:
        issues.append(f"[WARN] 2003-2010 断档>30天：{len(syms)} 只 / {gaps} 段（akshare 源自带洞）")
    return issues, gaps


def check_sources(df: pd.DataFrame) -> Tuple[List[str], Dict[str, int]]:
    per = df.groupby("symbol")["source"].agg(lambda s: ",".join(sorted(set(s.dropna()))))
    only_ak = int((per == "akshare").sum())
    mixed = int(per.str.contains(",").sum())
    issues = []
    share = only_ak / max(len(per), 1)
    if share > AKSHARE_SHARE_LIMIT:
        issues.append(
            f"[CRITICAL] 纯 akshare 来源 {only_ak}/{len(per)} 只（{share:.0%} > {AKSHARE_SHARE_LIMIT:.0%}）"
            f"：未复权 + 2005-2008 洞风险；跑 scripts/research/repull_twelvedata.py"
        )
    if mixed:
        issues.append(f"[WARN] 混合来源 {mixed} 只（同一序列复权口径可能不一致）")
    return issues, {"only_akshare": only_ak, "mixed": mixed, "total": int(len(per))}


def check_coverage(df: pd.DataFrame) -> List[str]:
    issues = []
    first = df.groupby("symbol")["date"].min()
    for label, universe in (
        ("生产 55 股", set(US_STOCK_UNIVERSE)),
        ("策略宇宙", set(STRATEGY_UNIVERSE)),
        ("PIT 母池", set(load_master())),
    ):
        missing = sorted(universe - set(first.index))
        if missing:
            issues.append(f"[WARN] {label} 缺价格 {len(missing)} 只：{', '.join(missing[:8])}"
                          f"{'…' if len(missing) > 8 else ''}")
        if universe:
            early = first.reindex(sorted(universe)).dropna()
            if len(early):
                issues.append(
                    f"[INFO] {label}：有价 {len(early)}/{len(universe)}，"
                    f"最早 {early.min().date()}，2000 年前有 {int((early < '2000-01-01').sum())} 只"
                )
    return issues


def check_freshness(df: pd.DataFrame, stale_days: int = 7) -> List[str]:
    last = df.groupby("symbol")["date"].max()
    today = pd.Timestamp(date.today())
    stale = (today - last).dt.days
    n = int((stale > stale_days).sum())
    if not n:
        return []
    worst = stale.sort_values(ascending=False).head(6)
    detail = ", ".join(f"{s}:{int(d)}天" for s, d in worst.items())
    return [f"[WARN] {n} 只最后数据超过 {stale_days} 天（含退市票）：{detail}"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="", help="JSON 输出路径（默认 data/research/quality/）")
    ap.add_argument("--quiet", action="store_true", help="只打印 CRITICAL/WARN")
    ap.add_argument("--strict", action="store_true", help="有 WARN 也 exit 1")
    args = ap.parse_args()

    if not DB_PATH.exists():
        print(f"数据库不存在: {DB_PATH}")
        return 2

    df = load_prices()
    issues: List[str] = []
    issues += check_blacklist(df)
    zero_issues, zero_detail = check_nonpositive(df)
    issues += zero_issues
    split_issues, split_detail = check_splits(df)
    issues += split_issues
    gap_issues, _ = check_gaps(df)
    issues += gap_issues
    src_issues, src_stats = check_sources(df)
    issues += src_issues
    issues += check_coverage(df)
    issues += check_freshness(df)

    critical = [i for i in issues if i.startswith("[CRITICAL]")]
    warns = [i for i in issues if i.startswith("[WARN]")]
    infos = [i for i in issues if i.startswith("[INFO]")]

    print(f"== 数据质量检查 {date.today()} ==")
    print(f"库: {DB_PATH}  ({DB_PATH.stat().st_size / 1e6:.0f} MB)")
    print(f"行数 {len(df):,} / symbol {df['symbol'].nunique()} / "
          f"{df['date'].min().date()} ~ {df['date'].max().date()}")
    print()
    for group, title in ((critical, "CRITICAL"), (warns, "WARN"), (infos, "INFO")):
        if args.quiet and group is infos:
            continue
        for line in group:
            print(line)
        if group:
            print()

    if zero_detail:
        top = list(zero_detail.items())[:10]
        print("零价分布 top:", ", ".join(f"{s}×{n}" for s, n in top))
    if split_detail:
        top = sorted(split_detail.items(), key=lambda x: -len(x[1]))[:10]
        print("拆股跳变 top:", ", ".join(f"{s}×{len(v)}" for s, v in top))
    print()
    verdict = "FAIL" if critical else ("WARN" if warns else "PASS")
    print(f"结论：{verdict}（critical {len(critical)} / warn {len(warns)} / info {len(infos)}）")

    payload = {
        "checked_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "verdict": verdict,
        "rows": len(df),
        "symbols": int(df["symbol"].nunique()),
        "critical": critical,
        "warnings": warns,
        "infos": infos,
        "zero_price": {k: int(v) for k, v in list(zero_detail.items())[:50]},
        "split_jumps": {k: v[:10] for k, v in list(split_detail.items())[:50]},
        "sources": src_stats,
    }
    out = Path(args.json) if args.json else ROOT / "data" / "research" / "quality" / f"report_{date.today()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[json] {out}")

    if critical:
        return 1
    if args.strict and warns:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
