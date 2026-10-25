# 点时回测母池

生成脚本：`scripts/research/build_universe_files.py`

## 文件
- `sp500_snapshots.csv` — 年度成分快照（2000-01-01 … 2026-01-01）
- `delistings.csv` — 已知终局事件（破产/被收购）
- `short_lived_members.csv` — 两快照间进出的票

## 口径
- **下载名单** = 所有快照 ticker 的并集（609 只）+ SPY/QQQ/SHY。只决定「拉谁的价格」。
- **入选名单** = 调仓日机械规则（上市满 252 交易日、价格 ≥$5、21 日均额 ≥$10M、bars≥66），见 `core/strategy/pit_momentum.py`。只用 ≤T 信息。
- 新 IPO：seasoning+流动性通过即可入选，**不**等指数纳入。

## 来源与残余偏差（必读）
1. 成分表是 **S&P 500 历史手工整理**（Wikipedia 增删表 + 公开大市值名单），不是 CRSP/WRDS。
2. **下载名单=指数并集** 的名称幸存偏差：从未进过 S&P 的 IPO 即便规则能选出，也没有价格。
3. **退市价格缺失**：Twelve Data 对 LEH/ENRN/WCOM 等 404；`delistings.csv` 的 `treatment=zero` 用终局 bar 实现亏损，但补不到真实成交价。
4. 混源（Yahoo/Stooq）复权可能与 Twelve Data 不一致，一只票尽量单一来源。
5. 年度快照对「年内进出」的票有滞后；`short_lived_members.csv` 单独列出高偏差子集。

重建：
```bash
python3 scripts/research/build_universe_files.py
```
