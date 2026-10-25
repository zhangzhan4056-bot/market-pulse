"""动量替代方案研究（残差动量 / 12-1 / 趋势过滤 / 核心+卫星）

背景：在修正后的真实 S&P 成分池上，普通 6M 横截面动量 2006-2026 只有 6.5%/−38%，
跑不赢 QQQ+择时（9.8%/−32%）。本脚本检验几种有学术依据的替代定义：

- 12-1 动量（跳过最近一个月，避开短期反转）
- 6M 动量 + 200 日均线过滤
- **残差动量**（Blitz/Huij/Martens 2011）：对 SPY 做 252 日滚动回归，用残差累计收益排序
- 核心+卫星：QQQ+择时 与 残差动量 按比例混合

用法：
    python3 scripts/research/sweep_momentum_alt.py

输出：终端表（2006-2026 + 分时段），口径与生产一致（cap 15%、SPY 12M 择时、2006 起）。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.data.storage import DataStorage
from core.strategy.pit_momentum import (PITUniverse, StockMomentumYearlyStrategy,
    load_master, load_delistings, load_snapshots)
from core.backtest.engine import BacktestEngine

def slice_prep(prep, when):
    t=np.datetime64(pd.Timestamp(when).to_datetime64())
    c,v,nb,ld={},{},{},{}
    for sym,(dates,close,vol) in prep.items():
        n=int(np.searchsorted(dates,t,side="right"))
        if n==0: continue
        c[sym]=close[:n]; v[sym]=vol[:n]; nb[sym]=n; ld[sym]=dates[n-1]
    return c,v,nb,ld

class ScoreStrategy(StockMomentumYearlyStrategy):
    scores=None; scale=1.0; cap=0.15; weight_by="score"
    def _generate_weights_fast(self, d):
        c,v,nb,ld=slice_prep(self._prep,d)
        pool=self._eligible_at(d,c,v,nb,ld)
        row=self.scores.loc[:pd.Timestamp(d)]
        if row.empty: return {}
        row=row.iloc[-1]
        cand={s:float(row[s]) for s in pool if s in row.index and np.isfinite(row[s]) and row[s]>0}
        top=sorted(cand.items(), key=lambda kv:-kv[1])[:self.top_n]
        w={}
        if top:
            tot=sum(x for _,x in top)
            if tot>0:
                w={s:min(self.stock_budget*x/tot,self.cap) for s,x in top}
        if self.scale>0:
            spy=c.get("SPY")
            if spy is not None and len(spy)>=252 and spy[-252]>0 and spy[-1]/spy[-252]-1<=0:
                w={k:x*(1-self.scale) for k,x in w.items()}
                w["SHY"]=w.get("SHY",0)+self.scale
        return {k:x for k,x in w.items() if x>1e-6}

class Blend(ScoreStrategy):
    """core_w 给 QQQ/择时，其余给残差动量卫星"""
    core_w=0.5
    def _generate_weights_fast(self, d):
        sat=super()._generate_weights_fast(d)
        sat={k:v*(1-self.core_w) for k,v in sat.items()}
        c,v,nb,ld=slice_prep(self._prep,d)
        spy=c.get("SPY")
        core="QQQ"
        if spy is not None and len(spy)>=252 and spy[-252]>0 and spy[-1]/spy[-252]-1<=0: core="SHY"
        sat[core]=sat.get(core,0)+self.core_w
        return {k:x for k,x in sat.items() if x>1e-6}


st=DataStorage(); master=load_master()
panel={}
for s in sorted(set(master)|{'SPY','QQQ','SHY'}):
    df=st.load(s)
    if df is None or df.empty: continue
    d=df.copy(); d['date']=pd.to_datetime(d['date']); panel[s]=d
syn=st.load('SHY_SYNTH'); syn=syn.copy(); syn['date']=pd.to_datetime(syn['date'])
u=PITUniverse(master=master, delistings=load_delistings(), snapshots=load_snapshots())
data=u.apply_terminal_events(panel)
syms=[s for s in panel if s!='SHY_SYNTH']
close=pd.concat({s: panel[s].set_index('date')['close'] for s in syms}, axis=1).sort_index()
close=close[~close.index.duplicated()]
spy=close['SPY']
cal=close.index
rebal=[d for i,d in enumerate(cal) if i==0 or (d.year,d.month)!=(cal[i-1].year,cal[i-1].month)]
rebal=[d for d in rebal if d>=pd.Timestamp('2005-06-01')]
print(f"rebalance dates: {len(rebal)}", flush=True)

rows_m6={}; rows_121={}; rows_trend={}; rows_resid={}
pos={d:i for i,d in enumerate(cal)}
spy_ret=spy.pct_change()
for d in rebal:
    i=pos[d]
    if i<260: continue
    p0=close.iloc[i]
    m6=p0/close.iloc[i-126]-1
    rows_m6[d]=m6
    rows_121[d]=close.iloc[i-21]/close.iloc[i-252]-1
    sma=close.iloc[i-200:i].mean()
    tr=m6.where(p0>sma)
    rows_trend[d]=tr
    # 残差动量 12-1
    w=close.iloc[i-251:i-20]
    r=w.pct_change(fill_method=None).iloc[1:]
    m=spy_ret.reindex(r.index)
    ra=np.nan_to_num(r.to_numpy(float), nan=0.0)
    ma=np.nan_to_num(m.to_numpy(float), nan=0.0)
    mc=ma-ma.mean()
    beta=(ra-ra.mean(0))*mc[:,None]
    beta=beta.sum(0)/((mc**2).sum()+1e-12)
    resid=(ra-ma[:,None]*beta[None,:]).sum(0)
    valid=(~r.isna()).sum(0).to_numpy()>len(r)*0.8
    resid=np.where(valid, resid, np.nan)
    rows_resid[d]=pd.Series(resid, index=r.columns)
M6=pd.DataFrame(rows_m6).T; M121=pd.DataFrame(rows_121).T; TR=pd.DataFrame(rows_trend).T; RS=pd.DataFrame(rows_resid).T
print("score matrices", M6.shape, RS.shape, flush=True)

eng=BacktestEngine(risk_free_rate=0.02,commission_rate=0.001,warmup_days=0)
def run(scores, top=5, scale=1.0, cap=0.15):
    s=ScoreStrategy(u); s.scores=scores; s.top_n=top; s.scale=scale; s.cap=cap
    r=eng.run(s,data,start_date='2006-01-01',end_date='2026-10-23',rebalance_freq='M',
              portfolio_dd_brake=False,delist_stale_days=5,pass_full_data=True)
    nav=r.equity_curve.copy(); nav.index=pd.to_datetime(nav.index); return nav
def stats(nav):
    yrs=(nav.index[-1]-nav.index[0]).days/365.25
    c=(nav.iloc[-1]/nav.iloc[0])**(1/yrs)-1; dd=(nav/nav.cummax()-1).min()
    m=nav.resample("ME").last().dropna()
    roll=[(m.iloc[i+36]/m.iloc[i])**(1/3)-1 for i in range(len(m)-36)] if len(m)>37 else []
    return c*100, dd*100, c/abs(dd), (np.median(roll)*100 if roll else np.nan), (np.min(roll)*100 if roll else np.nan)
def run_blend(w,a='2006-01-01',b='2026-10-23'):
    s=Blend(u); s.scores=RS; s.top_n=10; s.cap=0.15; s.core_w=w
    r=eng.run(s,data,start_date=a,end_date=b,rebalance_freq='M',portfolio_dd_brake=False,
              delist_stale_days=5,pass_full_data=True)
    nav=r.equity_curve.copy(); nav.index=pd.to_datetime(nav.index); return stats(nav)
print(f"\n{'组合':28s} {'CAGR':>6} {'DD':>7} {'Calmar':>6} {'3Ymed':>6} {'最差3Y':>7}")
for w in (0.3,0.5,0.7):
    c,dd,cal,med,worst=run_blend(w)
    print(f"{'QQQ核心'+str(int(w*100))+'% + 残差动量'+str(int((1-w)*100))+'%':28s} {c:6.1f} {dd:7.1f} {cal:6.2f} {med:6.1f} {worst:7.1f}",flush=True)
print("\n分时段（50/50）:")
for a,b,lab in [('2006-01-01','2011-12-31','2006-2011'),('2012-01-01','2018-12-31','2012-2018'),('2019-01-01','2026-10-23','2019-2026')]:
    c,dd,cal,med,worst=run_blend(0.5,a,b)
    print(f"{lab:12s} CAGR {c:5.1f}%  DD {dd:6.1f}%  Calmar {cal:4.2f}")
