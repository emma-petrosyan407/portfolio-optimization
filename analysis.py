from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
RF=.1406

def load():
    p=pd.read_csv(ROOT/'data/levels.csv',index_col='date',parse_dates=True)
    a=pd.read_csv(ROOT/'data/assumptions.csv',index_col='asset')
    assert p.shape==(61,9) and p.index.is_unique and p.index.is_monotonic_increasing and (p>0).all().all() and p.notna().all().all()
    return p.pct_change(fill_method=None).dropna(),a

def optimize(mu,cov,kind='min',target=None):
    n=len(mu); mu=np.asarray(mu); cov=np.asarray(cov)
    risk=lambda w: w@cov@w
    objective=risk if kind=='min' else lambda w: -(w@mu-RF)/np.sqrt(max(risk(w),1e-15))
    cons=[{'type':'eq','fun':lambda w:w.sum()-1}]
    if target is not None:cons.append({'type':'eq','fun':lambda w:w@mu-target})
    res=minimize(objective,np.ones(n)/n,bounds=[(0,1)]*n,constraints=cons,method='SLSQP',options={'ftol':1e-12,'maxiter':1000})
    if not res.success or abs(res.x.sum()-1)>1e-7:raise RuntimeError(res.message)
    return res.x

def metrics(r):
    wealth=np.r_[1,np.cumprod(1+r)]; loss=-np.asarray(r); q=np.quantile(loss,.95)
    return {'CAGR':wealth[-1]**(12/len(r))-1,'annual_vol':r.std(ddof=1)*np.sqrt(12),'max_drawdown':min(wealth/np.maximum.accumulate(wealth)-1),'monthly_VaR95':q,'monthly_CVaR95':loss[loss>=q].mean()}

def run():
    r,a=load(); x=r[a.index]; cov=x.cov()*12; mu=a.expected_return; w=a.case_weight.values
    assert np.isclose(w.sum(),1) and np.linalg.eigvalsh(cov).min()>-1e-10
    risky=x.columns[1:]; c=cov.loc[risky,risky]; m=mu.loc[risky]
    weights=pd.DataFrame({'Case':w,'Risky GMV':np.r_[0,optimize(m,c)],'Risky max Sharpe':np.r_[0,optimize(m,c,'sharpe')]},index=x.columns)
    summary=pd.DataFrame({k:{'expected_return':v@mu,'annual_vol':np.sqrt(v@cov@v),'Sharpe':(v@mu-RF)/np.sqrt(v@cov@v),**{f'historical_{key}':val for key,val in metrics(x@v).items()}} for k,v in weights.items()}).T
    # Expanding-window, prior observations only; no forward case assumptions.
    bt=[]
    for i in range(24,len(x)):
        train=x.iloc[:i]; wg=optimize(train.mean()*12,train.cov()*12)
        bt.append([x.index[i],x.iloc[i]@wg,x.iloc[i].mean(),x.iloc[i,0]])
    bt=pd.DataFrame(bt,columns=['date','Expanding GMV','Equal weight','Money market']).set_index('date')
    frontier=[]; g=optimize(m,c)
    for t in np.linspace(g@m,m.max(),30):
        z=optimize(m,c,target=t);frontier.append([t,np.sqrt(z@c@z)])
    rng=np.random.default_rng(42); draws=rng.choice((x@w).values,size=(10000,12),replace=True); terminal=np.prod(1+draws,axis=1)-1
    stress=pd.Series({'Equity -30%':w[4]*-.30,'Gold -20%':w[5]*-.20,'Bonds -15%':w[1:4].sum()*-.15,'Combined':w[4]*-.30+w[5]*-.20+w[1:4].sum()*-.15})
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    tables={'asset_metrics':pd.DataFrame({k:metrics(v) for k,v in r.items()}).T,'correlation':r.corr(),'covariance':cov,'weights':weights,'portfolio_metrics':summary,'backtest_returns':bt,'backtest_metrics':pd.DataFrame({k:metrics(v) for k,v in bt.items()}).T,'frontier':pd.DataFrame(frontier,columns=['return','volatility']),'simulation':pd.DataFrame({'terminal_return':terminal}),'stress':stress.to_frame('portfolio_return')}
    for k,v in tables.items():v.to_csv(out/f'{k}.csv')
    assert np.allclose(weights.sum(),1) and (weights>=-1e-8).all().all() and len(bt)==36 and np.isfinite(summary.values).all()
    print(summary.round(4));print(tables['backtest_metrics'].round(4));print('BOOTSTRAP percentiles',np.quantile(terminal,[.05,.5,.95]));print('VALIDATION PASS')
    return tables
if __name__=='__main__':run()
