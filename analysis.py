from pathlib import Path
import numpy as np
import pandas as pd
from optimization import optimize, RF
from data_validation import load_validated
from risk_analytics import historical_risk
ROOT=Path(__file__).resolve().parent

def load():
    return load_validated(ROOT)

def metrics(r):
    m = historical_risk(r, confidence=0.95)
    return {
        "CAGR": m["CAGR"],
        "annual_vol": m["annual_volatility"],
        "max_drawdown": m["max_drawdown"],
        "monthly_VaR95": m["monthly_VaR"],
        "monthly_CVaR95": m["monthly_ES"]
    }

def run():
    r,a=load(); x=r[a.index]; cov=x.cov()*12; mu=a.expected_return; w=a.case_weight.values
    assert np.isclose(w.sum(),1) and np.linalg.eigvalsh(cov).min()>-1e-10
    risky=x.columns.drop('MM'); c=cov.loc[risky,risky]; m=mu.loc[risky]
    weights=pd.DataFrame({'Case':w,'Risky GMV':pd.Series(optimize(m,c), index=risky).reindex(x.columns, fill_value=0).values,'Risky max Sharpe':pd.Series(optimize(m,c,'sharpe'), index=risky).reindex(x.columns, fill_value=0).values},index=x.columns)
    summary=pd.DataFrame({k:{'expected_return':v@mu,'annual_vol':np.sqrt(v@cov@v),'Sharpe':(v@mu-RF)/np.sqrt(v@cov@v),**{f'historical_{key}':val for key,val in metrics(x@v).items()}} for k,v in weights.items()}).T
    # Expanding-window, prior observations only; no forward case assumptions.
    from backtesting import walk_forward

    strategies = {
        "Expanding GMV": "gmv",
        "Equal weight": "equal",
        "Money market": "money_market"
    }

    details = {
        name: walk_forward(
            x,
            strategy=strategy,
            min_train=24,
            rebalance_every=1,
            cost_bps=10
        )
        for name, strategy in strategies.items()
    }

    bt = pd.DataFrame({
        name: result.net_return
        for name, result in details.items()
    })

    gross = pd.DataFrame({
        name: result.gross_return
        for name, result in details.items()
    })

    execution = pd.concat(
        details,
        names=["strategy", "date"]
    )

    comparison = pd.DataFrame([
        {
            "strategy": name,
            "gross_CAGR": metrics(b.gross_return)["CAGR"],
            "net_CAGR": metrics(b.net_return)["CAGR"],
            "total_turnover": b.turnover.sum(),
            "final_wealth": b.wealth.iloc[-1],
            "rebalance_count": b.rebalance.sum()
        }
        for name, b in details.items()
    ]).set_index("strategy")

    frontier=[]; g=optimize(m,c)
    for t in np.linspace(g@m,m.max(),30):
        z=optimize(m,c,target=t);frontier.append([t,np.sqrt(z@c@z)])
    rng=np.random.default_rng(42); draws=rng.choice((x@w).values,size=(10000,12),replace=True); terminal=np.prod(1+draws,axis=1)-1
    named_weights = pd.Series(w, index=x.columns)
    equity_shock = named_weights["EQ"] * -0.30
    gold_shock = named_weights["GOLD"] * -0.20
    bond_shock = named_weights[
        ["OFZ", "CORP", "INFL"]
    ].sum() * -0.15

    stress = pd.Series({
        "Equity -30%": equity_shock,
        "Gold -20%": gold_shock,
        "Bonds -15%": bond_shock,
        "Combined": equity_shock + gold_shock + bond_shock
    })

    out=ROOT/'reports';out.mkdir(exist_ok=True)
    tables={'asset_metrics':pd.DataFrame({k:metrics(v) for k,v in r.items()}).T,'correlation':r.corr(),'covariance':cov,'weights':weights,'portfolio_metrics':summary,'backtest_returns':bt,'backtest_metrics':pd.DataFrame({k:metrics(v) for k,v in bt.items()}).T,'frontier':pd.DataFrame(frontier,columns=['return','volatility']),'simulation':pd.DataFrame({'terminal_return':terminal}),'stress':stress.to_frame('portfolio_return')}
    tables.update({
        "backtest_gross_returns": gross,
        "backtest_execution": execution,
        "backtest_comparison": comparison
    })

    for k,v in tables.items():v.to_csv(out/f'{k}.csv')
    assert np.allclose(weights.sum(),1) and (weights>=-1e-8).all().all() and len(bt)==len(x)-24 and np.isfinite(summary.values).all()
    print(summary.round(4));print(tables['backtest_metrics'].round(4));print('BOOTSTRAP percentiles',np.quantile(terminal,[.05,.5,.95]));print('VALIDATION PASS')
    return tables
if __name__=='__main__':run()
