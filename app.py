from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from optimization import RF

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Portfolio Research', layout='wide')
st.title('Portfolio Optimization & Risk Analytics')
st.caption('Synthetic academic case • Not live market data or investment advice')

def read(name, **kwargs):
    return pd.read_csv(ROOT / 'reports' / (name + '.csv'), **kwargs)


LABELS = {
    "expected_return": "Expected annual return",
    "annual_vol": "Annual volatility",
    "annual_volatility": "Annual volatility",
    "Sharpe": "Sharpe ratio",
    "CAGR": "CAGR",
    "historical_CAGR": "Sample CAGR",
    "historical_annual_vol": "Sample volatility",
    "historical_max_drawdown": "Sample max drawdown",
    "historical_monthly_VaR95": "Monthly VaR 95%",
    "historical_monthly_CVaR95": "Monthly ES 95%",
    "monthly_VaR95": "Monthly VaR 95%",
    "monthly_CVaR95": "Monthly ES 95%",
    "monthly_VaR": "Monthly VaR 95%",
    "monthly_ES": "Monthly ES 95%",
    "max_drawdown": "Maximum drawdown",
    "gross_CAGR": "CAGR before costs",
    "net_CAGR": "CAGR after costs",
    "total_turnover": "Total turnover",
    "final_wealth": "Final wealth",
    "rebalance_count": "Rebalances",
    "rebalance_months": "Rebalance interval (months)",
    "cost_bps": "Commission (bps)",
    "annual_cost_drag": "Annual cost drag",
    "portfolio_return": "Portfolio return",
    "portfolio_loss": "Portfolio loss",
    "capital_remaining": "Capital remaining (%)",
    "capital_after_shock": "Capital after shock",
    "portfolio": "Portfolio",
    "strategy": "Strategy",
    "scenario": "Scenario",
    "weight": "Capital weight",
    "risk_share": "Risk contribution",
    "diversification_ratio": "Diversification ratio",
    "loss_frequency": "Loss frequency",
    "worst_month": "Worst month",
    "best_month": "Best month",
    "observations": "Observations",
    "p05": "5th percentile",
    "median": "Median",
    "p95": "95th percentile",
    "mean": "Mean",
    "loss_probability": "Probability of loss",
    "probability_loss_over_10pct": "Probability of loss > 10%",
    "volatility": "Annual volatility",
    "return": "Expected annual return",
    "contribution": "Return contribution",
    "asset": "Asset",
    "interval": "Rebalance interval (months)",
    "REAL_ESTATE": "Real Estate",
    "index": "Date"
}

COLORS = [
    "#24578A", "#36A6A0", "#D99A36",
    "#8064A2", "#718096", "#C65D57",
    "#68A4D9", "#A4B96A", "#B58D72"
]

def table(df, ratios=(), decimals=()):
    formats = {
        LABELS.get(c, c): "{:.2%}"
        for c in ratios if c in df.columns
    }
    formats.update({
        LABELS.get(c, c): "{:,.3f}"
        for c in decimals if c in df.columns
    })
    if "capital_after_shock" in df.columns:
        formats["Capital after shock"] = "{:,.2f}"

    display = df.rename(columns=LABELS).copy()
    display.index = display.index.map(
        lambda x: LABELS.get(x, x)
    )

    st.dataframe(
        display.style.format(formats),
        width="stretch",
        hide_index=isinstance(df.index, pd.RangeIndex)
    )

def chart(fig, percent_y=False, percent_x=False):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=35, r=25, t=55, b=35),
        font=dict(size=13),
        title_font=dict(size=17),
        legend_title_text="",
        hoverlabel=dict(namelength=-1),
        colorway=COLORS
    )

    for i, trace in enumerate(fig.data):
        trace.name = LABELS.get(trace.name, trace.name)

        if trace.type == "bar":
            trace.marker.color = COLORS[i % len(COLORS)]

        elif trace.type == "scatter":
            trace.line.color = COLORS[i % len(COLORS)]
            trace.marker.color = COLORS[i % len(COLORS)]

        elif trace.type == "histogram":
            trace.marker.color = COLORS[0]

    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        if axis.title.text:
            axis.title.text = LABELS.get(
                axis.title.text, axis.title.text
            )

    if percent_y:
        fig.update_yaxes(tickformat=".1%")
    if percent_x:
        fig.update_xaxes(tickformat=".1%")

    st.plotly_chart(fig, width="stretch")

def wealth(r):
    initial = pd.DataFrame(1., index=[r.index[0]-pd.offsets.MonthEnd(1)], columns=r.columns)
    return pd.concat([initial,(1+r).cumprod()])

pages=['Executive Overview','Asset Analytics','Portfolio Optimization','Backtesting','Risk Analytics','Stress Testing','Methodology']
page=st.sidebar.radio('Research',pages)
st.sidebar.info('All results use synthetic data. Static portfolios use the full sample; backtests use prior observations only.')
try:
    m=read('portfolio_metrics',index_col=0)
    w=read('weights',index_col=0)
    b=read('backtest_comparison').set_index('strategy')
    risk=read('portfolio_risk_summary').set_index('portfolio')
    stress=read('stress_results')
except (FileNotFoundError, pd.errors.ParserError) as e:
    st.error(f'Reports unavailable: {e}. Run python run_pipeline.py first.'); st.stop()
if page==pages[0]:
    st.header('Executive Overview')
    reduction=1-m.loc['Risky GMV','annual_vol']/m.loc['Case','annual_vol']
    leader=b.net_CAGR.idxmax()
    cols=st.columns(3)
    cols[0].metric('GMV volatility reduction vs Case',f'{reduction:.2%}')
    cols[1].metric('Best baseline net CAGR',f'{b.loc[leader,"net_CAGR"]:.2%}',leader,delta_color='off')
    cols[2].metric('Worst modeled stress return',f'{stress.portfolio_return.min():.2%}')
    st.caption('Volatility reduction compares the Risky GMV portfolio with the original Case allocation.')
    st.subheader('Static portfolios — model estimates')
    table(m[['expected_return','annual_vol','Sharpe']],['expected_return','annual_vol'],['Sharpe'])
    st.subheader('Walk-forward strategies — realized synthetic returns')
    chart(px.bar(b.reset_index(),x='strategy',y=['gross_CAGR','net_CAGR'],barmode='group').update_yaxes(title_text='Annualized return'),True)
    st.write('Lower modeled volatility does not guarantee better realized returns or smaller losses in every crisis.')
elif page==pages[1]:
    st.header('Asset Analytics')
    a=read('asset_metrics',index_col=0)
    table(a,a.columns)
    corr=read('correlation',index_col=0)
    chart(go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,zmin=-1,zmax=1,colorscale='RdBu',text=corr.round(2).values,texttemplate='%{text}')))
    chart(px.scatter(a.reset_index(),x='annual_vol',y='CAGR',text='index').update_traces(textposition='top center').update_xaxes(title_text='Annual volatility'),True,True)
    st.caption('Full-sample historical statistics; correlations are not assumed stable in crises.')
elif page==pages[2]:
    st.header('Portfolio Optimization')
    selected=st.multiselect('Static portfolios',list(w.columns),default=list(w.columns))
    if selected:
        chart(px.bar(w[selected].T.rename_axis('portfolio').reset_index(),x='portfolio',y=list(w.index),barmode='stack').update_yaxes(title_text='Capital allocation'),True)
        table(m.loc[selected], [c for c in m if c!='Sharpe'],['Sharpe'])
    f=read('frontier')
    fig=px.line(f,x='volatility',y='return',title='Risky efficient frontier')
    for name in selected:
        fig.add_scatter(x=[m.loc[name,'annual_vol']],y=[m.loc[name,'expected_return']],mode='markers',name=name,marker=dict(size=12))
    chart(fig,True,True)
    st.caption(f'Long-only, fully invested. Risky portfolios exclude MM. Assumed annual risk-free rate: {RF:.2%}. Case is outside the risky-only opportunity set.')
elif page==pages[3]:
    st.header('Backtesting & trading costs')
    r=read('backtest_returns',index_col='date',parse_dates=True)
    g=read('backtest_gross_returns',index_col='date',parse_dates=True)
    selected=st.multiselect('Strategies',list(r.columns),default=list(r.columns))
    basis=st.radio('Returns basis',['Net','Gross'],horizontal=True)
    if selected:
        v=wealth((r if basis=='Net' else g)[selected]); chart(px.line(v,title=f'{basis} wealth per initial unit').update_yaxes(title_text='Wealth per initial unit'))
        chart(px.line(v/v.cummax()-1,title=f'{basis} drawdown').update_yaxes(title_text='Drawdown'),True)
        st.subheader('Baseline comparison — before and after costs')
        table(b.loc[selected],['gross_CAGR','net_CAGR'],['total_turnover','final_wealth'])
    st.caption('Baseline: 24-month initial training, 36-month test, monthly rebalancing, 10 bps per traded amount including initial purchase.')
    s=read('backtest_sensitivity'); strategy=st.selectbox('Sensitivity strategy',list(s.strategy.unique()))
    cost=st.select_slider('Commission (bps)',options=sorted(s.cost_bps.astype(int).unique().tolist()),value=10)
    subset=s[s.strategy==strategy]; chosen=subset[subset.cost_bps==cost]
    chart(px.line(subset.assign(interval=subset.rebalance_months.astype(str)),x='cost_bps',y='net_CAGR',color='interval',markers=True).update_xaxes(title_text='Commission (bps)'),True)
    table(chosen,['gross_CAGR','net_CAGR','annual_vol','max_drawdown','annual_cost_drag'],['total_turnover','final_wealth'])
    st.caption('72 precomputed scenarios. Selecting a best historical setting is not independent validation.')
elif page==pages[4]:
    st.header('Risk Analytics')
    p=st.selectbox('Static portfolio',list(risk.index)); row=risk.loc[p]
    c=st.columns(3); c[0].metric('Monthly VaR 95%',f'{row.monthly_VaR:.2%}'); c[1].metric('Monthly expected shortfall',f'{row.monthly_ES:.2%}'); c[2].metric('Diversification ratio',f'{row.diversification_ratio:.2f}')
    a=read('risk_attribution'); a=a[a.portfolio==p]
    chart(px.bar(a,x='asset',y=['weight','risk_share'],barmode='group',title='Capital weight versus volatility contribution').update_yaxes(title_text='Share of capital or risk'),True)
    sim=read('bootstrap_simulations'); chart(px.histogram(sim,x=p,nbins=60,title='10,000 simulated annual returns').update_xaxes(title_text='Simulated annual return'),percent_x=True)

    st.subheader("Historical risk profile")
    historical = [
        "observations", "CAGR", "annual_volatility",
        "monthly_VaR", "monthly_ES", "max_drawdown",
        "loss_frequency", "worst_month", "best_month",
        "diversification_ratio"
    ]
    table(
        risk.loc[[p], historical].T.rename(
            index=LABELS
        ).rename(columns={p: "Value"}).assign(
            Value=lambda d: [
                f"{v:.0f}" if k == "Observations"
                else f"{v:.2f}" if k == "Diversification ratio"
                else f"{v:.2%}"
                for k, v in d["Value"].items()
            ]
        )
    )

    st.subheader("Bootstrap distribution summary")
    distribution = [
        "p05", "median", "p95", "mean",
        "loss_probability",
        "probability_loss_over_10pct"
    ]
    table(risk.loc[[p], distribution], distribution)

    st.write(
        f"The selected portfolio has an estimated monthly "
        f"expected shortfall of {row.monthly_ES:.2%} "
        f"under the historical loss-sign convention. "
        f"This is a tail-risk estimate, not a maximum loss."
    )

    st.caption('Loss-sign convention: negative VaR is possible. IID monthly bootstrap, fixed target weights, full sample; no forecast or guarantee.')
elif page==pages[5]:
    st.header('Stress Testing')
    scenario=st.selectbox('Hypothetical scenario',list(stress.scenario.unique()))
    capital=st.number_input('Illustrative initial capital (currency units)',min_value=1.,value=1000000.,step=10000.)
    chosen=stress[stress.scenario==scenario].copy(); chosen['capital_after_shock']=capital*chosen.capital_remaining
    chart(px.bar(chosen,x='portfolio',y='portfolio_return',title=scenario),True)
    table(chosen,['portfolio_return','portfolio_loss','capital_remaining'],['capital_after_shock'])
    p=st.selectbox('Attribution portfolio',list(w.columns)); a=read('stress_attribution'); a=a[(a.scenario==scenario)&(a.portfolio==p)]
    contributions=a[list(w.index)].iloc[0].rename('contribution').rename_axis('asset').reset_index()
    chart(px.bar(contributions,x='asset',y='contribution',title='Asset contribution to portfolio shock'),True)
    shocks=read('stress_scenarios',index_col=0); table(shocks.loc[[scenario]],shocks.columns)
    st.caption('One-shot shocks at fixed initial weights. No probabilities, liquidity costs or dynamic rebalancing modeled.')
else:
    st.header('Methodology & limitations')
    st.markdown('''**Data:** nine synthetic asset proxies; 60 monthly returns.\n\n**Optimization:** annual covariance = monthly covariance × 12; GMV minimizes portfolio variance; Max Sharpe maximizes expected excess return divided by volatility. Long-only and fully invested.\n\n**Backtesting:** expanding training window; only prior observations; 24 training months and 36 test months. Costs apply to traded amounts. CAGR is geometric annual growth. Drawdown uses running peak including initial capital.\n\n**Risk:** historical monthly VaR and expected shortfall at 95%; volatility contributions are based on covariance and portfolio weights. Bootstrap resamples monthly observations independently.\n\n**Limitations:** synthetic data, short sample, assumed expected returns, no taxes or slippage, no regime-dependent bootstrap, hypothetical shocks. Static full-sample estimates are not out-of-sample results.\n\n**Reproduction:** run `python run_pipeline.py`, then `python -m unittest discover -v`, then `python -m streamlit run app.py`.''')


    st.subheader("Asset universe")
    st.table(pd.DataFrame({
        "Code": [
            "MM", "OFZ", "CORP", "INFL", "EQ",
            "GOLD", "SMID", "HY", "REAL_ESTATE"
        ],
        "Asset class": [
            "Money market",
            "Government bonds",
            "Corporate bonds",
            "Inflation-linked bonds",
            "Equities",
            "Gold",
            "Small- and mid-cap equities",
            "High-yield bonds",
            "Real estate"
        ]
    }))

    st.subheader("Metric dictionary")
    st.markdown("""
**CAGR:** geometric annualized capital growth.

**Volatility:** annualized standard deviation of monthly returns.

**Sharpe ratio:** expected excess return per unit of volatility.

**Maximum drawdown:** largest decline from a previous wealth peak.

**VaR 95%:** estimated 95th percentile of the loss distribution.

**Expected shortfall:** average loss in the worst 5% tail.

**Diversification ratio:** weighted standalone asset volatility
divided by portfolio volatility.

**Turnover:** cumulative traded amount relative to portfolio value.

**Basis point:** one hundredth of a percentage point.
    """)
