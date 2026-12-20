import streamlit as st
import numpy as np
import pandas as pd
from analysis import load, metrics, ROOT
st.set_page_config(page_title='Portfolio research',layout='wide')
import streamlit as st
st.sidebar.warning("SYNTHETIC DEMO DATA")
st.title('Portfolio optimization & risk analytics')
st.caption('Academic case proxies | Nov 2021–Nov 2026 | source not independently verified')
r,a=load(); x=r[a.index]
page=st.sidebar.radio('Research',['Overview','Optimization','Backtest','Risk simulator'])
if page=='Overview':
 st.line_chart((1+r).cumprod());st.dataframe(pd.read_csv(ROOT/'reports/asset_metrics.csv',index_col=0))
elif page=='Optimization':
 st.dataframe(pd.read_csv(ROOT/'reports/weights.csv',index_col=0));st.dataframe(pd.read_csv(ROOT/'reports/portfolio_metrics.csv',index_col=0));st.scatter_chart(pd.read_csv(ROOT/'reports/frontier.csv'),x='volatility',y='return')
elif page=='Backtest':
 b=pd.read_csv(ROOT/'reports/backtest_returns.csv',index_col=0,parse_dates=True);st.line_chart((1+b).cumprod());st.dataframe(pd.read_csv(ROOT/'reports/backtest_metrics.csv',index_col=0))
else:
 raw=np.array([st.sidebar.slider(k,0,100,int(round(v*100))) for k,v in a.case_weight.items()]);
 if raw.sum()==0:st.warning('Choose positive weights');st.stop()
 w=raw/raw.sum();p=x@w;st.dataframe(pd.Series(w,index=x.columns,name='Normalized weight'));st.dataframe(pd.Series(metrics(p),name='Historical metrics'));st.line_chart((1+p).cumprod());rng=np.random.default_rng(42);t=np.prod(1+rng.choice(p,size=(10000,12)),axis=1)-1;st.write('12-month bootstrap percentiles',dict(zip(['5%','50%','95%'],np.quantile(t,[.05,.5,.95]))))
