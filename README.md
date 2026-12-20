# Portfolio Optimization & Risk Analytics

Quantitative Finance | Portfolio Research | Risk Analytics

An end-to-end quantitative finance research project extending an academic portfolio management case into a reproducible analytical application.

The project combines portfolio optimization, walk-forward backtesting, transaction cost analysis, risk attribution, historical bootstrap simulation and interactive financial reporting.

> All public results are based on synthetic data and do not represent actual investment performance.

## Research Objectives

- Analyze risk and return across nine asset classes.
- Construct and compare optimized portfolios.
- Evaluate strategies using walk-forward backtesting.
- Quantify transaction costs and rebalancing effects.
- Identify sources of portfolio risk.
- Assess resilience under hypothetical market shocks.

## Key Findings

| Indicator | Result |
|---|---:|
| GMV modeled volatility reduction versus Case | 18.22% |
| Maximum Sharpe portfolio expected return | 16.11% |
| Maximum Sharpe portfolio annual volatility | 6.85% |
| Highest baseline net backtest CAGR | 17.32% |
| Worst modeled stress return | -25.57% |
| Bootstrap simulations | 30,000 |
| Transaction cost sensitivity scenarios | 72 |
| Portfolio stress scenario combinations | 18 |

### Financial Interpretation

- Minimum variance optimization reduces modeled volatility relative to the original case allocation.
- The maximum Sharpe portfolio achieves higher modeled expected returns but concentrates capital in fewer assets.
- Equal weighting achieves the highest net CAGR among the three baseline backtested strategies.
- Lower modeled volatility does not guarantee superior realized performance.
- Transaction costs reduce net returns.
- Capital allocation and risk contribution can differ substantially.
- Stress testing reveals vulnerabilities beyond standard volatility measures.

All findings are conditional on synthetic data and modeling assumptions.

## Data

- Nine synthetic asset proxies.
- 60 monthly return observations.
- Asset-level expected return assumptions.
- Original case portfolio allocation.
- Six hypothetical stress scenarios.

The original academic dataset and Excel model are retained locally because redistribution rights have not been independently verified.

## Analytical Methodology

### Asset Analytics

CAGR, annualized volatility, maximum drawdown, historical VaR, expected shortfall, correlation and covariance analysis.

### Portfolio Optimization

Constrained Markowitz optimization using SciPy.

- Original Case portfolio.
- Risky Global Minimum Variance portfolio.
- Risky Maximum Sharpe portfolio.
- 30 efficient frontier points.
- Long-only and fully invested constraints.
- Money market excluded from risky optimization.
- Assumed annual risk-free rate: 14.06%.

### Walk-Forward Backtesting

Three strategies: expanding-window GMV, equal weighting and money market benchmark.

- 24-month initial estimation window.
- 36-month evaluation period.
- Prior observations only.
- Monthly baseline rebalancing.
- Baseline commission of 10 basis points.
- Initial purchase costs included.
- Gross and net performance comparison.

### Transaction Cost Sensitivity

72 combinations across three strategies, four rebalancing frequencies and six commission levels.

Rebalancing intervals: 1, 3, 6 and 12 months.

Commission levels: 0, 5, 10, 25, 50 and 100 bps.

### Risk Analytics

- Historical monthly VaR at 95% confidence.
- Expected Shortfall / CVaR.
- Asset-level volatility contribution.
- Diversification ratio.
- Loss frequency and drawdown.
- Historical bootstrap return distributions.

Independent monthly resampling generates 10,000 annual return simulations per static portfolio.

### Stress Testing

Six hypothetical scenarios:

- Equity crash.
- Credit crisis.
- Interest rate shock.
- Inflation shock.
- Gold correction.
- Combined crisis.

Analysis includes portfolio losses, remaining capital and asset-level shock attribution.

## Interactive Dashboard

### Executive Overview

Financial KPIs and performance comparison.

![Executive Overview](docs/screenshots/01_executive_overview.png)

### Asset Analytics

Asset statistics, correlation matrix and risk-return comparison.

![Asset Analytics](docs/screenshots/02_asset_analytics.png)

### Portfolio Optimization

Portfolio allocations and efficient frontier.

![Portfolio Optimization](docs/screenshots/03_portfolio_optimization.png)

### Backtesting

Wealth, drawdowns and transaction cost sensitivity.

![Backtesting](docs/screenshots/04_backtesting.png)

### Risk Analytics

VaR, expected shortfall, risk contributions and bootstrap distributions.

![Risk Analytics](docs/screenshots/05_risk_analytics.png)

### Stress Testing

Interactive scenarios, capital impact and shock attribution.

![Stress Testing](docs/screenshots/06_stress_testing.png)

### Methodology

Research assumptions and limitations.

![Methodology](docs/screenshots/07_methodology.png)

## Research Notebook

- [Jupyter Notebook](notebooks/Portfolio_Optimization_Research.ipynb)
- [HTML Research Report](notebooks/Portfolio_Optimization_Research.html)

## Technology Stack

| Technology | Application |
|---|---|
| Python | Analytical pipeline |
| pandas | Data processing |
| NumPy | Numerical analysis and simulation |
| SciPy | Constrained optimization |
| Plotly | Financial visualization |
| Streamlit | Interactive dashboard |
| Jupyter | Research documentation |
| unittest | Automated quality assurance |
| Git | Version control |

## Project Architecture

| Module | Purpose |
|---|---|
| generate_demo.py | Synthetic data generation |
| data_validation.py | Input quality checks |
| analysis.py | Financial analytics |
| optimization.py | Portfolio optimization |
| backtesting.py | Walk-forward evaluation |
| backtest_sensitivity.py | Cost sensitivity |
| risk_analytics.py | Risk measurement |
| stress_testing.py | Scenario analysis |
| run_pipeline.py | Integrated pipeline |
| app.py | Interactive dashboard |
| test_dashboard.py | Interface tests |
| tests/ | Analytical and integration tests |
| notebooks/ | Research notebook and HTML report |
| docs/screenshots/ | Dashboard documentation |
| data/ | Locally generated data |
| reports/ | Locally generated reports |

## Testing and Quality Assurance

| Validation | Latest local result |
|---|---:|
| Analytical and integration tests | 76/76 |
| Dashboard test cases | 2/2 |
| Full test suite in a fresh environment | 78/78 |
| Notebook execution in a fresh environment | PASS |
| Report reproducibility checks | 20/20 |

Tests cover input quality, optimization constraints, efficient frontier consistency, backtesting, transaction costs, risk attribution, bootstrap simulation, stress testing and dashboard interactions.

These results describe local validation runs, not independent certification or production readiness.

## Installation and Reproduction

Validated environment: Python 3.14.7 on macOS.
Direct dependency versions are pinned in requirements.txt.
Other Python versions and operating systems have not been independently tested.

Clone the repository:

    git clone https://github.com/emma-petrosyan407/portfolio-optimization.git
    cd portfolio-optimization

Create a virtual environment:

    python -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

Generate synthetic data:

    python generate_demo.py

Run the analytical pipeline:

    python run_pipeline.py

Run automated tests:

    python -m unittest discover -v

Launch the dashboard:

    python -m streamlit run app.py

Open the local URL displayed in the terminal.

## Research Limitations

- Synthetic data rather than actual market quotations.
- Relatively short observation period.
- Assumed expected returns and risk-free rate.
- Static portfolios use full-sample estimates.
- Static statistics are not out-of-sample results.
- Bootstrap sampling does not preserve temporal dependence.
- Historical VaR is sensitive to sample size.
- Stress scenarios have no assigned probabilities.
- Simplified transaction costs.
- No taxes, slippage or liquidity constraints.
- Sensitivity analysis does not independently validate the best historical parameter combination.

This project is intended for educational and analytical demonstration purposes.

## Author

Emma Petrosyan

Faculty of Economics, Lomonosov Moscow State University
