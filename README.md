# TailRisk

[![CI](https://github.com/KHALIDKARROUM/TailRisk/actions/workflows/ci.yml/badge.svg)](https://github.com/KHALIDKARROUM/TailRisk/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**How much could a portfolio lose tomorrow, and which model should you believe?** [See the live dashboard](https://khalidkarroum.github.io/TailRisk/).

Banks answer with two numbers: Value-at-Risk (VaR) and Expected Shortfall (ES). TailRisk forecasts both with eight models, from the simple method many banks use to GARCH, extreme value theory and gradient boosting. Each model is then tested on 4,806 trading days it had not seen, from December 2007 to December 2026, with the statistical tests used in model validation.

![Loss limits of historical simulation and the ensemble in 2008 and 2020](docs/img/crises.png)

## Main results

A 99% VaR should be breached on about 48 of the 4,806 days.

| US equity portfolio | Breaches | Breach count test | Clustering test | Days in Basel red zone | Average capital |
|---|---:|:---:|:---:|---:|---:|
| Historical simulation | 77 | fails | fails | 10.7% | 35.0% |
| RiskMetrics EWMA | 111 | fails | fails | 7.9% | 26.4% |
| GARCH, normal | 107 | fails | passes | 2.8% | 25.9% |
| GJR-GARCH, Student-t | 68 | fails | passes | 0% | 26.2% |
| GJR-GARCH, filtered HS | 57 | passes | passes | 0% | 27.4% |
| GJR-GARCH, EVT tail | 44 | passes | passes | 0% | 28.3% |
| LightGBM volatility, filtered HS | 50 | passes | passes | 0% | 28.2% |
| **Ensemble** | **51** | passes | passes | 0% | 27.5% |

1. **Historical simulation is both riskier and more expensive.** It reacts too slowly, so its breaches come together in crises. On the three portfolios, the ensemble needs 19% to 23% less capital and never enters the Basel red zone.
2. **Tails matter as much as volatility.** EWMA and GARCH with normal tails follow volatility well but have the most breaches of all.
3. **Machine learning alone did not win.** Without the VIX as an input, LightGBM scores worse than GJR-GARCH with an EVT tail on all three portfolios (significantly on two). With the VIX, the two are statistically tied.
4. **A very simple rule is hard to beat.** Taking yesterday's VIX as the volatility forecast, with no volatility model at all, is statistically tied with the ensemble (p = 0.40, 0.30 and 0.71).

![Breach rate of each model on three portfolios](docs/img/breach_rates.png)

Full tables: [summary](results/summary.csv), [crises](results/crises.csv), [pairwise tests](results/pairwise.csv), [robustness](results/robustness.csv).

## Dashboard

**[Open the live dashboard](https://khalidkarroum.github.io/TailRisk/)** to compare any model with historical simulation, by portfolio and by crisis. It is a single file with no server and no dependencies ([`docs/index.html`](docs/index.html)).

## Quick start

```bash
git clone https://github.com/KHALIDKARROUM/TailRisk.git
cd TailRisk
pip install -e ".[dev]"

tailrisk data          # download prices (a few seconds)
tailrisk today --weights SPY=0.6,TLT=0.3,GLD=0.1 --value 1000000
```

```text
                          VaR 99% VaR 97.5% ES 97.5%
GJR-GARCH, Student-t       21,392    17,148   21,845
GJR-GARCH, filtered HS     22,876    18,703   23,517
GJR-GARCH, EVT tail        23,121    18,355   23,401
LightGBM vol, filtered HS  20,743    16,727   21,163
Ensemble                   22,033    17,733   22,481

Where the risk comes from
SPY    95.2%
GLD    11.1%
TLT    -6.2%
```

In this example, equities are 60% of the money but 95% of the risk.

To reproduce the study (about two minutes on 12 cores):

```bash
tailrisk data --end 2026-12-22
tailrisk backtest
tailrisk robustness
tailrisk report
```

On Windows, clone into a short path. LightGBM fails to load when its path exceeds 260 characters.

## How it works

| Module | Role |
|---|---|
| [`garch.py`](src/tailrisk/garch.py) | GJR-GARCH maximum likelihood, written from scratch and checked against the `arch` package |
| [`tails.py`](src/tailrisk/tails.py) | Normal, Student-t, empirical and generalised Pareto tails |
| [`models.py`](src/tailrisk/models.py) | The eight forecasters |
| [`backtest.py`](src/tailrisk/backtest.py) | Parallel walk-forward (about 5,800 GARCH fits) |
| [`evaluation.py`](src/tailrisk/evaluation.py) | Kupiec, Christoffersen, McNeil-Frey, Diebold-Mariano, model confidence set, Basel capital |
| [`robustness.py`](src/tailrisk/robustness.py) | Other seeds, windows and inputs |
| [`snapshot.py`](src/tailrisk/snapshot.py) | Next-day risk, risk contributions, crisis replay |

Three choices I would defend in a review:

- **No look-ahead, and a test that proves it.** The [test](tests/test_no_lookahead.py) replaces the future with a fake market and checks that every earlier forecast stays bit-identical, for all eight models.
- **The right loss for the machine-learning model.** LightGBM is trained with gamma deviance on squared returns, which is the QLIKE loss used to compare volatility forecasts. It starts from the EWMA variance and only learns a correction.
- **Out-of-sample residuals.** The tail of the LightGBM model comes from residuals it never trained on. In-sample residuals would understate the risk.

The formulas and references are in [docs/method.md](docs/method.md).

## Limits

- On the multi-asset portfolio, breaches still cluster for every model. None of them passes the independence test there.
- The VIX-only rule was added after seeing the main results, as a check. The ensemble and the LightGBM settings were fixed before the full backtest and not tuned afterwards.
- The eight funds were chosen today among funds that still exist, and weights are rebalanced daily without costs.
- Capital follows the Basel 2.5 VaR formula in a simplified form (daily multiplier, square-root-of-time scaling, no stressed VaR).
- Prices come from Yahoo Finance and are not included in this repository.

This is educational research, not investment advice.
