# TailRisk

[![CI](https://github.com/KHALIDKARROUM/TailRisk/actions/workflows/ci.yml/badge.svg)](https://github.com/KHALIDKARROUM/TailRisk/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**A Moroccan company pays for oil in dollars and earns dirhams. How much could it lose tomorrow, and which risk model should it believe?** [See the live dashboard](https://khalidkarroum.github.io/TailRisk/).

Most risk models are built and tested on Wall Street. TailRisk tests eight of them on Moroccan risks, in dirhams, over 4,885 days from November 2007 to December 2026:

- **Dollar bill**: a company has to pay in dollars, and loses when the dollar rises against the dirham.
- **Oil bill**: a company has to buy Brent oil, and loses when its price rises in dirhams.
- **Maroc Telecom**: an investor holds the shares, dividends included.

US equity is kept as a reference, to see what carries over from New York to Casablanca and what does not.

![Loss limits of historical simulation and the ensemble for the oil bill in 2020 and the dollar bill in 2022](docs/img/crises.png)

## Main results

Each model sets a daily loss limit (Value-at-Risk at 99%) that should be broken on 1 day in 100, so about 49 times. Number of times it really was:

| Model | Dollar bill | Oil bill | Maroc Telecom | US equity |
|---|---:|---:|---:|---:|
| Historical simulation | 63 | 72 ✗ | 71 ✗ | 77 ✗ |
| RiskMetrics EWMA | 99 ✗ | 86 ✗ | 99 ✗ | 111 ✗ |
| GARCH, normal | 84 ✗ | 75 ✗ | 83 ✗ | 107 ✗ |
| GJR-GARCH, Student-t | 66 ✗ | 45 | 42 | 68 ✗ |
| GJR-GARCH, filtered HS | 59 | 60 | 65 ✗ | 57 |
| GJR-GARCH, EVT tail | 53 | 54 | 54 | 44 |
| LightGBM volatility, filtered HS | 52 | 63 | 64 ✗ | 50 |
| **Ensemble** | **54** | **51** | **51** | **50** |

✗: too many to be bad luck (Kupiec test, 5% level).

1. **A Wall Street shortcut does not carry over.** In the US, simply using yesterday's VIX as the volatility forecast scores about as well as the ensemble (p = 0.40). On the three Moroccan risks it scores clearly worse (p = 0.003 for the dollar, below 0.001 for oil and Maroc Telecom). The VIX is built from S&P 500 options, so it says less about risks born elsewhere.
2. **Averaging four models is the safest choice.** The ensemble has the best average score on all three Moroccan risks. It beats historical simulation, the method many banks use, on each of them (p < 0.001), and needs 8%, 19% and 6% less capital. On the dollar, its small lead over the GJR-GARCH models could still be luck (p between 0.16 and 0.24).
3. **The old method is slowest when it matters.** In 2022 the dollar went from 9.25 to 11.06 dirhams. Historical simulation broke its limit 12 times that year, against 3 for the ensemble and 2.6 expected.
4. **Machine learning did not win.** On the Moroccan risks, LightGBM never scores better than GJR-GARCH with an EVT tail, whatever the random seed.

![Breach rate of each model on the four risks](docs/img/breach_rates.png)

Full tables: [summary](results/summary.csv), [crises](results/crises.csv), [pairwise tests](results/pairwise.csv), [robustness](results/robustness.csv).

## Dashboard

**[Open the live dashboard](https://khalidkarroum.github.io/TailRisk/)** to compare any model with historical simulation, by risk and by crisis. It is a single file with no server and no dependencies ([`docs/index.html`](docs/index.html)).

## The data, and what I refused to use

| Series | Source |
|---|---|
| Dollar and euro in dirhams | Bank of Italy, official daily rates |
| Brent spot price | US Energy Information Administration, through FRED |
| Maroc Telecom (Paris listing), US funds, VIX | Yahoo Finance |

- **Yahoo's dirham rates are mostly noise.** The daily moves of its dollar rate have a standard deviation of 1.6%, against 0.4% for the official rate, and they do not follow the euro-dollar rate ([details](docs/method.md#2-data)).
- **Yahoo's Maroc Telecom dividends are wrong twice.** It converts every past dividend at today's euro rate, so its history changes every day. Since 2021, it also dates them two trading days before the price really falls, which creates a false gain and then a false loss. The code uses the real amounts in dirhams and the real dates ([list](src/tailrisk/data.py)), and [tests](tests/test_data.py) cover them.
- **No Casablanca Stock Exchange prices.** Only three years are free, older data is sold, and the terms forbid republishing. A 19-year test on the MASI needs a licence.

### When a source is down

- **Dirham rates**: if the Bank of Italy does not answer, the code reads a copy of the same rates from [Frankfurter](https://frankfurter.dev/) and says so. The copy has the same days, and its daily moves differ by 0.015% at most, because of rounding ([details](docs/method.md#2-data)). Rebuilt with the copy and four more days of data, the ensemble still has the best score on the three Moroccan risks. Counts move by up to three breaches, and historical simulation now fails the Kupiec test on the dollar (p = 0.038, against 0.051).
- **Brent and Yahoo**: there is no second source. The prices saved earlier are kept, and `tailrisk data` says which source failed and ends with an error.
- Each market is saved on its own, so a problem in Morocco does not block the US reference, and the reverse.

## Quick start

```bash
git clone https://github.com/KHALIDKARROUM/TailRisk.git
cd TailRisk
pip install -e ".[dev]"

tailrisk data          # download prices (one or two minutes)
tailrisk today dollar_bill --value 1000000
```

```text
Risk for the next trading day, data to 2026-12-15
Position value 1,000,000 MAD

                          VaR 99% VaR 97.5% ES 97.5%
GJR-GARCH, Student-t        9,340     7,405    9,604
GJR-GARCH, filtered HS      9,061     7,541    9,289
GJR-GARCH, EVT tail         9,042     7,263    9,258
LightGBM vol, filtered HS   9,590     7,903    9,985
Ensemble                    9,258     7,528    9,534

The same position in past crises
                          Total gain Worst point Worst day
Global financial crisis        -4.1%      -14.7%     -3.3%
Euro crisis, US downgrade      -9.6%       -9.9%     -1.8%
COVID-19 crash                 -0.9%       -6.9%     -1.4%
Inflation and rate shock      -13.0%      -19.5%     -1.5%
Tariff shock                    9.4%        0.0%     -0.7%
```

In this example, a company that owes one million dirhams' worth of dollars has about 1 chance in 100 of paying over 9,258 dirhams more after one day.

`oil_bill`, `maroc_telecom` and `us_equity` work too, and so does a mix such as `"USD=-0.4,BRENT=-0.6"`. A negative weight is a bill to pay.

To reproduce the study (about three minutes on 12 cores):

```bash
tailrisk data --end 2026-12-22
tailrisk backtest
tailrisk robustness
tailrisk report
```

The same data always gives the same results. LightGBM is sensitive, though: when Yahoo revises its past data by a tiny amount, LightGBM counts have moved by up to five breaches between two runs, and those of the ensemble by one. The conclusions did not change. On Windows, clone into a short path: LightGBM fails to load when its path exceeds 260 characters.

## How it works

| Module | Role |
|---|---|
| [`sources.py`](src/tailrisk/sources.py) | Downloads from the Bank of Italy (or its copy), FRED and Yahoo |
| [`data.py`](src/tailrisk/data.py) | The four risks, conversion to dirhams, data checks |
| [`garch.py`](src/tailrisk/garch.py) | GJR-GARCH maximum likelihood, written from scratch and checked against the `arch` package |
| [`tails.py`](src/tailrisk/tails.py) | Normal, Student-t, empirical and generalised Pareto tails |
| [`models.py`](src/tailrisk/models.py) | The eight forecasters |
| [`backtest.py`](src/tailrisk/backtest.py) | Parallel walk-forward (about 7,800 GARCH fits) |
| [`evaluation.py`](src/tailrisk/evaluation.py) | Kupiec, Christoffersen, McNeil-Frey, Diebold-Mariano, model confidence set, Basel capital |
| [`robustness.py`](src/tailrisk/robustness.py) | Other seeds, windows and inputs |
| [`snapshot.py`](src/tailrisk/snapshot.py) | Next-day risk, risk contributions, cost of past crises |

Three choices I would defend in a review:

- **No look-ahead, and a test that proves it.** The [test](tests/test_no_lookahead.py) replaces the future with a fake market and checks that every earlier forecast stays bit-identical, for all eight models.
- **The right loss for the machine-learning model.** LightGBM is trained with gamma deviance on squared returns, which is the QLIKE loss used to compare volatility forecasts. It starts from the EWMA variance and only learns a correction.
- **Out-of-sample residuals.** The tail of the LightGBM model comes from residuals it never trained on. In-sample residuals would understate the risk.

The formulas and references are in [docs/method.md](docs/method.md).

## Limits

- **Maroc Telecom's Paris price is thin.** The median day went from about 119,000 shares traded in 2005 to 60 in 2026, and since 2024 the price has not moved on half of the days. Since 2022 the ensemble has broken its limit 18 times for 12.7 expected. The Casablanca price would be a better measure.
- **The official dollar rate reacts slowly.** Since November 2020, the moves of two days in a row have a correlation of 0.29: part of a shock only shows the next day. One-day dollar risk is probably a little understated.
- **Breaches still cluster** for the dollar and the oil bill. The ensemble fails the independence test on both (p = 0.02 on both), and in the 2008 crisis it broke the dollar limit 11 times for 4 expected.
- The official Brent series is published a few days late, so `tailrisk today` can be up to a week behind on Moroccan risks.
- Bills are measured without the hedges, stocks or price clauses a real company may have.
- The VIX-only rule was first added as a check on US data, after seeing the main results. The models, the ensemble and their settings were fixed on US data and were not changed for Morocco.
- Capital follows the Basel 2.5 VaR formula in a simplified form (daily multiplier, square-root-of-time scaling, no stressed VaR).
- Prices are not included in this repository.

This is educational research, not investment advice.
