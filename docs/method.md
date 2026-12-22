# Method

## 1. What is being forecast

Let $L_t$ be the loss of the portfolio on day $t$, as a share of its value.

- **VaR at 99%** is the loss exceeded on 1 day in 100: $P(L_t > \mathrm{VaR}_t) = 0.01$.
- **ES at 97.5%** is the average loss on the worst 2.5% of days: $\mathrm{ES}_t = E[L_t \mid L_t > \mathrm{VaR}_t]$.

VaR says how often the limit breaks. ES says how bad it is when it does. The Basel III market-risk rules (FRTB) moved capital from VaR to ES at 97.5%, but models are still backtested on VaR at 99%.

Every forecast for day $t$ uses data up to the close of day $t-1$.

## 2. Data

Eight funds and the VIX, daily, from 18 November 2004. Prices are adjusted for dividends and splits. The first 750 days are kept for estimation, so the test period starts in December 2007, before the worst of the financial crisis.

| Portfolio | Weights |
|---|---|
| US equity | SPY 100% |
| 60/40 | SPY 60%, IEF 40% |
| Multi-asset | SPY 25%, EFA 15%, EEM 10%, IEF 15%, TLT 10%, LQD 10%, GLD 7.5%, VNQ 7.5% |

## 3. Models

Apart from historical simulation, every model has the same form: a volatility forecast multiplied by the tail of a standardised loss.

$$\mathrm{VaR}_t = -\mu + \sigma_t \cdot q$$

**Volatility $\sigma_t$**

- *EWMA*: $\sigma_t^2 = 0.94 \cdot \sigma_{t-1}^2 + 0.06 \cdot r_{t-1}^2$ (RiskMetrics).
- *GARCH(1,1)*: $\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$. Volatility returns to a long-run level.
- *GJR-GARCH*: adds $\gamma r_{t-1}^2$ after a negative return. In equities, a fall raises volatility more than a rise does (the leverage effect).
- *LightGBM*: predicts a multiplicative correction to the EWMA variance from 11 features (volatility at several horizons, downside share, recent returns, drawdown, VIX, stress in other assets).

GARCH models are re-estimated every 5 days on up to 1,500 days. LightGBM is re-estimated every 63 days on all past data.

**Tail $q$**

- *Normal*: too thin for financial returns.
- *Student-t*: degrees of freedom estimated with the volatility.
- *Filtered historical simulation (FHS)*: empirical quantile of past standardised losses $z_s = L_s / \sigma_s$. No assumption on the shape.
- *Extreme value theory (EVT)*: a generalised Pareto distribution fitted to the 10% largest standardised losses (McNeil and Frey, 2000). With threshold $u$, shape $\xi$, scale $\beta$ and exceedance share $k/n$:

$$q_p = u + \frac{\beta}{\xi}\left[\left(\frac{1-p}{k/n}\right)^{-\xi} - 1\right], \qquad \mathrm{ES}_p = \frac{q_p + \beta - \xi u}{1 - \xi}$$

**Ensemble**: the plain average of the four models that combine changing volatility with a non-normal tail. No weights are estimated.

### Why gamma deviance for LightGBM

True volatility is never observed. Only the squared return is, and it is a very noisy measure. Patton (2011) shows that the QLIKE loss still ranks volatility forecasts correctly with such a proxy:

$$\mathrm{QLIKE} = \frac{r_t^2}{\sigma_t^2} - \log\frac{r_t^2}{\sigma_t^2} - 1$$

This is the gamma deviance up to a constant factor, so LightGBM's built-in `gamma` objective trains on the right loss directly.

## 4. Is a model right? Calibration tests

- **Kupiec (1995)**: is the number of breaches compatible with 1%? A likelihood-ratio test, chi-squared with 1 degree of freedom.
- **Christoffersen (1998)**: does a breach today make a breach tomorrow more likely? A good model has breaches that do not cluster.
- **McNeil and Frey (2000)**: when the VaR is breached, is the average loss equal to the ES? A one-sided bootstrap test.
- **Basel traffic light**: breaches over the last 250 days. Green from 0 to 4, yellow from 5 to 9, red from 10.

A high p-value means the test found no evidence against the model. It does not prove that the model is right.

## 5. Which model is better? Scoring

ES has no scoring rule of its own, but VaR and ES can be scored together (Fissler and Ziegel, 2016). I use the version of Patton, Ziegel and Chen (2019), for losses:

$$S = \frac{\max(L - \mathrm{VaR}, 0)}{(1-p) \cdot \mathrm{ES}} + \frac{\mathrm{VaR}}{\mathrm{ES}} + \log \mathrm{ES} - 1$$

- **Diebold and Mariano (1995)** tests whether two average scores differ, with a Newey-West variance because daily scores are correlated.
- **Model confidence set** (Hansen, Lunde and Nason, 2011) keeps the models that cannot be told apart from the best one at 90%. LightGBM and the ensemble are the only members on all three portfolios.

## 6. Capital

$$K_t = \sqrt{10} \cdot \max\left(\mathrm{VaR}_t, m_t \cdot \overline{\mathrm{VaR}}_{60}\right)$$

The multiplier $m_t$ goes from 3 to 4 with the number of breaches in the last 250 days. A model that is too optimistic saves capital at first, then pays for it through the multiplier. This is why historical simulation, which breaches often in a crisis and stays high long after, costs the most.

## 7. Robustness

[`results/robustness.csv`](../results/robustness.csv) compares each variant with GJR-GARCH EVT and with the ensemble.

- **Window of historical simulation** (250, 500, 750 days): fails the breach count test in every case.
- **Seed of LightGBM** (5 others): between 49 and 54 breaches, same conclusion.
- **LightGBM without the VIX**: worse than GJR-GARCH EVT on all three portfolios, with p = 0.12, 0.04 and 0.006.
- **VIX only**: breach rates pass everywhere. The difference with the ensemble is not significant on any portfolio.

The reading: the value comes from forward-looking information in option prices more than from the learning algorithm.

## References

- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*.
- Diebold, F. and Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*.
- Fissler, T. and Ziegel, J. (2016). Higher order elicitability and Osband's principle. *Annals of Statistics*.
- Glosten, L., Jagannathan, R. and Runkle, D. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*.
- Hansen, P., Lunde, A. and Nason, J. (2011). The model confidence set. *Econometrica*.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
- McNeil, A. and Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series. *Journal of Empirical Finance*.
- Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
- Patton, A., Ziegel, J. and Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and Value-at-Risk). *Journal of Econometrics*.
