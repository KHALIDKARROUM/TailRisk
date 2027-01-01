# Method

## 1. What is being forecast

Let $L_t$ be the loss of the position on day $t$, as a share of its value.

- **VaR at 99%** is the loss exceeded on 1 day in 100: $P(L_t > \mathrm{VaR}_t) = 0.01$.
- **ES at 97.5%** is the average loss on the worst 2.5% of days: $\mathrm{ES}_t = E[L_t \mid L_t > \mathrm{VaR}_t]$.

VaR says how often the limit breaks. ES says how bad it is when it does. The Basel III market-risk rules (FRTB) moved capital from VaR to ES at 97.5%, but models are still backtested on VaR at 99%.

Every forecast for day $t$ uses data up to the evening of day $t-1$.

## 2. Data

Everything Moroccan is measured in dirhams, on the days with an official dirham rate, from 13 December 2004. The first 750 days are kept for estimation, so the test starts in November 2007, before the worst of the financial crisis.

| Risk | Position | Daily gain |
|---|---|---|
| Dollar bill | owes dollars | $-\Delta e / e$, with $e$ the dirhams per dollar |
| Oil bill | has to buy Brent | $-\Delta (b e) / (b e)$, with $b$ the dollars per barrel |
| Maroc Telecom | holds the shares | $\dfrac{P_t f_t + D_t}{P_{t-1} f_{t-1}} - 1$, with $P$ the price in euros, $f$ the dirhams per euro and $D$ the dividend in dirhams |
| US equity (reference) | holds SPY | total return in dollars |

- **A bill is a position of -1**: it loses exactly what the price gains. This matters for the models, because the dangerous side of oil is a rise, not a fall.
- **Holidays**: when another market is closed, its last price is carried forward, never backward.
- **Dividends** are the amounts in dirhams that Maroc Telecom paid, on the first day the share traded in Paris without them. The dates were checked against the price: it falls on that day.
- **Spot Brent** really did fall by 47% and rise by 51% on 21 and 22 April 2020. These days are kept. Any other one-day move above 35% (60% for Brent) stops the program.
- **Choice of the dirham source.** The dirham is managed against a basket of euros and dollars, so the dollar rate should follow EUR/USD. For the Bank of Italy's rate, EUR/USD explains 78% of the daily moves before April 2015 and 27% since November 2020. For Yahoo's rate: 2% and 1%.
- **The copy of the rates.** When the Bank of Italy's server is down, its rates are read from Frankfurter, restricted to the Bank of Italy. From November 2007 to December 2026 the copy has every day of the published test and no other, and the daily moves of the dollar differ by 1.5 basis points at most. Bank Al-Maghrib's rates, also on Frankfurter, are not used: their daily moves have a correlation of only 0.82 with these, so they would change the results.
- **A slow rate.** The recent 27% is partly a matter of timing. Over 20 days, EUR/USD explains 74% of the moves, and two daily moves in a row have a correlation of 0.29. The rate therefore spreads some shocks over two days, which slightly understates the risk of a single day.
- **Euro rate.** It is noisier from day to day than the dollar rate (two moves in a row have a correlation of -0.43 before April 2015 and -0.17 since November 2020). It is used only to convert Maroc Telecom, whose own moves are much larger.

## 3. Models

Apart from historical simulation, every model has the same form: a volatility forecast multiplied by the tail of a standardised loss.

$$\mathrm{VaR}_t = -\mu + \sigma_t \cdot q$$

**Volatility $\sigma_t$**

- *EWMA*: $\sigma_t^2 = 0.94 \cdot \sigma_{t-1}^2 + 0.06 \cdot r_{t-1}^2$ (RiskMetrics).
- *GARCH(1,1)*: $\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$. Volatility returns to a long-run level.
- *GJR-GARCH*: adds $\gamma r_{t-1}^2$ after a negative return. In equities, a fall raises volatility more than a rise does (the leverage effect). Here $r$ is the gain of the position, so for a bill the "fall" is a rise in price.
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
- **Model confidence set** (Hansen, Lunde and Nason, 2011) keeps the models that cannot be told apart from the best one at 90%. The ensemble and LightGBM stay in the set on all four risks.

## 6. Capital

$$K_t = \sqrt{10} \cdot \max\left(\mathrm{VaR}_t, m_t \cdot \overline{\mathrm{VaR}}_{60}\right)$$

The multiplier $m_t$ goes from 3 to 4 with the number of breaches in the last 250 days. A model that is too optimistic saves capital at first, then pays for it through the multiplier. This is why historical simulation, which breaches often in a crisis and stays high long after, costs the most.

## 7. Robustness

[`results/robustness.csv`](../results/robustness.csv) compares each variant with GJR-GARCH EVT and with the ensemble.

- **VIX only**: tied with the ensemble in the US (p = 0.40), worse on the dollar (p = 0.003), on oil and on Maroc Telecom (p < 0.001).
- **LightGBM without the VIX**: in the US, it goes from level with the ensemble (p = 0.86) to clearly worse (p < 0.001). In Morocco, its gap to the ensemble is about the same with the VIX (p = 0.09 for the dollar, 0.14 for oil, 0.03 for Maroc Telecom) and without it (p = 0.12, 0.15 and 0.05), another sign that the VIX says less there.
- **VIX one day older**: the VIX closes a few hours after the dirham rate is fixed, which could help the models that use it. With the VIX of the day before, the ensemble breaks its limit 52 times for the dollar, 48 for oil and 52 for Maroc Telecom, and its score does not change significantly (p = 0.70, 0.62 and 0.97).
- **Seed of LightGBM** (5 others): between 52 and 54 breaches for the dollar, 60 and 62 for oil, 62 and 67 for Maroc Telecom. It never scores better than GJR-GARCH EVT on a Moroccan risk.
- **Window of historical simulation** (250, 500, 750 days): worse than the ensemble in every case (p < 0.01).

The reading: volatility models that learn from the asset's own past carry over from one market to another. A shortcut that relies on American option prices does not.

## 8. Risk over 30 and 90 days

30 and 90 calendar days are 21 and 63 trading days. The position is set on the first day and left alone.

In a mix, each asset has its own model. All of them replay the same past days, path by path, which keeps the way they move together, and their losses are added at the end. Simulating the mix as one basket would reset its weights every day and hide a part of its large losses.

`tailrisk horizons` only tests positions in one asset. Three mixes were checked apart, from 2007 to 2026: 40% dollar and 60% oil (bills), half dollar bill and half Maroc Telecom shares, and 20% dollar, 50% oil (bills) and 30% Maroc Telecom shares. The 99% limit was broken 1.2% to 1.3% of the time over 30 days and 0.8% to 1.5% over 90 days, and none fails the test below. This is not a proof that the method is better than one basket: the basket also passes, and the gap between their scores could be luck (p = 0.29 or more). It is used because it measures the position as it is held.

**Three methods**

- *Square root of time*: the one-day limit of the ensemble, multiplied by $\sqrt{21}$ or $\sqrt{63}$. This is the Basel shortcut, and the reference to beat.
- *Historical simulation*: quantiles of the past periods of the same length, over up to 1,500 days.
- *GJR-GARCH paths*: 10,000 price paths for each day. Past standardised shocks are drawn ten days in a row and go through the GJR-GARCH recursion, so volatility moves along each path. Returns are in logs, so prices compound. The model is re-estimated every 21 days and no trend is assumed.

**What was fixed first.** The length of the blocks was chosen on US equity only, among 1, 5, 10 and 21 days: 10 had the best score at both horizons. The Moroccan risks were then run once, and nothing was changed after that.

**A test for periods that overlap.** One period starts each day, so neighbours share most of their days and breaches come in long runs. The Kupiec test would reject good models. The number of breaches is compared with 4,000 simulated markets in which the limit is right. Checked on 400 other simulated GJR-GARCH markets with perfect limits, the test rejects 4% to 5% of them at the 5% level, as it should. The Diebold-Mariano variance counts correlations up to twice the length of the period.

**Why the dollar fails.** If daily moves were independent, the variance over 63 days would be 63 times the variance of one day. It is 1.44 times more for the dollar, against 1.03 for oil, 0.71 for Maroc Telecom and 0.65 for US equity. Blocks of ten days keep a part of these trends, not all: most breaches come from the long rises of 2008, 2014, 2022 and 2026. Longer blocks might help the dollar, but choosing them now, after seeing this result, would make the test meaningless.

These results use the copy of the Bank of Italy's rates ([section 2](#2-data)) and stop on 21 December 2026, a few days later than the one-day tables.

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
