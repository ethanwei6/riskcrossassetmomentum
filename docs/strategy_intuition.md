# Strategy Intuition

## Why The First Strategies Can Look Weak

A low Sharpe ratio is not surprising for the first strategy set. The initial variants were intentionally simple:

- Equal-weight buy-and-hold is mostly passive beta.
- Naive 12-month momentum treats every positive trend as equally useful.
- Asset-level volatility scaling controls risk but does not improve the signal.
- Multi-lookback momentum can add turnover and whipsaw if the trend signal is weak.

The key lesson is that volatility targeting is not alpha. It changes the risk profile of an existing signal. If the signal is noisy, volatility targeting can reduce drawdowns but it cannot magically create a high Sharpe ratio.

## Trader View Of The Problem

A trader would usually ask four questions before allocating capital:

1. Is the asset trending?
2. Is the trend strong relative to the asset's noise?
3. Are there too many weak names diluting the book?
4. Is the market in a risk-on or risk-off regime?

The improved strategies add those questions directly to the portfolio construction.

## Lessons From The First Real-Data Pass

The public ETF run showed three useful patterns:

- Multi-lookback volatility-targeted momentum was the strongest baseline.
- Hard defensive rotation reduced exposure but also gave up too much return.
- Top-trend selection helped make the signal more selective, but concentration and timing still mattered.

The next strategies therefore do not search for a lucky parameter. They keep the strongest structural idea, broad multi-horizon trend following, and add risk logic that addresses specific weaknesses:

- weak trends should receive less capital,
- correlated positions should not be treated as independent bets,
- and broad market stress should reduce exposure without forcing a full binary regime switch.

## Risk-Adjusted Top Trend Momentum

This strategy replaces a binary signal with a continuous trend-quality score:

```text
trend_score = trailing_return / realized_volatility
```

Intuition:

- A 10% trailing return with 8% volatility is a cleaner trend than a 10% trailing return with 30% volatility.
- Weak positive trends should not receive the same capital as strong, smooth trends.
- Keeping only the top `N` signals avoids filling the portfolio with marginal positions.

This is closer to how a trader thinks: capital goes to the best risk-adjusted opportunities, not every asset that barely passes zero.

## Quality-Weighted Multi-Lookback Momentum

This strategy keeps the best-performing baseline idea: 3/6/12-month momentum confirmation.

The change is that signal strength now matters:

```text
quality_weighted_signal = multi_lookback_confirmation * trend_quality
trend_quality = trailing_return / realized_volatility
```

Intuition:

- The original multi-lookback model is robust because it does not rely on one horizon.
- Its weakness is that a weak positive trend can still receive meaningful capital.
- Quality weighting keeps broad trend confirmation but lets stronger, cleaner trends matter more.

This is not curve fitting because it does not choose a new lookback after seeing results. It changes the portfolio construction rule using an economically sensible idea: return should be judged relative to noise.

## Correlation-Adjusted Quality Momentum

This strategy adds a rolling correlation penalty before weights are normalized.

The rule is:

```text
if an active asset is highly correlated with the rest of the active book:
    reduce its pre-normalized weight
```

Intuition:

- SPY, QQQ, IWM, HYG, and VNQ can all look like separate positions.
- In a selloff, they can behave like one risk-on trade.
- A trader would not want five independent-looking positions that all lose for the same reason.

This model tries to keep the signal while reducing hidden concentration.

## Market-Stress-Throttled Quality Momentum

Hard defensive rotation underperformed because it can switch too aggressively. The market-stress throttle is softer.

It cuts exposure only when two conditions are true:

```text
SPY is below its long lookback trend
and
fast SPY volatility is elevated versus slow SPY volatility
```

Intuition:

- A market below trend is weak.
- A market below trend with rising volatility is more dangerous.
- The response should be partial deleveraging, not necessarily a full move into defensive assets.

This is closer to discretionary risk management: keep the strategy, but reduce size when the tape is hostile.

## Defensive Rotation Top Trends

This strategy splits the universe into:

```text
risk assets: SPY, QQQ, IWM, EFA, EEM, VNQ, HYG
defensive assets: TLT, IEF, SHY, GLD, UUP, LQD
```

It first checks whether the risky sleeve has a positive aggregate trend. If risk assets are trending up, the strategy owns the strongest risk-asset trends. If the risky sleeve is trending down, it rotates into the strongest defensive trends.

Intuition:

- A broad breakdown in equities/credit is not just a signal on one ETF.
- It is a regime signal.
- In a risk-off tape, the book should not keep forcing capital into weak risky assets simply because a few names are slightly positive.

## Volatility-Throttled Defensive Rotation

This strategy adds a second risk-control layer:

```text
if fast_strategy_volatility > threshold * slow_strategy_volatility:
    cut leverage
```

Intuition:

- Rolling volatility targeting can react slowly.
- When short-term volatility jumps, waiting for a 63-day estimate to catch up can leave the book too exposed.
- A volatility shock throttle is a practical circuit breaker.

This is not a prediction model. It is a risk response.

## What Improved Does Not Mean

Improved does not mean the strategy is guaranteed to have a high Sharpe ratio. The correct standard is:

- better drawdown behavior,
- cleaner exposure,
- less capital in marginal signals,
- clearer regime behavior,
- and robustness across parameter choices.

A high Sharpe on one demo run would not be enough. The strategy should be tested on public adjusted prices, with transaction costs, across many regimes.
