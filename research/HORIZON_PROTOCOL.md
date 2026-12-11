# Horizon research protocol (research only)

## Verified starting sources (abstract/data documentation reviewed)
- Asness, Moskowitz, Pedersen (2013), Value and Momentum Everywhere: https://www.aqr.com/Insights/Research/Journal-Article/Value-and-Momentum-Everywhere — test value and momentum separately and jointly; no claim of short-horizon profitability.
- Ilmanen et al. (2021), How Do Factor Premia Vary Over Time? https://www.aqr.com/insights/research/journal-article/how-do-factor-premia-vary-over-time-a-century-of-evidence — reported out-of-sample premia deterioration; require untouched evaluation.
- Bailey et al., Probability of Backtest Overfitting: https://escholarship.org/uc/item/4w1110bb — record every trial and assess selection bias; ordinary holdout alone is insufficient.
- Kenneth French Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html — daily factor benchmarks; archive revisions and data vintages.

## Reading backlog (not yet reviewed in full)
Graham, Damodaran, O'Neil, Minervini, Murphy, Chan, Lopez de Prado, Carver, Harris, Ilmanen. Expand to 30–50 papers and 10–15 books with source access, page references, hypotheses, limitations and replication status. Proprietary fund algorithms are not available.

## Preregistered first experiments
Trading-session horizons 1, 3, 10, 15, 21, 63; fixed signal after close, next-session open entry, exit close at horizon. Compare short-term reversal, medium-term relative momentum, longer-term momentum and equal-weight/random eligible baselines. These are hypotheses, not proven strategies. Fundamental quality/value and earnings/news experiments require point-in-time filing/publication timestamps; do not backfill today's data. Include delisted stocks and historical membership before claiming universe-wide results. Use split/dividend-consistent prices, realistic costs and liquidity. Compare SPY at matched exposure and dates.

## Evaluation
Chronological walk-forward with training labels fully matured before test decision, separate tuning and untouched final period, overlap-aware uncertainty, trial registry, cost stress 2x, benchmark-relative return, drawdown, turnover, rank IC, calibration/Brier score for probabilities. Report negative findings. Do not optimize on final holdout. No performance claim from synthetic tests. Existing frozen study is exploratory and survivorship-biased; not an untouched holdout.

## Deployment boundary
Research branch only. No orders, no Telegram webhook changes, no LIVE unlock. Independent Claude review and explicit owner approval before any merge. Sharia eligibility must be separately verified before investment use; unknown is not eligible.
