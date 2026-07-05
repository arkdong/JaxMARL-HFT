# AS Baseline Figure Readability Notes

## Current Plot Analysis

- In the original frontier the `Symmetric MM` legend marker is invisible: gamma=0 AS is numerically identical to the symmetric baseline (mean Q^2 = 61.363 for both), so the two points coincide exactly. The readable figure merges them into one decoded point.
- The original frontier draws full-colour x and y whiskers for every variant, which cross into a hairball; the replacement keeps only the vertical PV CIs (decoded on the figure as day-level 95% CIs) because the horizontal day-level CIs overlap completely at identical PV, while the per-day paired Q^2 ordering is consistent on all 24 days and is stated in the caption instead.
- Rainbow per-point colours encode an ordinal gamma scale and force legend round-trips; direct point labels with the gamma multiple replace the legend.
- Axis labels lacked units; the replacement states shares^2 and USD per episode.
- The original activity chart puts ~0.7% fill-rate bars on a 0-100% axis, making the caption's central claim invisible; the replacement splits submission rate and fill rate into stacked panels with separate axes.
- The `no-trade` bar category collided with the No-trade strategy name, and the No-trade strategy column carried no information (0%/0%/100%); both are removed, with the no-trade reference kept only on the frontier.
- The per-step no-fill rate is redundant given the per-quote fill rate (two quotes per step imply a ~1.4% per-step trade rate) and is reported in the caption instead of as a third bar series.

## Suggested Captions

### `01_as_risk_return_frontier_readable`
AS risk-return frontier on the held-out AMZN test period. Each blue point is one AS risk-
aversion multiple of the calibrated coefficient \hat{\gamma}_{\mathrm{AS}}, labelled directly on
the figure; the \gamma_{\mathrm{AS}}=0 point coincides exactly with the symmetric (no inventory-
skew) quoting baseline, so the two are shown as a single merged marker. Whiskers are 95%
Student-t confidence intervals of mean final portfolio value over the 24 test days; the
reduction in mean squared inventory, although smaller than the day-to-day spread, holds on every
one of the 24 days in the paired day-level comparison. The no-trade reference sits at the origin
by construction. Increasing risk aversion moves the frontier left (less inventory risk) with no
visible change in mean final portfolio value.

### `02_as_activity_fill_readable`
AS activity diagnostics by risk multiple. Top: quote-submission rate per decision step, which
stays at 100% for every AS variant. Bottom: realised fill rate per submitted quote on its own
0-1% axis, so the roughly 0.7% fill probability remains visible; whiskers are 95% Student-t
confidence intervals over the 24 daily means. The AS benchmark is an always-active quoter that
is only rarely executed under the replay fill model, unlike the high-rho learned policies that
stop participating.
