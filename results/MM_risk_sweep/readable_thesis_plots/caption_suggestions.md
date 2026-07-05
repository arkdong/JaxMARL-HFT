# MM Risk-Sweep Figure Readability Notes

## Current Plot Analysis

- The original figures use small 9-point labels and legends despite being included as half-width thesis subfigures, so text scales down aggressively in the compiled PDF.
- Several labels are terse or notation-heavy, for example `Mean Q^2` and `Rate / share`; they are clearer when the metric, unit, and axis scale are stated directly.
- The low-activity shaded region is visually useful but was not decoded consistently in legends or panel-level text, which makes high-rho points look unambiguously best unless the reader already knows the mechanism.
- The activity panel puts market share on the same 0-100% axis as no-trade and quote-submission rates, compressing the market-share series near zero; the replacement splits the figure into two stacked panels with separate percentage axes instead of using a dual-axis chart.
- The drawdown panel (06) repeats the cliff shape of panel 01 and the dispersion message of panel 05; it is generated for completeness but the recommendation is to cite its numbers in the text instead of including it as a figure.
- The action-distribution legend uses raw action IDs; decoding them into two-sided quote, directional quote, hold/no-trade, and other quote actions makes the mechanism readable without hunting through the text.
- The current final-PV plot is linear, while the thesis caption says it is symmetric-log and that the box convention is decoded on the figure. The replacement makes the scale and box convention explicit.
- The risk-return frontier spans roughly three orders of magnitude in inventory risk, so a log-scaled x-axis is clearer than a tiny zoom inset with small labels.

## Suggested Captions

### `01_rhomm_vs_mean_q2_readable`
Mean squared inventory by market-maker risk multiplier. Points show the learned--learned held-
out test mean over 4096 episodes per coefficient; the band is the 95% bootstrap confidence
interval. The vertical divider marks the transition between the active coefficients
(\rho_{\mathrm{MM}}\leq0.25\rho_{\mathrm{MM}}^*) and the low-activity coefficients
(\rho_{\mathrm{MM}}\geq0.5\rho_{\mathrm{MM}}^*). The sharp post-transition drop should therefore
be interpreted together with the activity diagnostics, not as inventory control alone.

### `02_risk_return_frontier_readable`
Risk-return frontier for the same learned--learned test episodes. The horizontal axis uses a log
scale because mean squared inventory spans three orders of magnitude. Moving from 0 to
0.25\rho_{\mathrm{MM}}^* improves inventory risk while the policy remains active; points at and
above 0.5\rho_{\mathrm{MM}}^* occupy a near-zero-inventory, low-activity corner.

### `03_activity_collapse_readable`
Activity mechanism behind the inventory-risk reduction. The top panel shows no-trade and quote-
submission rates on a 0-100% axis; the bottom panel shows market share on its own 0-10% axis so
that the small but economically relevant market-share decline remains visible. The no-trade rate
jumps from about 6.5% to 95.9% between 0.25\rho_{\mathrm{MM}}^* and 0.5\rho_{\mathrm{MM}}^*.

### `04_action_distribution_by_rho_readable`
Market-making action mix by risk multiplier. Raw action IDs are decoded into economically
interpretable groups: two-sided quoting, directional quoting, hold/no-trade, and other quote
actions. High risk aversion changes the policy from mostly quoting to mostly hold/no-trade
actions.

### `05_final_pv_distribution_readable`
Per-episode final portfolio-value distribution by risk multiplier. The vertical axis is
symmetric-log with a linear region inside +/-1, the box shows the interquartile range, whiskers
show the 5th-95th percentiles, the line is the median, and the diamond is the mean. The high-
risk coefficients are less dispersed largely because the policy rarely trades.

### `06_drawdown_vs_rho_readable`
Mean maximum drawdown by risk multiplier, shown on a log scale because drawdowns fall by roughly
two orders of magnitude after the activity collapse. The band is the 95% bootstrap confidence
interval over the 4096 held-out episodes per coefficient.
