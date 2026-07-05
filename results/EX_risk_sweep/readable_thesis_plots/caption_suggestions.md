# Readable execution-risk-sweep figures

## What was unclear in the bootstrap_ci figures

- The bootstrap_ci figures use ~9-point text on a 6.8-inch canvas but are included as
  0.48-linewidth subfigures, so labels shrink to roughly 6 points in the compiled thesis; the
  replacements use a 5-inch panel with 10-12.5-point text, matching the MM readable set.
- In the remaining-risk plot the 95% CI band is narrower than the plotted line, yet the legend
  shows only a large CI swatch; the replacement decodes both the mean line and the band and
  states on the figure that the band is barely visible.
- The marginal slippage band answers the wrong question: the thesis claim is a paired episode-
  level comparison between coefficients, and the shared episode-level dispersion in the marginal
  band (~ +/-190) overstates that comparison uncertainty by roughly a factor of four. The new
  paired-contrast panel plots the per-episode differences vs rho_EX=0 with paired bootstrap CIs,
  which is the statistically correct visual for the 'not significant' statement.
- Titles baked conclusions and repeated '(95% bootstrap CI)'; thesis figures carry that
  information in the caption, so the replacements use short neutral titles.
- Axis labels lacked units, the rho/rho* notation used by the tables, and the slippage sign
  convention; the replacements state all three.
- Recommendation: include 01 and 02 as the two panels of the exec-risk-components figure; do not
  include 03 (its message is carried better by 02, and the level at rho_EX=0 is already in the
  main table and the frontier figure).
- The original frontier used seven categorical colours that carry no meaning, labelled only four
  of the seven points, had no legend, and left the x axis in raw shares^2 without units; the
  replacement uses one colour, labels every point, decodes the whiskers in a legend, and
  rescales the axis to 10^3 shares^2.
- thesis_plots/06 packed two panels into a half-width subfigure and its bar panel plotted two
  identical series (final unfinished quantity and terminal doom quantity coincide by
  construction); the readable replacement keeps only the informative completion-step violins and
  moves the terminal-quantity numbers to the table/text, where they already appear.
- thesis_plots/05 also packed two panels into a half-width slot and re-used the same colours
  with different meanings in each panel (purple was Passive on the left and 5x order size on the
  right); the replacement keeps the price-placement panel the text actually discusses, orders
  the stack by aggressiveness with a single blue ramp, and labels segment shares directly on the
  bars. The quantity-multiplier panel (07) is generated separately but not recommended, since
  the chapter never discusses it.

## Suggested captions

### 01_rhoex_vs_remaining_risk_readable

Mean episode-average squared remaining quantity (thousands of shares^2) by execution risk
multiplier, learned--learned held-out test episodes (4096 per coefficient). The band is the 95%
bootstrap confidence interval of the mean; it is barely wider than the line, so the decline is
not sampling noise. The largest coefficient 4\rho_{\mathrm{EX}}^* cuts remaining-position risk
by about 59% relative to \rho_{\mathrm{EX}}=0.

### 02_slippage_paired_contrast_readable

Change in mean episode slippage relative to \rho_{\mathrm{EX}}=0 (ticks x shares; more negative
means costlier execution). Each point is the mean per-episode difference over the 4096 paired
test episodes, with 95% paired-bootstrap confidence intervals. Every interval contains zero: the
execution-cost change accompanying the risk reduction cannot be statistically separated from
zero.

### 03_rhoex_vs_slippage_level_readable

Mean episode slippage level (ticks x shares) by execution risk multiplier with the 95% bootstrap
confidence interval of the mean. The band reflects episode-level dispersion shared by all
coefficients; for comparisons between coefficients the paired contrast figure is the appropriate
visual.

### 04_exec_risk_return_frontier_readable

Execution risk-cost frontier on the held-out test period. Each point is one risk coefficient,
labelled with its multiplier \rho_{\mathrm{EX}}/\rho_{\mathrm{EX}}^*; whiskers show the 95%
bootstrap confidence interval of each mean (the horizontal whiskers are narrower than the
markers). Moving right-to-left, risk falls by about 59% while the vertical differences stay far
inside the whiskers; more negative slippage means costlier execution.

### 05_completion_step_readable

Distribution of the per-episode completion step (of 64 decision steps) over completed episodes,
by execution risk multiplier. Violins show the full distribution; boxes span the interquartile
range with the median marked; the percentage above each violin is the completion rate over all
4096 episodes. Higher \rho_{\mathrm{EX}} completes earlier and more reliably.

### 06_price_action_mix_readable

Price-placement mix of execution actions by risk multiplier. Segments are stacked in order of
aggressiveness (darker = more aggressive; grey = no trade), with shares of 8% or more labelled.
Higher \rho_{\mathrm{EX}} shifts the mix away from passive placements toward mid-price and far-
touch placements while the no-trade share stays below 5%.

### 07_qty_multiplier_mix_readable

Order-size multiplier mix of execution actions by risk multiplier. Generated for completeness;
the chapter narrative does not use it.

