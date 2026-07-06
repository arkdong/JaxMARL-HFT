# Combo Risk-Grid Figure Readability Notes

## Current Plot Analysis

- The original heatmap PDFs are 4.7in wide but print at ~2.9in (half of the 147mm text width), so the 9.5pt fonts land at ~6.5pt; the readable set is sized for its final print width.
- The original grid put rho_MM=0 at the top while the thesis captions say rho_MM increases upward and call the rho_MM^star row the top row; the readable set uses a bottom-left origin so figures and captions agree.
- Colorbars were redundant (every cell is annotated) and consumed roughly a quarter of each panel; the negated-tick 'darker = larger loss' colorbars were confusing. The readable heatmaps drop colorbars and in-figure titles entirely.
- The completion heatmap normalised colour to the observed min-max although the caption promised a fixed 90-100% domain; the readable version anchors completion to 90-100% and no-trade to 0-100%.
- The interaction figure coloured an ordered multiplier (0 -> 1) with categorical hues and showed no uncertainty; the readable version uses light-to-dark single-hue ramps (blue = rho_MM levels, orange = rho_EX levels), distinct markers per level, and 95% CI error bars.
- The final-PV and slippage heatmaps are dropped from the figure set: slippage cell means span only -849 to -899 with 95% CIs of +/-173 to +/-203, and final-PV differences in the active rows are similarly dominated by dispersion, so those numbers are better reported in the text and corner table.
- Every heatmap cell now carries its 95% CI as a small second annotation line, so per-cell sampling uncertainty is visible without a separate appendix lookup; panels are sized down (~3in heatmaps, 6.5in interaction) to print at 0.41/0.78 of the text width.

## Suggested Captions

### `01_mm_q2_heatmap_readable`
MM mean squared inventory over the combo grid (shares^2, log colour scale). rho_MM increases upward, rho_EX to the right; darker cells are larger and every cell is annotated with its mean +/- 95% CI over 4096 learned--learned test episodes.

### `02_ex_x2_heatmap_readable`
EX mean squared remaining quantity over the combo grid (x10^3 shares^2, linear colour scale spanning the observed range). Values fall to the right in every row; annotations show mean +/- 95% CI.

### `03_mm_no_trade_heatmap_readable`
MM no-trade rate with the colour domain anchored to 0-100%, so the two-regime split (active rows below ~25%, inactive top row above 97%) is visible directly from the shading.

### `04_ex_completion_heatmap_readable`
EX completion rate with the colour domain anchored to 90-100%; completion improves to the right in every row.

### `05_interaction_lines_readable`
Interaction view: each panel plots one agent's risk variable against its own multiplier, with one curve per level of the partner's multiplier (light to dark). Error bars are 95% CIs and are mostly smaller than the markers; approximately parallel curves indicate approximately additive effects.
