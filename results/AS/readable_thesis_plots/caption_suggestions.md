# AS Baseline Figure Readability Notes

## Design Rationale (dose-response layout)

- The earlier frontier scatter plotted mean PV against mean Q^2, but all four variants share the same PV (-0.185 to -0.183), so the 'frontier' carried no y-information and the four points plus detached labels were unreadable. The dose-response layout puts the gamma multiple on the x-axis, which is the actual treatment variable of the sweep.
- The no-trade origin point forced the x-axis to start at 0 and compressed the informative range (Q^2 in [47, 62]) into a third of the panel; it is dropped from the figures and mentioned in the text only.
- The earlier activity panel spent half the figure on four bars that all read 100% and four fill-rate bars that all read ~0.7%; both facts are single sentences in the running text and the panel is removed.
- The strongest statistical statement -- the paired day-level Q^2 reduction, which holds on 24/24 days at 0.5 and 1 times gamma-hat (21/24 at 0.25) -- was previously caption-only; it now has its own paired-delta figure mirroring the AC section's Figure (03_ac_paired_delta_readable).
- In-plot headline titles are removed; interpretation belongs to the LaTeX caption and running text.
- Notation is unified to gamma_AS / gamma-hat_AS across axes, tick labels, and captions.
- symmetric_mm remains merged into the gamma=0 point (numerically identical, mean Q^2 = 61.363 for both).

## Suggested Captions

### `01_as_inventory_dose_response_readable`
Mean squared inventory of the AS benchmark as a function of the risk-aversion multiple
$\gamma_{\mathrm{AS}}/\hat{\gamma}_{\mathrm{AS}}$ on the 24 held-out AMZN test days. Markers are
means over test days; whiskers are 95% Student-t confidence intervals over the 24 daily means.
The $\gamma_{\mathrm{AS}}=0$ variant coincides with the symmetric no-skew quoting baseline.

### `02_as_pv_dose_response_readable`
Mean final portfolio value of the AS benchmark as a function of the risk-aversion multiple, same
data and intervals as the inventory panel. Mean final PV is flat across the sweep.

### `03_as_paired_delta_q2_readable`
Paired day-level change in mean squared inventory of each AS risk multiple relative to
$\gamma_{\mathrm{AS}}=0$ on the same 24 test days; negative values mean less inventory risk.
Gray dots are individual test days (days beyond the axis limit are drawn as arrowheads with
their values annotated); whiskers are 95% Student-t confidence intervals of the paired daily
differences.
