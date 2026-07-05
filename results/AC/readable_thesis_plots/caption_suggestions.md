# AC Baseline Figure Readability Notes

## Current Plot Analysis

- The original frontier labels points only with `0, 0.25, 0.5, 1` and never decodes them (normalized AC risk level, kappa*T, or that 0 is TWAP); the replacement labels each point with both and marks TWAP with a distinct square marker.
- The original error bars are unexplained on the figure; the replacement states they are 95% bootstrap CIs of mean slippage over the 8,419 episodes, and drops the meaningless x-interval (the schedule is deterministic).
- The x axis used six-digit tick labels without units; the replacement uses thousands formatting and states shares^2.
- Per-point rainbow colours carried no decodable meaning on the frontier; a single colour with direct labels replaces them.
- The trajectory panel was structurally sound; the replacement aligns it with the shared readable style, adds units, and marks the half-completion step on each curve, which quantifies front-loading directly on the figure.
- The paired-delta-vs-TWAP figure is added (mirroring the EX sweep's paired-contrast figure) because the AC section's statistical claim -- only kappa T = 8 is significantly costlier than TWAP -- was previously text-only.
- The slippage-distribution and episode-QC plots from the original set remain excluded: the dispersion numbers are quoted in the text and the QC panel is a sanity check, not a result.

## Suggested Captions

### `01_ac_risk_cost_frontier_readable`
AC risk-cost frontier on the 8,419 held-out test execution episodes. Each point is one AC
schedule, labelled directly with the normalized risk-aversion level and the schedule parameter
\kappa T; risk 0 is the linear TWAP baseline (square marker). Whiskers are 95% bootstrap
confidence intervals of mean slippage over episodes; the squared-remaining-quantity axis has no
interval because the schedules are deterministic. Front-loading cuts timing risk by a factor of
about 5.6 but raises mean slippage from 1.37 to 1.59 ticks per share.

### `02_ac_remaining_trajectory_readable`
Deterministic AC remaining-quantity schedules for the 600-share, 64-step execution task. Higher
risk aversion front-loads the sinh schedule; the marker on each curve is the point at which half
of the parent order has been executed, which moves from step 32 under TWAP to step 6 at the
highest risk setting.

### `03_ac_paired_delta_readable`
Paired slippage difference of each front-loaded AC schedule against TWAP on the same 8,419 test
episodes. Positive values mean costlier execution. Whiskers are 95% paired bootstrap confidence
intervals; only the most aggressive schedule (kappa T = 8) is significantly costlier than TWAP
(filled marker), while the two milder schedules have intervals containing zero (open markers).
