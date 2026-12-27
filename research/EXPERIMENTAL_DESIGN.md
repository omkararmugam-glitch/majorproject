# Experimental design

## Conditional benchmark

The Udaipur record is sorted by site time. Split unique dates into the first 60% fit, next 20% selection, final 20% report. Use supplied irradiance, module and air temperatures and wind. Compute the same physical interactions as the training service. Exclude nonfinite fields, negative wind, power or irradiance. Do not use ratio-based flags as predictors. Site preprocessing preceded this experiment, so a from-raw leakage audit is still required.

Compare the project's PVWatts DC equation, direct histogram gradient boosting, that regressor on power minus physics, and a validation-selected convex blend of physics and direct regression. Set supplied capacity 10,000 W, fractional coefficient -0.0035 per C and opt-in zero at zero irradiance. This last constraint requires a suitable sensor. It is disabled by default. Historical measured weather is used. The post-run Optuna smoke test operates exclusively within the first 60%, with three expanding day folds. It does not rescore the final block.

## Forward benchmark

One hour is the native sampling interval. For each target end time t and lead h, issue at t-h. Use the observation at issue, the latest available same-hour daily and weekly values, and up to 28 prior same-hour values with at least 14 available. Assume zero reporting delay. The first 45% supplies initial history. Validation spans 45-65%, calibration 65-80% and test starts at 80% of each series time range, rounded down to UTC dates. Require issue and target times within their block. Refit no model on test outcomes. Newly completed observations may enter later lag features.

Use the same valid targets for all candidates. Tune the daily weight in increments of 0.05. A separate calibration block supplies an absolute residual threshold. Each lead predicts one hourly interval, including the 720-hour lead. These are not 30-day energy totals. No sub-hour interpolation, deep training, cross-site transfer or production model selection.

## Next protocol

Group channels by physical installation. Leave entire sites out, reserve a final calendar season, vary meter delay, identify weather vintage and evaluate daylight regimes on common rows. Retain all failed probes and quantify missing samples. Obtain the next holdout before optimizing the experimental failure cases.
