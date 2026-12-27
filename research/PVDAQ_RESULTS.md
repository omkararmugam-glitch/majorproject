# Transfer to three measured solar installations

The model trained on California data from 2019 and 2020. Georgia and Colorado supplied no training rows. Each plant supplied its own past readings for lagged features and calibration. The experiment evaluates historical meter-based predictions. It does not evaluate future weather or the deployed Streamlit estimator.

The table uses identical matched hours for every control within a row. The 95% paired interval is for model MAE minus fixed-blend MAE in kW. Negative differences favor the model. Daytime means 08:00 through 16:59 on the source clock.

|Site|Lead h|Matched / 8760|ML MAE kW|Fixed MAE kW|95% difference kW|90% coverage|Daytime coverage|Calibration gate|
|---|---:|---:|---:|---:|---|---:|---:|---|
|California|1|8744|26.82|39.21|-14.45 to -10.48|93.3%|90.3%|Pass|
|California|24|8744|39.87|43.87|-5.25 to -2.69|92.7%|89.5%|Pass|
|California|168|8744|48.16|51.47|-4.75 to -1.89|92.0%|88.6%|Pass|
|California|720|8744|49.12|60.75|-14.03 to -9.40|89.5%|84.4%|Pass|
|Colorado|1|7070|123.05|151.95|-37.49 to -20.42|90.4%|87.9%|Pass|
|Colorado|24|6801|149.31|162.15|-18.28 to -7.68|87.0%|85.6%|Fail|
|Colorado|168|6330|191.54|199.33|-14.48 to -1.03|81.1%|76.4%|Fail|
|Colorado|720|5241|265.60|294.55|-42.02 to -15.66|64.1%|61.5%|Fail|
|Georgia|1|8760|1337.57|1850.33|-599.70 to -425.93|93.4%|89.9%|Pass|
|Georgia|24|8760|1953.21|2041.52|-148.17 to -31.76|92.9%|89.6%|Pass|
|Georgia|168|8760|2104.78|2209.49|-174.39 to -37.66|91.5%|88.1%|Pass|
|Georgia|720|8760|2136.98|2374.52|-347.26 to -132.80|89.0%|86.6%|Pass|

## Decision

Across 95,458 matched forecast and target pairs, the candidate beat the fixed blend in every row. Hours recur at multiple leads. The full comparison gate failed in Colorado at 24 h. Daily repetition had 144.06 kW MAE versus 149.31 kW for the candidate. Calibration and matched-hour requirements passed 9 of 12 rows. Colorado at 720 h had only 5,241 pairs and 64.1% coverage. No model was promoted.

Colorado had no complete hours in March 2024. From October to December 2024, flooring negative meter readings at zero produced prolonged near-zero values. [Signed readings and concurrent inverter output](PVDAQ_2023_RESULTS.md) show why interpreting them as lost production would be misleading. The series cannot establish whether equipment, curtailment, meter behavior or other factors caused these readings. No such period was excluded based on performance. Investigate meter semantics and obtain verified incident logs. The next candidate needs untouched dates or plants.

## Audit trail

The first implementation shifted the whole series by one hour for telemetry delay. This misaligned the daily and weekly references. Its results in results/pvdaq_transfer.json are superseded and must not be used for performance comparisons. The corrected implementation rounds the extended lag to a full day or week, keeps the same target hour and tests the alignment. No hyperparameters changed. The corrected run reused the same evaluation period, so it is not a new blind replication. The fresh Python environment reproduced all 12 records exactly. This is a same-host reproducibility result.

See PVDAQ_PROTOCOL.md for the design and results/pvdaq_aligned.json for all five controls, per-quarter coverage, widths, row counts and training windows. Paired intervals resample whole days. Multi-day dependence, horizon overlap and site-specific data gaps limit interpretation. No simultaneous multiple-comparison guarantee is implied.
