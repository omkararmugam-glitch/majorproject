# Solar generation transfer test | 2023 holdout

**Keep the deployed model unchanged.** The seasonal candidate cleared the baseline comparison in 7 of 12 cases. Against the original tree, only Georgia at one hour had a paired 95% interval wholly below zero. Five intervals favored the original model and six crossed zero. These are individual comparisons without a multiple-testing correction.

The [frozen design](PVDAQ_2023_PROTOCOL.md) trained both models on California in 2019-20. California tests later dates at the same plant. Georgia and Colorado test transfer. The targets are California revenue meter (2107, 893 kW normalization), Georgia meter 2 (9069, 38,700 kW) and Colorado inverter sum (9068, 4,700 kW). Colorado uses a different target from the [first study](PVDAQ_RESULTS.md). Its errors cannot establish improvement on the previous meter task.

## Results by forecast lead

Each row schedules 8,760 hourly targets. MAE is mean absolute error in kW. The paired interval estimates the seasonal model's error minus the original tree's error. A baseline pass requires lower MAE than all five controls and a paired interval below zero against the fixed blend. Coverage measures the share of observations inside a nominal 90% interval. It does not measure point forecast accuracy.

|Plant|Lead (h)|Matched|Original MAE|Seasonal MAE|Paired 95% interval (kW)|Coverage|Daytime|Calibration pass|Baseline pass|
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
|2107|1|7,430|28.27|27.85|-1.24 to +0.42|92.0%|89.4%|Yes|Yes|
|9069|1|7,983|1295.00|1217.89|-114.92 to -40.08|92.3%|88.6%|Yes|Yes|
|9068|1|5,448|305.54|306.98|-4.20 to +7.64|92.0%|90.3%|No|Yes|
|2107|24|7,406|40.15|40.94|-0.26 to +1.96|91.7%|89.9%|Yes|Yes|
|9069|24|7,983|1711.67|1681.63|-63.09 to +1.39|92.0%|88.3%|Yes|Yes|
|9068|24|5,182|356.85|367.18|+4.69 to +16.41|91.7%|89.4%|No|No|
|2107|168|7,406|45.06|44.84|-1.82 to +1.29|91.1%|89.7%|Yes|Yes|
|9069|168|7,983|1717.20|1777.01|+2.04 to +118.48|91.5%|87.9%|Yes|No|
|9068|168|4,814|383.51|404.05|+6.13 to +35.26|89.6%|88.1%|No|No|
|2107|720|7,406|47.26|47.58|-1.38 to +2.20|89.3%|87.6%|Yes|Yes|
|9069|720|7,983|1788.92|1885.90|+27.53 to +164.83|90.2%|88.0%|Yes|No|
|9068|720|4,676|389.87|431.86|+14.36 to +71.21|87.9%|85.4%|No|No|

Of 105,120 scheduled hour and lead pairs, 81,700 were scoreable. Eight cases passed the calibration check. All four Colorado cases missed the 80% completeness minimum. Gaps may bias coverage. The test also requires at least 500 observations per quarter and 85-95% overall coverage. See [all control errors, widths and quarterly counts](results/pvdaq_2023.json). Replaying in a separate pinned environment reproduced all 12 records in 13.79 seconds on this machine.

## Colorado meter review

In November and December 2024, the signed meter was negative in 5,037 of 5,041 simultaneous samples with combined inverter output at least 470 kW. Check the [monthly diagnostics](results/colorado_signed_check.json) before using this channel. Different measurement points or sign conventions could explain the disagreement. The study retained the original meter results and made no automatic sign correction. A site operator would need to verify channel definitions before diagnosing an outage.

The next evaluation needs fresh dates or sites. This historical test supplies no evidence for live weather accuracy, field incident detection or an independent replication.
