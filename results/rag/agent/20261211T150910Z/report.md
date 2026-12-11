# Copilot data-agent evaluation

Configuration: live: gemini / gemini-3.5-flash-lite. Items: 50 (data/eval_agent/items.jsonl).

| metric | value |
|---|---|
| route accuracy | 96.0 % (48/50; 95 % CI 86.5-98.9 %) |
| data vs document routing accuracy | 100.0 % (50/50; 95 % CI 92.9-100.0 %) |
| tool selection accuracy covers | 100.0 % (36/36; 95 % CI 90.4-100.0 %) |
| tool selection accuracy exact | 91.7 % (33/36; 95 % CI 78.2-97.1 %) |
| argument accuracy | 91.7 % (33/36; 95 % CI 78.2-97.1 %) |
| answer number accuracy | 77.1 % (27/35; 95 % CI 61.0-87.9 %) |
| context accuracy | 63.2 % (12/19; 95 % CI 41.0-80.8 %) |
| correct abstain rate | 100.0 % (8/8; 95 % CI 67.6-100.0 %) |
| correct abstain code rate | 100.0 % (8/8; 95 % CI 67.6-100.0 %) |
| false abstain rate | 7.1 % (3/42; 95 % CI 2.5-19.0 %) |
| not measured accuracy | 100.0 % (5/5; 95 % CI 56.5-100.0 %) |
| citation validity | 100.0 % (33/33; 95 % CI 89.6-100.0 %) |
| number verification pass rate | 100.0 % (36/36; 95 % CI 90.4-100.0 %) |
| mean latency | 19055.7 ms |
| mean tokens per question | 4302.0 |
| mean LLM calls per question | 2.12 |
| mean cost per question | not computed: no price configured (GRIDMIND_PRICE_IN_PER_MTOK / _OUT_) |

## Per category

| category | n | route ok | abstained | facts found |
|---|---|---|---|---|
| ambiguous | 4 | 4 | 4 | 0/0 |
| data_forecast | 6 | 6 | 0 | 7/8 |
| data_metrics | 8 | 8 | 0 | 11/12 |
| data_quality | 5 | 5 | 0 | 5/7 |
| data_status | 6 | 6 | 0 | 1/4 |
| document_only | 6 | 4 | 3 | 0/0 |
| mixed | 6 | 6 | 0 | 3/4 |
| out_of_scope | 4 | 4 | 4 | 0/0 |
| unanswerable | 5 | 5 | 0 | 0/0 |

## Misses

- A01 (data_forecast): args_ok | route data | tools ['get_forecast']
- A02 (data_forecast): args_ok | route data | tools ['get_forecast']
- A04 (data_forecast): fact totals.predicted_energy_kwh | route data | tools ['get_forecast']
- A07 (data_status): fact context.location.latitude, fact context.location.longitude | route data | tools ['get_site_status']
- A12 (data_status): strings_ok, fact n_sites | route data | tools ['list_sites']
- A13 (data_quality): fact quarantine.by_reason[0].pct_of_rows | route data | tools ['get_quality_summary']
- A15 (data_quality): fact rows_trainable | route data | tools ['get_quality_summary']
- A18 (data_metrics): fact model.n | route data | tools ['compare_actual_vs_predicted']
- A31 (mixed): args_ok, fact model.bias_w | route mixed | tools ['get_site_status', 'get_quality_summary', 'compare_actual_vs_predicted']
- A32 (document_only): strings_ok | route single_lookup | tools []
- A33 (document_only): strings_ok, abstain mismatch | route single_lookup | tools []
- A34 (document_only): strings_ok, abstain mismatch | route single_lookup | tools []
- A35 (document_only): strings_ok, abstain mismatch | route multi_source | tools []
- A36 (document_only): route_ok, strings_ok | route single_lookup | tools []
- A37 (document_only): route_ok, strings_ok | route single_lookup | tools []
