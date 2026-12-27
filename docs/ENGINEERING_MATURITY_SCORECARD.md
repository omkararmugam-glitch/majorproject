# Engineering maturity | evidence rubric v1

Predefined before scoring. Each domain earns 20 points per independently evidenced gate. I = an exercised primary path with inspectable outputs. T = repeatable local tests of success and at least one failure case. E = independent and representative evaluation satisfying the domain target. P = measured performance on the declared workload with resource bounds. S = demonstrated security, recovery and release acceptance. Missing or partial evidence earns zero for that gate. 95+ requires all five gates. A blocked domain lists only its evidenced lower bound, never an estimate of unseen capability.

Thresholds follow the brief. 0-39 experimental, 40-59 basic, 60-79 functional, 80-89 advanced, 90-94 robust, 95-100 all criteria. Domain target 95 each. Budgets below are proposed acceptance tests, not measured performance. Require a recorded Windows 16 GB test run with peak process RAM under 6 GB, no secrets, no cross-site exposure, clean rollback and documented release evidence for S in every row.

|Domain and weight|Required I and T|E benchmark|P budget|Additional S evidence and current gap|
|---|---|---|---|---|
|ML 12|Train and reload, reject leakage|Independent plant benefit with paired CI and credible baselines|CPU fit under 10 min per local candidate|Gate and rollback test pending|
|Forecasting 15|Native leads, missing data and restart tests|3 independent sites across seasons, calibrated coverage within 5 points|Cached 720 rows under 2 s p95|Consent and immutable issue replay pending|
|RAG 12|Indexed citations and refusal tests|Reviewed full library Hit@5 >=90%, citation precision >=95%|Local search under 2 s p95|Adversarial isolation pending|
|Agents 10|Bounded tools and recovery|90% correct routes on reviewed unseen items|Offline router under 1 s p95|No unauthorized tool calls|
|Solar intelligence 8|Residuals plus uncertainty tests|Held-out labeled incidents with precision and recall >=80%|One site-year under 30 s|Advisory approval checks|
|Backend 10|Schema, invalid input and access tests|Concurrent workload below 1% errors|Site metadata under 500 ms p95 at 10 clients|Tenant boundaries unproven|
|MLOps 10|Rebuild, version and failure test|Independent manifest replay within declared tolerance|Restore within 10 min|Secret-safe telemetry and rollback|
|Research 13|Paired metrics and invalid-split tests|External replication plus prospective holdout|Lightweight benchmark under 10 min|License/provenance checks for all inputs|
|Frontend 5|Prediction workflow and offline tests|User study >=90% task completion|Warm navigation under 2 s p95|Permission and accessibility checks|
|Testing and docs 5|Reproducible tests and failure reporting|Clean second environment passes release suite|CI smoke under 5 min|Redacted test artifacts and restore drill|

Evidence ledger below is updated after tests. Weights apply to lower bounds only. No release based on an average.

## 17 December evidence ledger

The ledger awards local performance credit only where the stated workload was measured. E credit is limited to the tested task. Independent external review and release acceptance remain open. See VALIDATION_UPDATE.md and the linked result files. This is a release-evidence lower bound, independent of prediction accuracy.

|Domain|Gate credit|Current / target|Evidence and remaining work|
|---|---|---|---|
|ML|I T P|60 / 95|Independent historical transfer to two additional plants. Lost to daily repetition on Colorado at 24 h. The 2023 seasonal follow-up passed 7 of 12 baseline comparisons. Need consistent transfer and controlled live rollback.|
|Forecasting|I T P|60 / 95|Three facilities and four leads. 9 of 12 calibration checks passed initially. The 2023 follow-up passed 8 of 12 with a different Colorado target. Colorado long leads, prospective weather, replay and privacy release review remain.|
|RAG|I T P|60 / 95|48 title probes and local safety checks. No human approvals in either existing question set. Need independently reviewed Hit@5, citation precision and isolation.|
|Agents|I T P|60 / 95|50 existing cases scored after development changes. Unseen reviewed routes, approved tools, end-to-end results and user isolation still required.|
|Solar intelligence|I T P|60 / 95|Local anomaly screening, low output advisory and missing-data checks. Need independently labeled events and false alarm review.|
|Backend|I T E P|80 / 95|Separate mixed workload using actual inference. 200 allowed requests and 100 intended denials, no errors. Loopback HTTP and scoped job reads after backup passed. Browser tenant isolation, full deployment transport and production recovery remain open.|
|MLOps|I T E P|80 / 95|Fresh isolated 40-package environment reproduced both v2 hashes, metrics and all 12 real-data experiment records. Same host. Recovery drill verified isolated research copies. MLflow, live registry rollback and release telemetry review remain open.|
|Research|I T P|60 / 95|Documented transfer controls, negative results and measured runtime. External replication, prospective holdout and license review still required.|
|Frontend|I T P|60 / 95|Local AppTest and warm navigation timings. Human usability, permission and accessibility evaluation required.|
|Testing and docs|I T|40 / 95|29 clean research smoke tests passed locally. Hosted CI and a clean release verdict remain open. See RELEASE_REVIEW.md.|

Weighted lower bound is 63.0 / 100, previously 59.0. Backend and MLOps each have 10% weight and earned 20 additional points for their defined evaluation. No release or security gate was awarded. All ten domains are below the requested 95.
