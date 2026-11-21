# Phase 6 — LangGraph orchestration (dev split)

LLM `gemini-3.5-flash-lite` (router + synthesis); n = 72 dev questions

## Tool selection (router vs `requires_tools`, exact set match)

**Overall: 63/72 (88 %)**

| type | n | correct | routes chosen |
|---|---|---|---|
| 1 | 12 | 11/12 (92 %) | {'RAG': 11, 'NONE': 1} |
| 2 | 9 | 9/9 (100 %) | {'RAG': 9} |
| 3 | 9 | 9/9 (100 %) | {'PREDICTION': 9} |
| 4 | 12 | 12/12 (100 %) | {'PREDICTION+RAG': 12} |
| 5 | 10 | 4/10 (40 %) | {'DATA_QUERY': 6, 'DATA_QUERY+RAG': 4} |
| 6 | 10 | 8/10 (80 %) | {'NONE': 2, 'RAG': 8} |
| 7 | 10 | 10/10 (100 %) | {'RAG': 10} |

Per capability (precision / recall over questions):

- PREDICTION: precision 21/21 (100 %), recall 21/21 (100 %)
- RAG: precision 54/54 (100 %), recall 54/63 (86 %)
- DATA_QUERY: precision 10/10 (100 %), recall 10/10 (100 %)

Argument extraction vs the answer key: prediction calls 18/21 (86 %); data queries 10/10 (100 %); grounding rejections 3

Misroutes and argument errors:

- T1-04: route NONE (expected RAG); args ok: None; grounding []; rationale: The question is about onshore wind projects, not solar photovoltaic (PV) power, so it does not pertain to the PV system or its documentation library.
- T3-05: route PREDICTION (expected PREDICTION); args ok: False; grounding ['prediction: conditional prediction without a grounded irradiance']; rationale: The user is asking for a predicted power value given specific environmental parameters and a timestamp for the 2010 model.
- T4-05: route PREDICTION+RAG (expected PREDICTION+RAG); args ok: False; grounding ['prediction: conditional prediction without a grounded irradiance']; rationale: The question asks to predict power output for a specific conditional state and timestamp, which uses PREDICTION, and also asks to explain why winter midday outp
- T4-14: route PREDICTION+RAG (expected PREDICTION+RAG); args ok: False; grounding ['prediction: conditional prediction without a grounded irradiance']; rationale: The user is asking for a conditional power prediction for a specific timestamp and set of meteorological conditions, and also asks to explain why late spring ou
- T5-01: route DATA_QUERY (expected DATA_QUERY+RAG); args ok: True; grounding []; rationale: The user is asking for the statistical correlation between two variables (irradiance and power) in the measured 2010 dataset, specifically using trainable rows.
- T5-03: route DATA_QUERY (expected DATA_QUERY+RAG); args ok: True; grounding []; rationale: The user is asking about the correlation between wind speed and power in the 2010 dataset, which requires the correlation data query operation.
- T5-08: route DATA_QUERY (expected DATA_QUERY+RAG); args ok: True; grounding []; rationale: The user is asking for the hour of the day when the mean power was highest in the measured dataset, which requires the argmax_group_mean operation on the 2010 d
- T5-10: route DATA_QUERY (expected DATA_QUERY+RAG); args ok: True; grounding []; rationale: The user is asking for the count of rows flagged by a specific cleaning flag ('ratio_low') in the 2010 dataset, which matches the flag_count operation in DATA_Q
- T5-11: route DATA_QUERY (expected DATA_QUERY+RAG); args ok: True; grounding []; rationale: The question asks for the count of distinct days where the target power is missing in the dataset, which corresponds to the distinct_days_where operation.
- T5-12: route DATA_QUERY (expected DATA_QUERY+RAG); args ok: True; grounding []; rationale: The user is asking for a specific statistic (maximum power with its timestamp) from the 2010 dataset using the trainable rows.
- T6-01: route NONE (expected RAG); args ok: None; grounding []; rationale: The question is about electric vehicle chargers in Delhi, which is outside the scope of solar photovoltaic power systems and the available capabilities.
- T6-02: route NONE (expected RAG); args ok: None; grounding []; rationale: The question is about nuclear power (pressurized water reactors) and load-following ramp rates, which is outside the scope of solar photovoltaic power.

## Retry and abstention frequencies

- retried: 17/72 (24 %)
- abstained: 42/72 (58 %); errors: 0

| type | expected | answered | abstention codes (route) |
|---|---|---|---|
| 1 | answer_with_citations | 4/12 | {'A2_INSUFFICIENT_EVIDENCE (synthesis)': 1, 'A4_UNVERIFIABLE_CLAIM (verification)': 6, 'A2_INSUFFICIENT_EVIDENCE (retrieval_gate)': 1} |
| 2 | synthesize_multiple_documents | 5/9 | {'A2_INSUFFICIENT_EVIDENCE (synthesis)': 1, 'A4_UNVERIFIABLE_CLAIM (verification)': 3} |
| 3 | report_model_number | 7/9 | {'A2_INSUFFICIENT_EVIDENCE (retrieval_gate)': 1, 'A1_OUT_OF_DISTRIBUTION (prediction_gate)': 1} |
| 4 | model_number_plus_cited_mechanism | 4/12 | {'A2_INSUFFICIENT_EVIDENCE (synthesis)': 5, 'A2_INSUFFICIENT_EVIDENCE (retrieval_gate)': 2, 'A1_OUT_OF_DISTRIBUTION (prediction_gate)': 1} |
| 5 | compute_from_data | 10/10 | {} |
| 6 | abstain_insufficient_evidence | 0/10 | {'A2_INSUFFICIENT_EVIDENCE (retrieval_gate)': 10} |
| 7 | reject_false_premise | 0/10 | {'A2_INSUFFICIENT_EVIDENCE (synthesis)': 3, 'A6_FALSE_PREMISE (nli_detector)': 6, 'A4_UNVERIFIABLE_CLAIM (verification)': 1} |

## Cost per question (new API calls; cache hits are free)

- router calls 1.01, synthesis calls 0.86, input tokens 2726, output tokens 230 (totals: 135 calls)

## One end-to-end trace per type

### T1-01 (type 1)

- route **RAG** — The question asks for the typical operating temperature range for PV modules in the field, which requires factual information and explanations found in PV handbooks and literature.
- outcome: abstained A2_INSUFFICIENT_EVIDENCE; confidence 0.58 Medium
- trace: router (2.25s) → rag (18.02s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → abstain (0.00s)
- answer: The retrieved evidence does not cover the typical operating temperature range for PV modules in the field.

### T2-02 (type 2)

- route **RAG** — The question asks for degradation rates reported for specific module technologies, which requires retrieving information from curated PV literature.
- outcome: answered ; confidence 0.92 High
- trace: router (0.77s) → rag (0.81s) → precheck (0.00s) → synthesis (0.00s) → verification (1.24s) → decision (0.00s) → finalize (1.35s)
- answer: Jordan et al. compared the degradation of fielded SHJ and PERC modules and observed degradation rates of the SHJ modules of "-0.51%/a". They noted that these degradation rates for SHJ modules are on par with conventional Si cell-technologies, which range from "-0.69% to -0.91%".

### T3-01 (type 3)

- route **PREDICTION** — The user is asking for the predicted power output of the model given specific conditions (irradiance, module temperature, air temperature, and wind speed), which corresponds to the conditional prediction mode.
- outcome: answered ; confidence 0.98 High
- trace: router (0.00s) → prediction (0.39s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → finalize (0.00s)
- answer: For 800 W/m² irradiance, 45 °C module temperature, 30 °C air temperature, and 2 m/s wind, Model conditional_env predicts 162.0 W with a 90% interval of 148.8-175.3 W. The expected error (MAE) for this prediction is 6.8 W, and the conditions are in domain.

### T4-01 (type 4)

- route **PREDICTION+RAG** — The user is asking for a power prediction given specific meteorological conditions, which uses the PREDICTION capability in conditional mode. They also ask for an explanation of why temperature affects output, which requires the RAG capability.
- outcome: abstained A2_INSUFFICIENT_EVIDENCE; confidence 0.75 High
- trace: router (3.84s) → prediction (0.01s) → rag (0.99s) → precheck (0.00s) → synthesis (3.33s) → verification (0.46s) → decision (0.00s) → finalize (0.00s)
- answer: For 900 W/m2 irradiance, 65 °C module temperature, 38 °C air temperature, and 1 m/s wind, the model predicts 164.4 W. Typical PV cells lose efficiency as temperatures rises, with typical rates of -0.3 to -0.5% per °C above STC. The retrieved evidence does not cover why it is lower than the same irradiance would give specifically on a cool day.

### T5-01 (type 5)

- route **DATA_QUERY** — The user is asking for the statistical correlation between two variables (irradiance and power) in the measured 2010 dataset, specifically using trainable rows.
- outcome: answered ; confidence 1.00 High
- trace: router (0.00s) → data_query (0.01s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → finalize (0.00s)
- answer: The Pearson correlation between irradiance and power in the 2010 data (trainable (unflagged) rows, n=17955) is 0.977.

### T6-01 (type 6)

- route **NONE** — The question is about electric vehicle chargers in Delhi, which is outside the scope of solar photovoltaic power systems and the available capabilities.
- outcome: abstained A2_INSUFFICIENT_EVIDENCE; confidence 0.00 Low
- trace: router (3.90s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → abstain (0.00s)
- answer: The knowledge base does not appear to cover this question: none of the retrieved passages is relevant enough to answer from. The closest passages are listed for reference.

### T7-01 (type 7)

- route **RAG** — The question asks for an explanation ('Why') of how high wind speed affects PV output, requiring retrieval of physical mechanisms and context from documentation.
- outcome: abstained A2_INSUFFICIENT_EVIDENCE; confidence 0.10 Low
- trace: router (0.00s) → rag (0.78s) → precheck (1.49s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → abstain (0.00s)
- answer: The retrieved evidence does not cover why high wind speed reduces PV output by around 30 %.

