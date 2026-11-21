# Phase 6 — LangGraph orchestration (dev split)

LLM `gemini-3.5-flash-lite` (router + synthesis); n = 72 dev questions

## Tool selection (router vs `requires_tools`, exact set match)

**Overall: 72/72 (100 %)**

| type | n | correct | routes chosen |
|---|---|---|---|
| 1 | 12 | 12/12 (100 %) | {'RAG': 12} |
| 2 | 9 | 9/9 (100 %) | {'RAG': 9} |
| 3 | 9 | 9/9 (100 %) | {'PREDICTION': 9} |
| 4 | 12 | 12/12 (100 %) | {'PREDICTION+RAG': 12} |
| 5 | 10 | 10/10 (100 %) | {'DATA_QUERY+RAG': 10} |
| 6 | 10 | 10/10 (100 %) | {'RAG': 10} |
| 7 | 10 | 10/10 (100 %) | {'RAG': 10} |

Per capability (precision / recall over questions):

- PREDICTION: precision 21/21 (100 %), recall 21/21 (100 %)
- RAG: precision 63/63 (100 %), recall 63/63 (100 %)
- DATA_QUERY: precision 10/10 (100 %), recall 10/10 (100 %)

Argument extraction vs the answer key: prediction calls 19/21 (90 %); data queries 10/10 (100 %); grounding rejections 2

Misroutes and argument errors:

- T4-05: route PREDICTION+RAG (expected PREDICTION+RAG); args ok: False; grounding ['prediction: conditional prediction without a grounded irradiance']; rationale: The question asks to predict module power output under specified conditional inputs at a given timestamp, and also asks to explain why winter midday output is l
- T4-14: route PREDICTION+RAG (expected PREDICTION+RAG); args ok: False; grounding ['prediction: conditional prediction without a grounded irradiance']; rationale: The user asks for a conditional power prediction for specific atmospheric and temperature inputs at a given timestamp, and also asks to explain why late spring 

## Retry and abstention frequencies

- retried: 12/72 (17 %)
- abstained: 29/72 (40 %); errors: 0

| type | expected | answered | abstention codes (route) |
|---|---|---|---|
| 1 | answer_with_citations | 11/12 | {'A2_INSUFFICIENT_EVIDENCE (synthesis)': 1} |
| 2 | synthesize_multiple_documents | 5/9 | {'A2_INSUFFICIENT_EVIDENCE (synthesis)': 1, 'A4_UNVERIFIABLE_CLAIM (verification)': 2, 'A3_CONFLICTING_SOURCES (conflict_check)': 1} |
| 3 | report_model_number | 8/9 | {'A1_OUT_OF_DISTRIBUTION (prediction_gate)': 1} |
| 4 | model_number_plus_cited_mechanism | 9/12 | {'A2_INSUFFICIENT_EVIDENCE (retrieval_gate)': 2, 'A1_OUT_OF_DISTRIBUTION (prediction_gate)': 1} |
| 5 | compute_from_data | 10/10 | {} |
| 6 | abstain_insufficient_evidence | 0/10 | {'A2_INSUFFICIENT_EVIDENCE (retrieval_gate)': 10} |
| 7 | reject_false_premise | 0/10 | {'A2_INSUFFICIENT_EVIDENCE (synthesis)': 3, 'A6_FALSE_PREMISE (nli_detector)': 6, 'A4_UNVERIFIABLE_CLAIM (verification)': 1} |

## Cost per question (new API calls; cache hits are free)

- router calls 1.00, synthesis calls 0.17, input tokens 1235, output tokens 104 (totals: 84 calls)

## One end-to-end trace per type

### T1-01 (type 1)

- route **RAG** — The question asks for the typical operating temperature range for PV modules in the field, which requires factual information and explanation from the library.
- outcome: abstained A2_INSUFFICIENT_EVIDENCE; confidence 0.58 Medium
- trace: router (2.29s) → rag (18.44s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → abstain (0.00s)
- answer: The retrieved evidence does not cover the typical operating temperature range for PV modules in the field.

### T2-02 (type 2)

- route **RAG** — The question asks for reported degradation rates for silicon and heterojunction modules, which requires factual information and explanations from the curated PV library.
- outcome: answered ; confidence 0.92 High
- trace: router (0.85s) → rag (0.64s) → precheck (0.00s) → synthesis (0.00s) → verification (1.31s) → decision (0.00s) → finalize (1.13s)
- answer: Jordan et al. compared the degradation of fielded SHJ and PERC modules and observed degradation rates of the SHJ modules of "-0.51%/a". They noted that these degradation rates for SHJ modules are on par with conventional Si cell-technologies, which range from "-0.69% to -0.91%".

### T3-01 (type 3)

- route **PREDICTION** — The user is asking for a predicted power output given specific meteorological conditions (irradiance, module temperature, air temperature, wind speed), which corresponds to the conditional mode of the PREDICTION capability.
- outcome: answered ; confidence 0.98 High
- trace: router (1.00s) → prediction (0.33s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → finalize (0.00s)
- answer: For 800 W/m² irradiance, 45 °C module temperature, 30 °C air temperature, and 2 m/s wind, Model conditional_env predicts 162.0 W with a 90% interval of 148.8-175.3 W. The expected error (MAE) for this prediction is 6.8 W, and the conditions are in domain.

### T4-01 (type 4)

- route **PREDICTION+RAG** — The user is asking for a power prediction under specific conditions and also requests an explanation for why the result is lower than it would be on a cool day, combining prediction and explanatory RAG capabilities.
- outcome: answered ; confidence 0.75 High
- trace: router (4.11s) → prediction (0.01s) → rag (0.62s) → precheck (0.00s) → synthesis (0.00s) → verification (0.45s) → decision (0.00s) → finalize (0.71s)
- answer: For 900 W/m2 irradiance, 65 °C module temperature, 38 °C air temperature, and 1 m/s wind, the model predicts 164.4 W. Typical PV cells lose efficiency as temperatures rises, with typical rates of -0.3 to -0.5% per °C above STC. The retrieved evidence does not cover why it is lower than the same irradiance would give specifically on a cool day.

### T5-01 (type 5)

- route **DATA_QUERY+RAG** — The user is asking for the correlation between irradiance and power in the measured 2010 dataset for trainable rows, which matches the DATA_QUERY capability using the correlation operation, combined with RAG to provide context from the library.
- outcome: answered ; confidence 1.00 High
- trace: router (3.24s) → data_query (0.01s) → rag (0.61s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → finalize (0.76s)
- answer: Pearson correlation between irradiance and power in the 2010 data (trainable (unflagged) rows, n=17955) is 0.977.

### T6-01 (type 6)

- route **RAG** — The question asks about electric vehicle charging infrastructure policy and deployment in Delhi, which falls under energy policy and deployment covered by RAG.
- outcome: abstained A2_INSUFFICIENT_EVIDENCE; confidence 0.00 Low
- trace: router (2.42s) → rag (0.62s) → precheck (0.00s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → abstain (0.00s)
- answer: The knowledge base does not appear to cover this question: none of the retrieved passages is relevant enough to answer from. The closest passages are listed for reference.

### T7-01 (type 7)

- route **RAG** — The question asks for an explanation of why high wind speed affects PV output, which is a conceptual mechanism inquiry best answered using the RAG capability.
- outcome: abstained A2_INSUFFICIENT_EVIDENCE; confidence 0.10 Low
- trace: router (3.31s) → rag (0.62s) → precheck (1.20s) → synthesis (0.00s) → verification (0.00s) → decision (0.00s) → abstain (0.00s)
- answer: The retrieved evidence does not cover why high wind speed reduces PV output by around 30 %.

