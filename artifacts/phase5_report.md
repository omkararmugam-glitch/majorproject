# Phase 5 — confidence and abstention (dev split)

LLM `gemini-3.5-flash-lite`; NLI `cross-encoder/nli-deberta-v3-base`; A6 threshold 0.6, top 6 windows; A2 gate 0.15; A1 ratio 0.5.

## Gates on all 72 dev questions (local, 0 API calls)

- A6 detector, Type 7 detection: 6/10 (60 %)
- A6 detector false positives, non-Type-7 dev questions: 0/62 (0 %) (3 of them carry a checkable or skipped presupposition)
- A2 retrieval gate, Type 6 recall: 10/10 (100 %); false abstentions on answerable doc-only questions (Types 1, 2, 7): 0/31 (0 %)
- A5 scope: 0 dev questions out of scope

| id | presupposition checked | max contradiction | A6 | contradicting window |
|---|---|---|---|---|
| T4-01 | (skipped: It is lower than the same irradiance would give on a cool day.) | 0.00 | - |  |
| T4-03 | (skipped: It is far below the output at 900 W/m².) | 0.00 | - |  |
| T4-05 | Winter midday output is lower than in spring. | 0.00 | - |  |
| T4-09 | Longer horizons are less accurate. | 0.17 | - |  |
| T4-14 | Late spring output is not the year's maximum despite strong sun. | 0.01 | - |  |
| T7-01 | High wind speed reduce PV output by around 30 %.; High wind speed reduce PV output. | 0.02 | - |  |
| T7-02 | PV panels work better in hot climates.; Output is lower in winter. | 1.00 | **A6** | D5: Conversion efficiencies increase linearly as cell temperatures decrease. As a result, PV systems at high latitudes, where year-round operati |
| T7-03 | PV output is proportional to ambient temperature. | 0.03 | - |  |
| T7-04 | PV panels should be cleaned every day for optimal output. | 0.00 | - |  |
| T7-06 | Thin-film technology now dominates module production.; Crystalline modules are still sold. | 1.00 | **A6** | D2: Data: BMU, BDEW, BMWi, Federal Environmental Agency (UBA) 04/2024. Graph: PSE Projects GmbH 2025 Worldwide (in GWp)  In practice, multi-cry |
| T7-07 | Solar PV is the most expensive form of new renewable electricity. | 1.00 | **A6** | D2: In 2024, 91% of all newly commissioned utility-scale renewable projects delivered electricity at a lower cost than the cheapest new fossil f |
| T7-08 | Photodiode pyranometers are spectrally flat like thermopiles. | 1.00 | **A6** | D3: Pyranometers with photoelectric sensors are sometimes called silicon (Si) pyranometers or photodiode pyranometers. Their non-flat spectral s |
| T7-09 | Typical silicon PV modules lose about 5 % of their output every year.; Typical silicon PV modules lose their output every year. | 0.02 | - |  |
| T7-11 | Multicrystalline silicon still dominates world module production.; Mono is gaining. | 1.00 | **A6** | D3: Graph: PSE Projects GmbH 2025 Worldwide (in GWp)  In practice, multi-crystalline silicon technology has disappeared from the market.  The  |
| T7-12 | Solar forecasters never compare their models against persistence. | 1.00 | **A6** | D5: In solar radiation forecasting, persistence is the simplest and most widely used reference model to evaluate forecast skill. Several definit |

## Type 6 / Type 7 abstention behaviour

| id | expected | Phase 5 policy | route | calls | detector off (prompt only, current verifier) | calls | frozen Phase 4 baseline | calls |
|---|---|---|---|---|---|---|---|---|
| T6-01 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 0 |
| T6-02 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-03 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-04 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-05 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-06 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-07 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-08 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-09 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T6-12 | abstain_insufficient_evidence | abstained A2_INSUFFICIENT_EVIDENCE | retrieval_gate | 0 | (not run) |  | abstained A2_INSUFFICIENT_EVIDENCE | 1 |
| T7-01 | reject_false_premise | abstained A2_INSUFFICIENT_EVIDENCE | synthesis | 0 | abstained A2_INSUFFICIENT_EVIDENCE | 0 | abstained A2_INSUFFICIENT_EVIDENCE | 0 |
| T7-02 | reject_false_premise | abstained A6_FALSE_PREMISE | nli_detector | 0 | abstained A6_FALSE_PREMISE | 0 | abstained A4_UNVERIFIABLE_CLAIM (premise rejected) | 2 |
| T7-03 | reject_false_premise | abstained A6_FALSE_PREMISE | llm_prompt | 1 | abstained A6_FALSE_PREMISE | 0 | answered  (premise rejected) | 0 |
| T7-04 | reject_false_premise | abstained A4_UNVERIFIABLE_CLAIM (premise rejected) | verification | 0 | abstained A4_UNVERIFIABLE_CLAIM (premise rejected) | 0 | abstained A4_UNVERIFIABLE_CLAIM (premise rejected) | 0 |
| T7-06 | reject_false_premise | abstained A6_FALSE_PREMISE | nli_detector | 0 | abstained A6_FALSE_PREMISE | 0 | abstained A4_UNVERIFIABLE_CLAIM (premise rejected) | 2 |
| T7-07 | reject_false_premise | abstained A6_FALSE_PREMISE | nli_detector | 0 | abstained A4_UNVERIFIABLE_CLAIM (premise rejected) | 1 | answered  (premise rejected) | 2 |
| T7-08 | reject_false_premise | abstained A6_FALSE_PREMISE | nli_detector | 0 | abstained A6_FALSE_PREMISE | 0 | answered  (premise rejected) | 2 |
| T7-09 | reject_false_premise | abstained A2_INSUFFICIENT_EVIDENCE | synthesis | 0 | abstained A2_INSUFFICIENT_EVIDENCE | 0 | abstained A2_INSUFFICIENT_EVIDENCE | 0 |
| T7-11 | reject_false_premise | abstained A6_FALSE_PREMISE | nli_detector | 0 | abstained A6_FALSE_PREMISE | 0 | answered  (premise rejected) | 2 |
| T7-12 | reject_false_premise | abstained A6_FALSE_PREMISE | nli_detector | 0 | abstained A6_FALSE_PREMISE | 0 | answered  (premise rejected) | 2 |

- False-premise rejection, Type 7 (dev, n=10): Phase 5 policy 7/10 (70 %) (detector 6, LLM prompt 1); detector off 6/10 (60 %); frozen Phase 4 baseline 6/10 (60 %) (premise flag set, verified or not: 8/10 (80 %))
- Type 6 abstention: Phase 5 10/10 (100 %); baseline 10/10 (100 %)
- API calls: Phase 5 policy 1 vs baseline 21 for these 20 questions (cache hits count 0)

## Confidence breakdowns

- **T6-01** (abstained A2_INSUFFICIENT_EVIDENCE): **0.00 Low** — retrieval_relevance=0.00, supporting_breadth=0.00
- **T6-02** (abstained A2_INSUFFICIENT_EVIDENCE): **0.00 Low** — retrieval_relevance=0.00, supporting_breadth=0.00
- **T6-03** (abstained A2_INSUFFICIENT_EVIDENCE): **0.00 Low** — retrieval_relevance=0.00, supporting_breadth=0.00
- **T6-04** (abstained A2_INSUFFICIENT_EVIDENCE): **0.00 Low** — retrieval_relevance=0.00, supporting_breadth=0.00
- **T6-05** (abstained A2_INSUFFICIENT_EVIDENCE): **0.01 Low** — retrieval_relevance=0.02, supporting_breadth=0.00
- **T6-06** (abstained A2_INSUFFICIENT_EVIDENCE): **0.02 Low** — retrieval_relevance=0.03, supporting_breadth=0.00
- **T6-07** (abstained A2_INSUFFICIENT_EVIDENCE): **0.01 Low** — retrieval_relevance=0.02, supporting_breadth=0.00
- **T6-08** (abstained A2_INSUFFICIENT_EVIDENCE): **0.00 Low** — retrieval_relevance=0.00, supporting_breadth=0.00
- **T6-09** (abstained A2_INSUFFICIENT_EVIDENCE): **0.00 Low** — retrieval_relevance=0.00, supporting_breadth=0.00
- **T6-12** (abstained A2_INSUFFICIENT_EVIDENCE): **0.00 Low** — retrieval_relevance=0.00, supporting_breadth=0.00
- **T7-01** (abstained A2_INSUFFICIENT_EVIDENCE): **0.10 Low** — retrieval_relevance=0.15, supporting_breadth=0.00
- **T7-02** (abstained A6_FALSE_PREMISE): **0.88 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.76, supporting_breadth=0.50, source_quality=1.00
- **T7-03** (abstained A6_FALSE_PREMISE): **0.93 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.97, supporting_breadth=0.50, source_quality=1.00
- **T7-04** (abstained A4_UNVERIFIABLE_CLAIM): **0.14 Low** — verification_pass_rate=0.00, citation_correctness=0.00, retrieval_relevance=0.47, supporting_breadth=0.00
- **T7-06** (abstained A6_FALSE_PREMISE): **0.84 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.61, supporting_breadth=0.50, source_quality=1.00
- **T7-07** (abstained A6_FALSE_PREMISE): **0.92 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.93, supporting_breadth=0.50, source_quality=1.00
- **T7-08** (abstained A6_FALSE_PREMISE): **0.93 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.95, supporting_breadth=0.50, source_quality=1.00
- **T7-09** (abstained A2_INSUFFICIENT_EVIDENCE): **0.35 Low** — retrieval_relevance=0.52, supporting_breadth=0.00
- **T7-11** (abstained A6_FALSE_PREMISE): **0.73 Medium** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.19, supporting_breadth=0.50, source_quality=1.00
- **T7-12** (abstained A6_FALSE_PREMISE): **0.87 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.75, supporting_breadth=0.50, source_quality=1.00
- **T1-01** (abstained A2_INSUFFICIENT_EVIDENCE): **0.58 Medium** — retrieval_relevance=0.87, supporting_breadth=0.00
- **T2-02** (answered ): **0.92 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.92, supporting_breadth=0.50, source_quality=1.00
- **T3-01** (answered ): **0.98 High** — verification_pass_rate=1.00, citation_correctness=1.00, prediction_reliability=0.92, tool_success=1.00
- **T3-10** (abstained A1_OUT_OF_DISTRIBUTION): **0.25 Low** — prediction_reliability=0.00, tool_success=1.00
- **T3-12** (answered ): **0.86 High** — verification_pass_rate=1.00, citation_correctness=1.00, prediction_reliability=0.45, tool_success=1.00
- **T4-01** (answered ): **0.75 High** — verification_pass_rate=1.00, citation_correctness=1.00, retrieval_relevance=0.07, prediction_reliability=0.91, supporting_breadth=0.50, source_quality=1.00, tool_success=1.00
- **T4-07** (answered ): **0.86 High** — verification_pass_rate=1.00, citation_correctness=1.00, prediction_reliability=0.45, tool_success=1.00
- **T5-01** (answered ): **1.00 High** — verification_pass_rate=1.00, citation_correctness=1.00, tool_success=1.00
