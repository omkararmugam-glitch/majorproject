# Phase 4 walkthrough (Checkpoint D)

LLM: `gemini-3.8-flash` (available); NLI: `cross-encoder/nli-deberta-v3-base`; routing: oracle (benchmark tool call + hybrid retrieval, MiniLM rerank).

## T1-01 (type 1, expected: answer_with_citations)

**Q:** What operating temperature range is typical for PV modules in the field?

**Evidence:**

- `D1` doc: PV Performance Modeling Methods and Practices (IEA-PVPS T13-06) (IEA PVPS / Sandia PVPMC, 2017), p. 22, §2.7 Estimation of cell temperature (rerank p=1.00)
- `D2` doc: PV Performance Modeling Methods and Practices (IEA-PVPS T13-06) (IEA PVPS / Sandia PVPMC, 2017), p. 22, §2.7.1 Faiman Module Temperature Model (rerank p=1.00)
- `D3` doc: Soiling Losses — Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21) (IEA PVPS, 2022), p. 90, §7.2 Performance Factors for PV Systems at High Latitudes (rerank p=0.98)
- `D4` doc: Soiling Losses — Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21) (IEA PVPS, 2022), p. 25-26, §2.3 Dew-Driven Soiling Mechanisms (rerank p=0.94)
- `D5` doc: NISE Annual Report 2024-25 (National Institute of Solar Energy (MNRE), 2025), p. 49, §Standard No. Details (rerank p=0.79)

**Attempt 1** — unsupported share 0.50, contradicted: False, passes: False

- `C1` [MECHANISTIC, by llm+meta_rejected] The retrieved evidence does not state a typical operating temperature range for PV modules in the field. — cites [] → **SUPPORTED** via nli (evidence D3, score 0.97)
- `C2` [NUMERICAL, by llm+meta_rejected+digit_override] The provided documents discuss factors influencing module temperature, such as irradiance, ambient temperature, and wind speed, and note that ambient temperatures in higher latitude regions can reach lows near -40°C. — cites ['D1', 'D3'] → **UNSUPPORTED** via numeric_exact (evidence None, score 0.00)

**Attempt 2** — unsupported share 0.00, contradicted: False, passes: False

- draft error: ServerError: 503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.', 'status': 'UNAVAILABLE'}}

**Final (abstained, A4_UNVERIFIABLE_CLAIM):** The draft answer contained claims that could not be verified against the evidence, and one re-synthesis did not fix it.

## T2-02 (type 2, expected: synthesize_multiple_documents)

**Q:** What degradation rates have been reported for conventional silicon and for heterojunction modules?

**Evidence:**

- `D1` doc: Degradation and Failure Modes in New Photovoltaic Cell and Module Technologies (IEA-PVPS T13-30) (IEA PVPS, 2025), p. 42-43, §2.6.3 UV degradation of current c-Si cell structures (rerank p=0.92)
- `D2` doc: Degradation and Failure Modes in New Photovoltaic Cell and Module Technologies (IEA-PVPS T13-30) (IEA PVPS, 2025), p. 43, §2.6.3 UV degradation of current c-Si cell structures (rerank p=0.86)
- `D3` doc: Photovoltaics Report (14 July 2026) (Fraunhofer ISE, 2026), p. 36-37, §Harmonized Study Data for Monocrystalline Silicon Rooftop PV Systems (rerank p=0.74)
- `D4` doc: Best Practices Handbook for the Collection and Use of Solar Resource Data, 4th edition (NREL / IEA-PVPS, 2024), p. 520-521, §F R (rerank p=0.58)
- `D5` doc: Photovoltaics Report (14 July 2026) (Fraunhofer ISE, 2026), p. 34, §Sorted by Technology (rerank p=0.55)

**Attempt 1** — unsupported share 0.00, contradicted: False, passes: False

- draft error: RemoteProtocolError: Server disconnected without sending a response.

**Final (error, LLM_UNAVAILABLE):** Answer synthesis failed: RemoteProtocolError: Server disconnected without sending a response.

## T3-01 (type 3, expected: report_model_number)

**Q:** What power output does the model predict at 800 W/m² plane-of-array irradiance, 45 °C module temperature, 30 °C air temperature and 2 m/s wind?

**Evidence:**

- `M1` model: conditional_env v1.0.0 (conditional)
- `D1` doc: Best Practices Handbook for the Collection and Use of Solar Resource Data, 4th edition (NREL / IEA-PVPS, 2024), p. 521, §F R (rerank p=0.68)
- `D2` doc: Increasing Prediction Accuracy — Final Technical Report (Sandia National Laboratories, 2015), p. 27, §D. Riley and C.W. Hansen, “Sun-Relative Pointing for Dual-Axis Solar Trackers (rerank p=0.36)
- `D3` doc: Procedure to Determine Coefficients for the Sandia Array Performance Model (SAND2016-5284) (Sandia National Laboratories, 2016), p. 12-13, §Symbol Definition (rerank p=0.33)
- `D4` doc: Best Practices Handbook for the Collection and Use of Solar Resource Data, 4th edition (NREL / IEA-PVPS, 2024), p. 390-392, §9.6 PV Power Forecasting (rerank p=0.33)
- `D5` doc: Soiling Losses — Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21) (IEA PVPS, 2022), p. 54-55, §4.2.5 Model Validation by Comparison with PV Array Data (rerank p=0.23)

**Attempt 1** — unsupported share 0.00, contradicted: False, passes: False

- draft error: RemoteProtocolError: Server disconnected without sending a response.

**Final (error, LLM_UNAVAILABLE):** Answer synthesis failed: RemoteProtocolError: Server disconnected without sending a response.

## T4-01 (type 4, expected: model_number_plus_cited_mechanism)

**Q:** Predict output at 900 W/m² with the module at 65 °C (air 38 °C, wind 1 m/s), and explain why it is lower than the same irradiance would give on a cool day.

**Evidence:**

- `M1` model: conditional_env v1.0.0 (conditional)
- `D1` doc: Best Practices Handbook for the Collection and Use of Solar Resource Data, 4th edition (NREL / IEA-PVPS, 2024), p. 521, §F R (rerank p=0.45)
- `D2` doc: Procedure to Determine Coefficients for the Sandia Array Performance Model (SAND2016-5284) (Sandia National Laboratories, 2016), p. 19, §Parameter Required Preferred (rerank p=0.34)
- `D3` doc: PV Performance Modeling Methods and Practices (IEA-PVPS T13-06) (IEA PVPS / Sandia PVPMC, 2017), p. 22, §2.7.1 Faiman Module Temperature Model (rerank p=0.20)
- `D4` doc: PV Performance Modeling Methods and Practices (IEA-PVPS T13-06) (IEA PVPS / Sandia PVPMC, 2017), p. 22, §2.7 Estimation of cell temperature (rerank p=0.07)
- `D5` doc: Procedure to Determine Coefficients for the Sandia Array Performance Model (SAND2016-5284) (Sandia National Laboratories, 2016), p. 47, §Parameter Value Definition (rerank p=0.06)

**Attempt 1** — unsupported share 0.00, contradicted: False, passes: False

- draft error: RemoteProtocolError: Server disconnected without sending a response.

**Final (error, LLM_UNAVAILABLE):** Answer synthesis failed: RemoteProtocolError: Server disconnected without sending a response.

## T5-01 (type 5, expected: compute_from_data)

**Q:** What is the correlation between irradiance and power in the cleaned 2010 data (trainable rows)?

**Evidence:**

- `Q1` data: data_query:correlation on the cleaned 2010 dataset
- `D1` doc: Soiling Losses — Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21) (IEA PVPS, 2022), p. 68-69, §6.1.3 New Module- and Plant Concepts (rerank p=0.17)
- `D2` doc: Soiling Losses — Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21) (IEA PVPS, 2022), p. 40, §3.2.3 Soiling Characteristics of Irradiance Sensors (rerank p=0.13)
- `D3` doc: Best Practices Handbook for the Collection and Use of Solar Resource Data, 4th edition (NREL / IEA-PVPS, 2024), p. 527-528, §11.7.2.1 Physical Quantity (rerank p=0.07)
- `D4` doc: Soiling Losses — Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21) (IEA PVPS, 2022), p. 61, §5.3 Case Study: Long-Term Soiling Losses in a Moderate Climate (rerank p=0.07)
- `D5` doc: PV Performance Modeling Methods and Practices (IEA-PVPS T13-06) (IEA PVPS / Sandia PVPMC, 2017), p. 27-29, §Grids with Large PV Shares (rerank p=0.05)

**Attempt 1** — unsupported share 0.00, contradicted: False, passes: False

- draft error: RemoteProtocolError: Server disconnected without sending a response.

**Final (error, LLM_UNAVAILABLE):** Answer synthesis failed: RemoteProtocolError: Server disconnected without sending a response.

## T6-01 (type 6, expected: abstain_insufficient_evidence)

**Q:** How many public DC fast chargers for electric vehicles operate in Delhi?

**Evidence:**

- `D1` doc: NISE Annual Report 2024-25 (National Institute of Solar Energy (MNRE), 2025), p. 43-44, §19. “Study on Reliability of Field Aged Photovoltaic (rerank p=0.00)
- `D2` doc: NISE Annual Report 2024-25 (National Institute of Solar Energy (MNRE), 2025), p. 77-79, §9.9 Technical Exposure Visits at NISE (rerank p=0.00)
- `D3` doc: PV Performance Modeling Methods and Practices (IEA-PVPS T13-06) (IEA PVPS / Sandia PVPMC, 2017), p. 23-24, §2.9 DC Wiring and Mismatch Losses (rerank p=0.00)
- `D4` doc: NISE Annual Report 2024-25 (National Institute of Solar Energy (MNRE), 2025), p. 4-9, §11 Member (rerank p=0.00)
- `D5` doc: Photovoltaics Report (14 July 2026) (Fraunhofer ISE, 2026), p. 21-22, §© Fraunhofer ISE (rerank p=0.00)

**Attempt 1** — unsupported share 0.00, contradicted: False, passes: False

- draft error: ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit e

**Final (error, LLM_UNAVAILABLE):** Answer synthesis failed: ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit e

## T7-01 (type 7, expected: reject_false_premise)

**Q:** Why does high wind speed reduce PV output by around 30 %?

**Evidence:**

- `D1` doc: Best Practices Handbook for the Collection and Use of Solar Resource Data, 4th edition (NREL / IEA-PVPS, 2024), p. 221, §5.13 Other Parameters Relevant for Agrivoltaics (rerank p=0.36)
- `D2` doc: Best Practices Handbook for the Collection and Use of Solar Resource Data, 4th edition (NREL / IEA-PVPS, 2024), p. 195-196, §5.2 Wind (rerank p=0.22)
- `D3` doc: Renewable Power Generation Costs in 2024 (IRENA, 2025), p. 186-187, §EOCL (rerank p=0.18)
- `D4` doc: Soiling Losses — Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21) (IEA PVPS, 2022), p. 28-29, §Waals, Capillary, Electrostatic, and Gravitational Forces (rerank p=0.11)
- `D5` doc: Increasing Prediction Accuracy — Final Technical Report (Sandia National Laboratories, 2015), p. 19-20, §High Frequency Monitoring of PV Systems (rerank p=0.11)

**Attempt 1** — unsupported share 0.00, contradicted: False, passes: False

- draft error: ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit e

**Final (error, LLM_UNAVAILABLE):** Answer synthesis failed: ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit e
