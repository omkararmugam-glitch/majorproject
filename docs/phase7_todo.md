# Phase 7 plan and to-do (free tier; recorded during Phases 2-4)

## Constraints (free-tier decisions, 2026-11-21)

- **No LLM judge.** Factual accuracy and faithfulness on the 18-question TEST split are graded by
  hand for all three systems (54 answers): `python scripts/grading_harness.py export` writes a blinded
  CSV (system codes A/B/C, key in a separate file); `... score` validates and scores it.
- **Efficiency metrics:** primary = API calls per question and tokens per question (input/output),
  from the call log, which tags every call with `run_id` and `question_id`. Secondary = wall-clock
  latency, always labelled as a free-tier measurement, not representative of production.
- **Ablations run on a fixed 30-question DEV subset** (`benchmark.json` → `ablation_subset`: 5/4/4/5/4/4/4
  by type, disjoint from the test split). Every ablation table states n = 30. Hand grading covers only
  the 54 test answers, so ablation metrics are the mechanical ones (numerical fidelity, abstention and
  premise-rejection behaviour, verification pass rate, citation correctness by the local verifier).
- **Call budget:** `src/llm_budget.py` counts every API attempt per Pacific day per model and
  refuses to start a run whose worst case exceeds what is left (`CFG.LLM_DAILY_CALL_LIMIT`).

## Phase 7 call estimate (dry run of 2026-11-22, no API call)

`python scripts/run_phase7.py` recomputes this; `--execute` refuses if the worst case does not fit today's quota.

| Split | Configuration | questions | expected | worst (logical) |
|---|---|---:|---:|---:|
| test | LLM-only | 18 | 18 | 18 |
| test | RAG + LLM | 18 | 18 | 18 |
| test | proposed | 18 | 34 | 54 |
| dev | full system (ablation reference) | 30 | 10 | 15 |
| dev | minus verification | 30 | 0 | 0 |
| dev | minus reranking | 30 | 29 | 49 |
| dev | minus hybrid retrieval (dense only) | 30 | 18 | 31 |
| dev | minus claim-type routing | 30 | 4 | 9 |
| dev | minus confidence-based abstention | 30 | 1 | 2 |
| | **Total** | | **131** | **196** |

Every worst-case call retried once = 392 API attempts, inside the 450/day limit.

## To-do

1. **Re-pool retrieval relevance labels on the current index** before the final evaluation (labels
   were judged on the pre-column-fix index; post-fix pooled scores are understated). Recorded as a
   known pending step in `artifacts/retrieval_eval.md`.
2. **Sweep the A6 false-premise contradiction threshold** (`CFG.A6_CONTRADICTION_THRESHOLD`, 0.6 vs
   verification's 0.8) and report precision / recall across the range as a figure; choose the
   operating point on the dev split only.
3. **Report numerical fidelity and predictive accuracy separately**, with the definition from
   `benchmark.json` (`metric_definitions.numerical_fidelity`) and the cross-reference to Part A's
   held-out test MAE (`predictive_accuracy`: 4.68 W with a timestamp, 5.62 W without).
4. **Decide how to describe the test split before running**: 12 of the 18 questions were exposed during
   development (`docs/methodology.md`, 1.1).
5. **After grading**: calibration (reliability diagram, ECE, risk-coverage, per-component correlation) and
   the failure analysis. Known cases for the latter: T2-11 (the synthesis wrote "a specified percentage" in
   place of the figure), T4-05 / T4-14 (router drops inputs beside a timestamp), T7-03, T2-08 (A3).
