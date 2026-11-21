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

## Revised Phase 7 call estimate (logical calls; each may cost up to 2 attempts with 1 retry)

Per question: LLM-only 1; RAG + LLM 1; proposed = router 1 + synthesis 1 + at most 1 re-synthesis = 1-3.
Claim typing, verification, A6 premise detection and confidence are local (0 calls). Identical prompts
are served from the cache (0 calls).

| Part | Worst case | Expected (re-synthesis on half the questions) |
|---|---:|---:|
| Main comparison, 18 test questions: LLM-only | 18 | 18 |
| RAG + LLM | 18 | 18 |
| Proposed | 54 | 45 |
| Ablation baseline: proposed on the 30-question subset | 90 | 75 |
| − verification (first draft identical → cached; no re-synthesis) | 0 | 0 |
| − confidence-based abstention (same drafts and feedback → cached) | 0 | 0 |
| − claim-type routing (one verifier): re-synthesis feedback differs | 30 | 15 |
| − reranking (different evidence → new drafts) | 60 | 45 |
| − hybrid retrieval, dense only (different evidence) | 60 | 45 |
| A6 threshold sweep, calibration (local) | 0 | 0 |
| **Total** | **330** | **261** |

At the observed `gemini-3.8-flash` free limit of 20 calls/day that is 17 days worst case, 13 expected,
before transient retries. Not included: Phase 5/6 development runs (Checkpoint F routing accuracy alone
is one router call per dev question, 72). The single largest saving would be a LOCAL router (rules,
like claim typing): −48 calls in Phase 7 and −72 in Phase 6.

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
