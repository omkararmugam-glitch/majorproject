# Phase 7 to-do (recorded during Phases 2-4; do not act on before Phase 7)

1. **Re-pool retrieval relevance labels on the current index.** The pooled labels in
   `data/benchmark/retrieval_testset.json` were judged on the index built before column-aware
   extraction (2026-11-20). Chunks that only became retrievable afterwards were never judged, so
   post-fix pooled scores are understated. Before the final evaluation, judge the union of every
   configuration's top 5 on the current index against the same rule (the chunk states the answer)
   and add anything newly relevant. Recorded as a known pending step in `artifacts/retrieval_eval.md`.

2. **Sweep the A6 false-premise contradiction threshold.** `CFG.A6_CONTRADICTION_THRESHOLD` (0.6)
   is deliberately lower than `CFG.VERIFY_CONTRADICTION_THRESHOLD` (0.8) because missing a false
   premise is the costlier error. In Phase 7, sweep it (e.g. 0.3-0.95) on the false-premise and
   sound-premise questions and report precision / recall across the range as a figure, choosing the
   operating point on the dev split only.

3. **Report numerical fidelity and predictive accuracy separately**, with the definition from
   `data/benchmark/benchmark.json` (`metric_definitions.numerical_fidelity`) and a cross-reference to
   Part A's held-out test MAE (benchmark `predictive_accuracy`). Never label fidelity as "accuracy".
