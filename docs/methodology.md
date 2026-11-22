# Methodology: verifier findings, grading rules and disclosures

Recorded on 2026-11-22, before any Phase 7 run. The Phase 7 report includes this file verbatim.

## 1. Disclosures

### 1.1 The held-out split was exposed during development

The 18 test questions were never sent to the LLM or run through the full pipeline before Phase 7. They were
**not unseen**. During Phases 5 and 6 the AI assistant that developed the system printed details of **12 of
the 18** while designing components:

| Questions | What was seen | When, and what was being designed |
|---|---|---|
| T6-10, T6-11, T7-05, T7-10 | question text; for Type 7 also the contradicting-source patterns | Phase 5, before the A6 detector and A2 gate |
| T4-02, T7-05, T7-10 | output of the presupposition extractor | Phase 5, while its rules were being edited; the magnitude-stripping edit followed a faulty output visible on both T4-02 and dev T4-03 |
| T3-06, T3-09, T3-11, T4-02, T4-08, T4-11 | tool arguments, predictions, error ratios, out-of-domain flags | Phase 5, before the A1 rule |
| T3-09, T4-08 | question text; failure of the A5 scope check | Phase 5; the scope vocabulary was then widened and both passed |
| T3-06, T3-09, T3-11, T4-02, T4-08, T4-11, T5-05, T5-06 | tool-call and data-query specifications | Phase 6, before the router schema and prompt |

Only the three Type 1 and three Type 2 test questions were not displayed in those phases. The same assistant
also drafted all 90 benchmark questions in Phase 3. Test results must therefore be described as "held out from
execution", not as "unseen", and those for Types 3-7 may be optimistic.

### 1.2 The router's action space was narrowed using the benchmark

The router's action space was narrowed using knowledge of the benchmark's routing patterns: DATA_QUERY-only
was removed and "no tool" was restricted to non-energy questions. **This inflates tool-selection accuracy.**
The same 72 dev questions scored 63/72 before the change and 72/72 after it; the second figure is not a
generalisation estimate. The prompt was also changed to copy every stated input when a timestamp is present.

### 1.3 A3 (conflicting sources) is implemented but unvalidated

A3 fired once in the Phase 6 dev run and it was a false positive (T2-08: contradiction 0.92, window similarity
0.749). No similarity threshold separated it from the genuine A6 contradictions (similarity 0.695-0.884).

* That comparison concerns similarity only. The genuine A6 contradiction probabilities were 0.988-1.000, so
  a higher contradiction threshold would have excluded this one case. It was not adopted: tuning on one case
  would be overfitting.
* After the multi-document fix, the first draft of T2-08 passes verification and A3 fires on a different
  claim, also falsely (0.983, an unrelated sentence about soiling of sensors). On dev A3 has no true positive
  and two false positives, both on one question.
* With jointly supported claims A3 excludes only the first supporting document from the conflict search.

A3 is reported as implemented but unvalidated and is left unchanged.

### 1.4 Other choices made on the dev split

* A2 retrieval gate 0.15: set in the gap between dev Type 6 (maximum 0.068) and answerable doc-only questions
  (minimum 0.357).
* A6: the window strategy was chosen on dev. Its reported "0/62 false positives" rests on very few trials:
  only 3 non-Type-7 dev questions had a presupposition the detector could check.
* Verifier windows, the joint-premise rule, partial answers and the synthesis prompt were all developed on dev.
  The ablations also run on dev; their differences are informative, their levels are optimistic.
* `Policy.phase4()` no longer reproduces Checkpoint D, because claim extraction and verification changed later.
  The frozen files in `artifacts/results/ablation_baselines/` are the baseline of record.

## 2. Verifier findings

### 2.1 Window size changes NLI verdicts

`cross-encoder/nli-deberta-v3-base` scored claims copied verbatim from a passage **neutral at 1.00** when the
source sentence sat inside a three-sentence window, and **entailed at 0.99** when given that sentence alone
(dev T1-06; the same failure on T1-05). The inputs were about 120 tokens, so this is not truncation. A
verifier that checks claims against fixed multi-sentence windows can reject exact quotations, and a pipeline
built on it then reports unverifiable claims that are in fact verbatim.

The verifier now scores windows of one, two and three sentences and takes the strongest entailment. A maximum
over more premises raises sensitivity and can only lower or preserve specificity on the entailment decision,
so both directions are reported.

### 2.2 Both directions of the window fix

* **Recall.** In the first Phase 6 dev run 18 rejected claim instances (16 unique claims, 11 questions) became
  SUPPORTED and no supported claim was lost. One claim moved from UNSUPPORTED to CONTRADICTED (T7-04). That is
  stricter: one contradicted claim fails a draft, while unsupported claims are tolerated up to 25 %.
* **Precision of newly verified claims.** All 18 unique claims newly verified across both dev runs, and the 4
  from the first version of the joint fix, were read against their cited passages: **22/22 are supported**
  (`docs/verifier_precision_audit.md`). The reader was the AI assistant that wrote the fix, the claims are
  mostly near-verbatim and several are duplicates, so this shows no observed harm and is not an independent
  precision estimate.
* **Specificity.** 35 false variants of those claims, written by the AI assistant and not independently reviewed
  (`data/benchmark/verifier_negative_controls.json`, `scripts/eval_verifier_specificity.py`):

| Verifier | False accepts, all (35) | single-document (25) | multi-document (10) |
|---|---:|---:|---:|
| Original, three-sentence windows | 2 | 2 | 0 |
| Window fix | 3 | 3 | 0 |
| Window fix + joint premise (adopted) | 3 | 3 | 0 |

The window fix costs one false accept: "thin-film modules: 22.7 %", a figure that belongs to crystalline
silicon (N06). Two false claims pass every version: "23.4 % for monocrystalline", a CIGS figure (N08), and
pyranometer and reference-cell housings with their roles exchanged (N24). Subject binding is the verifier's
weakest point.

### 2.3 Claims that cite several passages

A claim combining two sources has no single premise that entails it, so it is verified against a concatenation
of its cited passages, and only that joint premise can contradict it.

| Form of the concatenation | True claims recovered (4) | False claims accepted (10) |
|---|---:|---:|
| Whole passages | 0 | 0 |
| Maximum over nine combinations of windows | 4 | **3** |
| Most related sentence of each cited passage, one premise (adopted) | 3 | 0 |

The maximum over combinations accepted "conversion efficiency increases as cell temperature increases": the
model returned entailment 0.97 and contradiction 1.00 for that claim on different combinations. The adopted
rule was selected on these same 14 cases.

The number-swap probe had a separate bug: it compared "-0.3 to -0.5 %" against "-0.5 to -0.5 %" and rejected
the true claim. Degenerate ranges are no longer generated; false accepts on the controls were unchanged.

## 3. Feature attribution

Shapley values split credit between correlated inputs and are not causal. Module and air temperature correlate
at r = 0.78 on the background sample; attributed separately, a 65 °C prediction was explained as air -6.5 W
and module -2.8 W, which names the wrong mechanism. They are now one player ("temperature, module and air
combined": -8.7 W for that prediction; a group value is not the sum of the individual values). The individual
split is neither computed nor shown.

The verifier also rejects claims that name one thermal input as a model effect or quote an attribution value
with another input or direction. Before this check all five such false claims that were probed verified,
because MODEL evidence was matched on magnitude alone.

Limits that remain: irradiance and module temperature correlate at r = 0.76, so the irradiance and thermal
terms still share credit; interventional Shapley evaluates physically impossible input combinations; a
paraphrase that avoids both the value and the checked wording is judged by NLI alone.

## 4. Outcomes and grading

Every table reports **answered**, **partial** and **abstained** separately. A partial answer has content plus
a stated gap. The rules are fixed in `scripts/grading_harness.py` (v1-2026-11-22), copied into every CSV row,
and checked when scoring:

* gold points covered are counted out of all gold points; the stated gap earns nothing;
* correct behaviour of a partial follows from the points: Y only if every point is covered and no abstention
  was expected;
* an A6 rejection is an abstention, and is also counted as a premise rejection.

Limits: LLM-only has no abstention signal and cites nothing, so under "supported by its cited sources" its
faithfulness is 0 by definition wherever it makes a claim. The blinding hides system names, but the systems can
sometimes be inferred from the form of an answer.

## 5. Phase 7 configurations

| Ablation (dev, n = 30) | Definition |
|---|---|
| minus verification | every drafted claim accepted; no retry; no A3, which needs verified claims |
| minus reranking | fused top-5; the A2 gate cannot apply without a reranker probability |
| minus hybrid retrieval | dense retrieval only; reranking kept |
| minus claim-type routing | one NLI verifier for all claims |
| minus confidence-based abstention | A1, A2 gate and A3 off; A4, A5 and A6 kept |

The A6 detector is not one of the five ablations; the frozen prompt-only baseline is reported beside them.
Calls and tokens per question are cold-equivalent (cache hits keep their original token counts); API attempts
are reported in the traces. Latency is a free-tier measurement that includes pacing and cache hits.
