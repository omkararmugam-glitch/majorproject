# Methodology: verifier findings, grading rules and disclosures

Recorded on 2026-11-22, before any Phase 7 run. Sections 1.1 and 1.3 were reworded and sections 1.5-1.9 added on 2026-11-23, after the run and before any grade was scored; no pipeline code, threshold, label of the evaluation or grading rule changed. The Phase 7 report includes this file verbatim.

## 1. Disclosures

### 1.1 The held-out split: exposure and replacement

**What happened.** The original 18 test questions were never sent to the LLM or run through the full pipeline,
but during Phases 5 and 6 the AI assistant that developed the system displayed details of **12 of them** while
designing components:

| Questions | What was seen | When, and what was being designed |
|---|---|---|
| T6-10, T6-11, T7-05, T7-10 | question text; for Type 7 also the contradicting-source patterns | Phase 5, before the A6 detector and A2 gate |
| T4-02, T7-05, T7-10 | output of the presupposition extractor | Phase 5, while its rules were being edited; the magnitude-stripping edit followed a faulty output visible on both T4-02 and dev T4-03 |
| T3-06, T3-09, T3-11, T4-02, T4-08, T4-11 | tool arguments, predictions, error ratios, out-of-domain flags | Phase 5, before the A1 rule |
| T3-09, T4-08 | question text; failure of the A5 scope check | Phase 5; the scope vocabulary was then widened and both passed |
| T3-06, T3-09, T3-11, T4-02, T4-08, T4-11, T5-05, T5-06 | tool-call and data-query specifications | Phase 6, before the router schema and prompt |

**What was done (benchmark v4).** The test split now has three kinds of question:

| Kind | n | Questions | How to describe it |
|---|---:|---|---|
| Collaborator-written replacements | 11 | R-T3-01..03, R-T4-01..03, R-T5-01..02, R-T6-02, R-T7-01..02 | written by a collaborator of the author with knowledge of the system design; received after the system was frozen at `5163341` |
| Original, not displayed in Phases 5-6 | 6 | the three Type 1 and three Type 2 questions | held out from execution; drafted by the assistant in Phase 3 |
| Original, exposed | 1 | **T6-10** | exposed (question text, seen before the A2 gate was designed) |

T6-10 stays because no replacement cleared: offshore wind and PV recycling were both answerable from the
corpus, four further topics all occur in it, and the author chose the exposed original as the fallback.

**Limits of the replacement set.**

* The pipeline was not changed after the questions were received. Between `5163341` and the run, the only
  change under `src/` is `src/agents/metrics.py` (scoring of two-value items).
* A collaborator with knowledge of the system design wrote them (as reported by the author; `benchmark.json` and the audit files say "author-written", the description at the time). Six were revised after a build-time audit that
  revealed which inputs and tools the system has, and the A2 reranker scores of the first two Type 6 drafts.
  They are independent of the system's tuning, not of knowledge of the system.
* R-T7-02 was deliberately modelled on known failures of the A6 detector; R-T5-01 and R-T5-02 were kept
  although known to exceed the data-query tool and the router's routes.
* Several resemble dev questions: R-T4-01 (dev T4-01), R-T4-03 (T4-03), R-T7-01 (T7-02), R-T7-02 (T7-01).
* The assistant computed the gold numbers, supplied the citation and absence patterns for the facts and
  sources the author named, the template gold points of R-T3-01/02 and the inserted denominator phrase of
  R-T5-01; the author approved the last two.
* Two held-out items cannot receive a correct tool-selection score or a correct data-query result by
  construction: R-T5-02 (both) and R-T5-01 (the query). They are reported, not excluded.

**Authorship of the original benchmark.** All 90 original questions, their gold points and their citation
patterns were drafted by the AI assistant that developed the system (Phase 3). They were not written by the
human author.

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

**This is a negative result.** A3 is reported as implemented but unvalidated. It was left unchanged and was **enabled in the evaluated system**; it was off only in the "minus verification" and "minus confidence-based abstention" ablations.

### 1.4 Other choices made on the dev split

* A2 retrieval gate 0.15: set in the gap between dev Type 6 (maximum 0.068) and answerable doc-only questions
  (minimum 0.357).
* A6: the window strategy was chosen on dev. Its reported "0/62 false positives" rests on very few trials:
  only 3 non-Type-7 dev questions had a presupposition the detector could check.
* Verifier windows, the joint-premise rule, partial answers and the synthesis prompt were all developed on dev.
  The ablations also run on dev; their differences are informative, their levels are optimistic.
* `Policy.phase4()` no longer reproduces Checkpoint D, because claim extraction and verification changed later.
  The frozen files in `artifacts/results/ablation_baselines/` are the baseline of record.

### 1.5 Claim typing is rule-based

Claim typing was moved from the LLM to deterministic rules. The recorded reason was the free-tier quota. The
one recorded comparison also showed the hazard of LLM typing: of two sentences it typed, it put a factual
claim (containing "-40 °C") into the verification-exempt META class. That is one observation, not an error
rate. The 40-sentence validation set for the rules was labelled by the AI assistant.

### 1.6 Judgements made by the AI assistant

The retrieval relevance judgements (original, pooled and the Phase 7 re-pool), the claim-typing labels, the
precision check of the verifier and its negative controls are **AI-judged or AI-written**, by the assistant
that developed the system. A random 30 relevance judgements were exported for an independent human check.

### 1.7 Blinding is partial

Grading hides system names. Uncited answers are recognisably LLM-only, and abstentions use fixed wording.

### 1.8 Latency is a free-tier measurement

Five questions of the dev ablations failed on HTTP 503 (each after a retry) and were re-run. Their failed
attempts are stored as errors and are **not** in the reported timings. The timings do include the pacing
between calls, cache hits and the back-off of any call that succeeded on a retry.

### 1.9 The confidence score has little room to vary

Source tier (weight 0.10) barely varies, because 1,621 of 1,654 chunks are tier 1, and tool success (0.05) is
almost always 1. Weights are renormalised over the components that apply, so this nearly constant share is
0.15 only when all seven components apply (0.125 document-only, 0.083 prediction-only, 0.111 data-only). The
score was frozen before the evaluation and was not re-weighted; doing so on held-out data is future work.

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

**The window result and this result are one finding about premise length**: short, targeted premises
outperform long concatenated ones. Whole passages recovered none of the true claims, just as a three-sentence
window lost verbatim quotations. Two limits on that reading: one joined three-sentence window per passage
scored the same as one sentence per passage on these 14 cases (3/4 and 0/10), so the length effect is not
monotone here; and the false accepts of the rejected rule came from taking a maximum over many premises, not
from their length.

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
a stated gap. The rules are fixed in `scripts/grading_harness.py` (v2-2026-11-22), copied into every CSV row,
and checked when scoring:

* gold points covered are counted out of all gold points; the stated gap earns nothing;
* correct behaviour of a partial follows from the points: Y only if every point is covered and no abstention
  was expected;
* an A6 rejection is an abstention, and is also counted as a premise rejection.

Two scoring decisions, made by the author before the run:

* **LLM-only faithfulness and hallucination rate are N/A, reported separately.** Both are defined against
  cited sources and it has none. Its factual accuracy and correct behaviour are graded like the others'. An
  uncited answer from a system that did have sources is scored unfaithful.
* **An item with several values needs all of them for numerical fidelity** (R-T5-01, R-T5-02); a share is
  accepted as a percentage or as a fraction.

Limits: LLM-only has no abstention signal. The blinding hides system names, but the systems can often be
inferred: an answer without citations is almost certainly LLM-only, and abstentions use fixed wording. The
grader also approved the replacement questions and has read the development reports.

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
