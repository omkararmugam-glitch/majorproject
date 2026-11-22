# Retrieval re-pooling on the current index (Phase 7, A4)

**AI-judged.** The AI assistant that developed the system judged the 276 question-passage pairs in the union of five configurations' top 5. No human has judged them; a random 30 are exported for an independent human check. Relevant (Y) only if this passage itself states the answer to the question; on the same topic is not enough.

v3 adds to the v1 labels every pair judged relevant in the current pool, and keeps v2 labels that fall outside it. Judgements were made on each passage's most question-similar sentences plus a search of its full text for the answer-bearing terms, opening borderline passages.

## Labels: v1 original (42 relevant pairs)

| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| dense | 0.693 | 0.763 | 0.840 | 0.479 |
| bm25 | 0.508 | 0.703 | 0.640 | 0.487 |
| hybrid | 0.657 | 0.872 | 0.760 | 0.542 |
| hybrid+rerank | 0.770 | 0.905 | 0.840 | 0.583 |
| hybrid+rerank_minilm | 0.772 | 0.817 | 0.880 | 0.609 |

## Labels: v2 pooled on the old index (61 relevant pairs)

| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| dense | 0.687 | 0.737 | 0.960 | 0.649 |
| bm25 | 0.556 | 0.733 | 0.800 | 0.618 |
| hybrid | 0.655 | 0.886 | 0.840 | 0.687 |
| hybrid+rerank | 0.783 | 0.889 | 0.960 | 0.792 |
| hybrid+rerank_minilm | 0.800 | 0.881 | 1.000 | 0.785 |

## Labels: v3 re-pooled on the current index (66 relevant pairs)

| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| dense | 0.665 | 0.748 | 0.960 | 0.593 |
| bm25 | 0.554 | 0.735 | 0.800 | 0.589 |
| hybrid | 0.653 | 0.890 | 0.880 | 0.709 |
| hybrid+rerank | 0.765 | 0.892 | 0.960 | 0.756 |
| hybrid+rerank_minilm | 0.779 | 0.880 | 1.000 | 0.758 |

## Paired bootstrap of the MRR difference, v3 labels (5000 resamples)

| Comparison | mean | 95 % CI |
|---|---:|---|
| hybrid minus dense | +0.116 | -0.023 to +0.246 |
| hybrid+rerank_minilm minus hybrid | +0.049 | -0.044 to +0.149 |
| hybrid+rerank minus hybrid+rerank_minilm | -0.002 | -0.109 to +0.104 |

Pooling is relative: a passage that no configuration ranked in its top 5 was never judged.
