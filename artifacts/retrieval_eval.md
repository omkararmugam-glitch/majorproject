# Retrieval evaluation (Phase 2.7)

25 questions, passage-level relevance labels (`data/benchmark/retrieval_testset.json`). Index: 12 documents, 1654 chunks, `BAAI/bge-small-en-v1.5`, exact numpy cosine search. Rerankers: `hybrid+rerank` = `BAAI/bge-reranker-base`, `hybrid+rerank_minilm` = `cross-encoder/ms-marco-MiniLM-L-6-v2` (pipeline default: `cross-encoder/ms-marco-MiniLM-L-6-v2`). Top-20 per ranker, RRF k = 60.

### Original labels (v1: one passage per answer, written before any retrieval run)

| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR | p50 latency (ms) |
|---|---:|---:|---:|---:|---:|
| dense | 0.693 | 0.763 | 0.840 | 0.479 | 21 |
| bm25 | 0.508 | 0.703 | 0.640 | 0.487 | 6 |
| hybrid | 0.657 | 0.872 | 0.760 | 0.542 | 22 |
| hybrid+rerank | 0.770 | 0.905 | 0.840 | 0.583 | 4763 |
| hybrid+rerank_minilm | 0.772 | 0.817 | 0.880 | 0.609 | 774 |

### Pooled labels (v2: + passages found by judging the union of all configurations' top 5)

| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| dense | 0.687 | 0.737 | 0.960 | 0.649 |
| bm25 | 0.556 | 0.733 | 0.800 | 0.618 |
| hybrid | 0.655 | 0.886 | 0.840 | 0.687 |
| hybrid+rerank | 0.783 | 0.889 | 0.960 | 0.792 |
| hybrid+rerank_minilm | 0.800 | 0.881 | 1.000 | 0.785 |

Rerank vs hybrid, per question (MRR): original labels better on 8, worse on 10, tied on 7; pooled labels better on 9, worse on 6, tied on 10. Paired bootstrap (5000 resamples) of the mean MRR gain: original +0.041 [95% CI -0.134, +0.222], pooled +0.105 [-0.070, +0.277].

Reranker trade-off: `hybrid+rerank` = `BAAI/bge-reranker-base`, `hybrid+rerank_minilm` = `cross-encoder/ms-marco-MiniLM-L-6-v2`. MRR gain of bge over MiniLM: original -0.026 [95% CI -0.150, +0.092], pooled +0.008 [-0.098, +0.111]. Latency p50 / p95: bge 4763 / 5206 ms, MiniLM 774 / 862 ms per query (20 candidates, CPU).

First relevant rank per question, original labels (blank = not in top 20):

| Q | dense | bm25 | hybrid | hybrid+rerank | hybrid+rerank_minilm |
|---|---:|---:|---:|---:|---:|
| R01 | 1 | 3 | 2 | 3 | 2 |
| R02 |  | 3 | 8 | 1 | 1 |
| R03 | 3 |  | 7 | 7 | 4 |
| R04 | 2 | 1 | 1 | 1 | 1 |
| R05 | 2 | 5 | 3 | 2 | 2 |
| R06 | 3 | 4 | 2 | 3 | 2 |
| R07 | 1 | 1 | 1 | 1 | 1 |
| R08 | 5 | 10 | 3 | 4 | 12 |
| R09 | 2 | 9 | 3 | 4 | 3 |
| R10 | 2 | 1 | 1 | 1 | 1 |
| R11 | 1 |  | 8 | 1 | 1 |
| R12 | 2 | 2 | 2 | 1 | 2 |
| R13 | 5 | 7 | 3 | 4 | 3 |
| R14 |  |  |  |  |  |
| R15 | 3 | 14 | 8 | 7 | 17 |
| R16 | 2 | 1 | 1 | 2 | 2 |
| R17 | 1 | 1 | 1 | 1 | 1 |
| R18 | 3 | 2 | 1 | 3 | 3 |
| R19 | 1 |  | 8 | 1 | 3 |
| R20 | 5 | 1 | 2 | 1 | 1 |
| R21 | 12 | 2 | 4 | 10 | 2 |
| R22 | 8 | 1 | 1 | 5 | 1 |
| R23 | 3 | 7 | 3 | 1 | 2 |
| R24 | 2 | 1 | 1 | 1 | 1 |
| R25 | 1 | 1 | 1 | 4 | 1 |

## Example queries (hybrid + rerank, top 5)

**R01. How does wind change the operating temperature of a solar module?**

| # | chunk | pages | relevant (v1 / pooled) | rerank p | dense rank | BM25 rank |
|---:|---|---|---|---:|---:|---:|
| 1 | `iea_pvps_t13-06_pv_performance_modeling_2017::0020` | 22-22 | no / yes | 0.657 | 2 | 1 |
| 2 | `iea_pvps_t13-30_degradation_failure_modes_2025::0031` | 24-25 | no / no | 0.241 | 10 | 2 |
| 3 | `nrel_best_practices_solar_resource_data_4th_ed_2024::0257` | 197-197 | yes / yes | 0.213 | 1 | 12 |
| 4 | `sandia_sapm_coefficients_procedure_sand2016-5284_2016::0007` | 11-11 | yes / yes | 0.058 | 7 | 3 |
| 5 | `iea_pvps_t13-21_soiling_losses_2022::0149` | 106-107 | no / no | 0.055 | 12 | 9 |

**R06. Why do actual dust losses exceed the figures from economic models that assume the best washing schedule?**

| # | chunk | pages | relevant (v1 / pooled) | rerank p | dense rank | BM25 rank |
|---:|---|---|---|---:|---:|---:|
| 1 | `iea_pvps_t13-21_soiling_losses_2022::0110` | 84-86 | no / no | 0.059 | 1 | 1 |
| 2 | `iea_pvps_t13-21_soiling_losses_2022::0010` | 12-13 | no / no | 0.049 | — | 6 |
| 3 | `iea_pvps_t13-21_soiling_losses_2022::0072` | 55-57 | yes / yes | 0.034 | 3 | 4 |
| 4 | `iea_pvps_t13-21_soiling_losses_2022::0109` | 83-85 | no / no | 0.019 | 2 | 13 |
| 5 | `iea_pvps_t13-21_soiling_losses_2022::0012` | 14-16 | no / no | 0.013 | — | 11 |

**R09. What change in wafer doping fixed light-induced degradation?**

| # | chunk | pages | relevant (v1 / pooled) | rerank p | dense rank | BM25 rank |
|---:|---|---|---|---:|---:|---:|
| 1 | `iea_pvps_t13-30_degradation_failure_modes_2025::0016` | 12-12 | no / yes | 0.819 | 1 | 1 |
| 2 | `iea_pvps_t13-30_degradation_failure_modes_2025::0017` | 13-13 | no / yes | 0.648 | 3 | 2 |
| 3 | `iea_pvps_t13-30_degradation_failure_modes_2025::0006` | 7-7 | no / no | 0.079 | — | 6 |
| 4 | `iea_pvps_t13-30_degradation_failure_modes_2025::0008` | 8-9 | yes / yes | 0.032 | 2 | 9 |
| 5 | `iea_pvps_t13-30_degradation_failure_modes_2025::0021` | 15-15 | no / no | 0.028 | 8 | 3 |

## Vector store: exact numpy search replaced Chroma

Dense retrieval originally used Chroma, whose HNSW index is approximate. On 4 of the 25 questions (R04, R18, R19, R20) Chroma's top 20 dropped a true nearest neighbour near the cutoff (e.g. a chunk at cosine 0.653 replaced by one at 0.627); an exact numpy search agreed with an independent brute-force computation on all 25 questions and Chroma did not. At about 1.6k chunks x 384 dimensions (2.5 MB) an approximate index was both unnecessary and degrading, so the index is now a normalised numpy matrix searched by one exact mat-vec, with ties broken by chunk id.

## Known pending step (before the Phase 7 final evaluation)

The pooled relevance labels were judged on the index built BEFORE column-aware extraction. Relevant chunks that only became retrievable after the re-extraction are therefore missing from the pool, so current post-fix pooled numbers are understated. Before the final evaluation: re-pool by judging the union of the top 5 of every configuration on the CURRENT index and add anything newly relevant.

## Notes

- **Pooling caveat.** Pooled labels were judged only on chunks that at least one of the four configurations evaluated at the time (dense, BM25, hybrid, hybrid + bge rerank) placed in its top 5. They cannot credit a system that would retrieve relevant chunks none of those configurations found, so pooled scores favour systems similar to the pooled ones and are an upper-bound-style view of recall relative to that pool, not of recall over the whole corpus. The MiniLM reranker reorders the same fused candidates, so it is covered by the pool only where its top 5 overlaps the pooled sets. The pool was also judged on the index built before column-aware extraction; labels are phrase-based and still resolve, but chunks that only became retrievable after the re-extraction were never pooled.
- AI-labelled (wording corrected 2026-11-22; this said 'author-labelled'): the AI assistant that developed the system made every relevance judgement, the pooled ones included, and the same assistant wrote the questions and identified the relevant passages after reading the corpus. Questions were deliberately paraphrased (e.g. 'washed' for 'cleaned', 'colour balance' for 'spectrum') to avoid favouring lexical matching, but some keep a distinctive term (ISO, PM-KUSUM, Hokuto, NISE) that BM25 can exploit.
- Each question has one or a few relevant passages, so Recall@k is close to a hit-rate and MRR is the most informative metric.
- Relevance is passage-level (the chunk must contain the answering statement), not document-level.
- v2 label audit (TREC-style pooling): after the first evaluation run, the union of the top-5 results of all four configurations (dense, BM25, hybrid, hybrid+rerank; 264 chunk judgements) was judged against one rule — the chunk itself states the answer. 18 additional relevant passage patterns for 11 questions were found (field 'relevant_pooled_additions'). Pooling treats all configurations equally; chunks no configuration retrieved in its top 5 are not judged, so recall is relative to the pool. Results are reported for both label sets.