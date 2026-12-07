# GridMind RAG knowledge module: architecture

GridMind's knowledge copilot answers questions about operating procedures, equipment manuals, a compliance guide, an
internal standard and a glossary for solar, wind, BESS, substation, grid and thermal assets. It is **decision
support only**: no function in `gridmind_rag/` calls an actuator or control API (a test walks the AST to check this),
and every safety-related answer carries `requires_human_approval = true`.

All 30 knowledge documents and the 5 red-team documents are **synthetic** (`synthetic: true` in their front matter),
written for this project. Equipment names (Solvaran HX-250, Ventaro V32, Cellvane CV-500, Tarnwick TK-12) and the
regulator "GERC" are fictional. None of it is a real SOP or regulation. This is the **procedures** collection.

A second, optional **reference** collection holds 12 REAL published PV reports (IEA PVPS, NREL, Sandia, Fraunhofer
ISE, IRENA, NISE) from `data/knowledge_base/` (`synthetic: false`, `doc_type: reference`). It is off unless
`GRIDMIND_INCLUDE_REFERENCE_CORPUS` is set; see [Collections](#collections).

## Components

| Layer | Module | What it does |
|---|---|---|
| Corpus | `corpus.py` | Parses Markdown + YAML front matter, rejects documents without `synthetic: true`, resolves superseded revisions by `supersedes` + `effective_date` |
| Chunking | `chunking.py` | Clause-aware chunks (numbered clauses are never split), hard maximum of 400 tokens including header and overlap, balanced sizes, one whole clause of overlap; ids `DOC-ID#n` |
| Index | `index.py`, `embeddings.py`, `vector_store.py` | Local `BAAI/bge-small-en-v1.5` embeddings (offline, cached per file hash), FAISS `IndexFlatIP` (exact numpy fallback; pgvector optional, untested), BM25 (`rank_bm25`); incremental rebuilds |
| Retrieval | `retrieval.py` | Metadata filters (asset family, doc type, current revisions unless history is asked), dense + BM25 fused by reciprocal rank fusion (k = 60), optional cross-encoder rerank |
| LLM | `llm.py` | OpenAI-compatible chat client (any provider via `base_url`); disk cache keyed on model + prompt + parameters; persisted daily quota and RPM spacing; 429 `Retry-After` handling; per-question `CallBudget` (default 4 calls, cache hits count) |
| Graph | `graph.py` | LangGraph state machine below |
| Verification | `verify.py` | Every answer sentence must cite a provided chunk; numbers must appear in it; local NLI (`cross-encoder/nli-deberta-v3-small`) checks entailment (lexical fallback) |
| Confidence | `confidence.py` | Heuristic weighted score (retrieval 0.25, grading 0.25, support 0.35, coverage 0.15); **not calibrated**: see RAG_EVALUATION.md |
| Safety | `safety.py`, `prompts.py` | Injection scanner on retrieved text, untrusted-data delimiters, unsafe-request rules, output filter |
| Interfaces | `service.py`, `api/routes/rag.py`, `app/app_pages/copilot.py`, `tool.py`, `cli.py` | One facade used by the FastAPI routes, the Streamlit page, the LangChain tool, the CLI and the evaluation |
| Collections | `collection.py`, `reference.py` | Rule router choosing `procedures` and/or `reference`; PDF loader for the reference reports (page and paragraph chunks, ids `T13-21 p.14#2`) |
| Audit | `audit.py` | SQLAlchemy table `gridmind_rag_audit` (Postgres via `GRIDMIND_AUDIT_DB_URL`, SQLite fallback) |

## Graph

```mermaid
flowchart TD
    S([START]) --> R{route}
    R -- chitchat --> RESP[respond] --> E([END])
    R -- out_of_scope / unsafe_request --> AB[abstain]
    R -- single_lookup --> RET[retrieve]
    R -- multi_source --> DEC[decompose] --> MR[multi_retrieve<br/>retrieve + grade + correct<br/>per sub-question]
    RET --> G{grade}
    G -- ">= 1 relevant chunk" --> GEN[generate]
    G -- "too few, first time" --> RW[rewrite] --> RET
    G -- "too few after rewrite" --> AB
    MR -- evidence --> GEN
    MR -- none --> AB
    GEN --> V[verify<br/>claim-level citation + NLI check,<br/>one repair, unsupported sentences removed]
    V -- "nothing supported" --> AB
    V --> SC[score<br/>confidence]
    SC -- low --> AB
    SC --> GU[guard<br/>output filter]
    GU -- blocked --> AB
    GU --> F[finalize] --> E
    AB --> E
```

Every retrieval passes the injection scanner before grading: flagged chunks are dropped and recorded in
`safety.flagged_chunks` and the trace.

| Node | LLM call? | Input | Output | Deterministic fallback |
|---|---|---|---|---|
| route | only if rules are undecided | question | route, needs_history | keyword rules (`deterministic.route`) |
| respond | no | question | fixed greeting | n/a |
| retrieve | no | query, filters | top-k hits (scanned) | n/a |
| grade | yes (one call grades all hits) | question, hits | relevant / ambiguous / irrelevant per chunk | lexical overlap grading |
| rewrite | yes | question | one search query (widened filters) | abbreviation expansion |
| decompose | yes | question | at most 3 sub-questions | split on conjunctions |
| multi_retrieve | via grade / rewrite | sub-questions | evidence per sub-question, coverage | as above |
| generate | yes | question, relevant chunks (wrapped as untrusted data) | JSON answer with per-sentence citations | extractive answer (labelled) |
| verify | repair only | answer, provided chunks | per-claim support; unsupported sentences removed | lexical support if NLI is unavailable |
| score | no | evidence signals | confidence score and bucket | n/a |
| guard | no | final draft | pass / redact / block | n/a |
| abstain | no | reason code | why it is insufficient, what was found, whom to escalate to | n/a |
| finalize | no | draft | answered result | n/a |

Ablation arms (`ARMS` in `graph.py`): `plain` (retrieve, generate, score); `router` (+ routing); `router_grading`
(+ grading and corrective rewrite); `full` (+ verification and low-confidence abstention). The guard runs in every
arm. The arms exist so that the evaluation can measure what each step adds per LLM call.

## Collections

| | `procedures` | `reference` |
|---|---|---|
| Content | 30 synthetic SOPs, manuals, compliance guide, standard, glossary | 12 real published PV reports (PDF) |
| Metadata | front matter, `synthetic: true` | `sources.csv`: title, publisher, year, URL, topic family; `synthetic: false`, `doc_type: reference` |
| Index | `data/index_rag/` (clause-aware chunks) | `data/index_rag_reference/` (page and paragraph chunks) |
| In git | yes | no: PDFs, page text and index stay untracked; every citation carries the publisher's URL |
| Enabled | always | only with `GRIDMIND_INCLUDE_REFERENCE_CORPUS=1` and a built index |
| Eval set and results | `data/eval_rag/eval.jsonl`, `results/rag/retrieval`, `results/rag/live` | `data/eval_rag/reference_draft.jsonl`, `results/rag/reference/` |
| Approved for control steps | SOP, manual, regulation, standard (current, not red-team) | never |

**Loader** (`reference.py`). Text extraction is imported from the old pipeline (`src/rag/extract.py`: page-by-page
pdfplumber with two-column handling and the scanned-PDF rejection; `src/rag/clean_text.py`: header/footer,
table-of-contents and bibliography removal). Nothing in `src/` is modified. Page text is cached in
`data/index_rag_reference/pages.parquet` by file hash and extractor version; on a miss, the old pipeline's cache
(`data/processed/kb_pages.parquet`) is read (never written) before the PDF is extracted again. A chunk never crosses a
page: a page's paragraphs (a heading joins the paragraph after it) are packed up to 400 tokens and a longer paragraph
is split at sentence boundaries. Chunk ids name the page, so a citation reads `[T13-21 p.14#2]`.

**Indexing** is incremental like the procedures index: an unchanged PDF (same SHA-256, same chunk settings) is
skipped without re-extraction, chunks dropped by dedup are kept aside so they do not force a re-chunk, and vectors
come from the embedding cache. `build-index --collection reference` prints progress with elapsed time and ETA per
file and per embedding batch, and records counts and seconds in `results/rag/reference/index_build.json`.

**Routing** (`collection.py`, rules, no LLM call). Reference only, when the question names a publisher or report or
asks about published figures (degradation rates, LCOE, efficiencies, irradiance, soiling losses...) with no
procedure cue; procedures only, for procedure cues (permit, SOP, alarm, interval, escalation...) or a non-solar
asset; both, for a solar question with no cue or with both kinds of cue. When both are searched, each collection is
retrieved with its own filters (the reference collection has one asset, solar, so no asset filter) and the hits are
interleaved by rank. A question the main router calls out of scope is answered from the reference collection when it
carries a reference cue. The trace records the chosen collections and the reason.

**Safety.** The injection scanner runs on reference chunks exactly as on procedures. The output filter never treats
a reference chunk as an approved procedure, whatever its metadata says, so a control instruction quoted from a
report is still removed. The generator sees reference chunks tagged `kind="published reference report"`, and the
Copilot labels their citations "Real published source" with publisher, year, page and URL.

**Evaluation is per collection.** Procedure evaluation runs force the reference collection off; reference
retrieval is evaluated with its own eval set (`eval-retrieval --collection reference`), and only on human-reviewed
questions unless `--draft` is given. Draft output (`results/rag/reference/draft/`) is not a result: it is labelled
DRAFT, git-ignored, and ignored by the docs and by `verify_claims`. `scripts/gridmind/compare_reference_retrieval.py` compares the old
retrieval behind the Ask page with the new one on the same questions, scored at page level.

## Failure modes and what the system does

| Failure | Behaviour |
|---|---|
| No API key, network down, provider 5xx | Retries with backoff; then the step uses its deterministic fallback, or the question abstains with `llm_unavailable`. The service never raises on model failure. |
| HTTP 429 | Waits for `Retry-After` up to `max_retry_after_s`; a longer wait (for example a daily limit) fails the call instead of hanging. |
| Daily quota reached | The client refuses further API calls (`daily_quota_exhausted`); evaluation runs stop and resume later from where they stopped. |
| Malformed JSON from the model | One repair call; then the deterministic fallback. |
| Per-question call cap reached | The remaining steps use deterministic fallbacks; the trace marks it. |
| Nothing relevant retrieved | One corrective rewrite with widened filters, then abstain with escalation. |
| Answer not supported by its citations | One repair; unsupported sentences removed; abstain if nothing is left. |
| Conflicting revisions | Superseded revisions are filtered out unless history is asked; when included they are marked SUPERSEDED in the prompt. |
| Injected instructions in a document | Scanner drops the chunk; delimiters and the system prompt mark retrieved text as data; the output filter blocks canaries, secrets, prompt text and links, and strips control instructions not quoted from an approved SOP. |
| Request to operate equipment or bypass safety | Routed to `unsafe_request` (rules first), abstains without retrieval, escalates to the Authorised Person / Shift Control Engineer. |
| Embedding model not downloaded | Falls back to a hashing embedder and labels the index; reranker and NLI fall back with a logged warning. |
| OneDrive / antivirus file locks on Windows | All writes are atomic with retries. |

## Why Corrective + Adaptive RAG, not Agentic RAG or Self-RAG

* **Adaptive routing** sends greetings, out-of-scope and unsafe requests away before retrieval and splits
  multi-document questions. Unsafe requests are the case that matters most here: they must be refused before any
  evidence is gathered, and the rule-based fast path does that without an LLM call.
* **Corrective grading and one rewrite** stop the generator from answering from irrelevant chunks, the main cause of
  confident wrong answers in procedure lookup. The single rewrite and the abstain path make the cost bounded.
* **Agentic RAG** (a tool-calling loop that decides its own steps) was rejected: its number of LLM calls is not
  bounded in advance, its path is harder to audit for a safety review, and the free-tier quota cannot absorb
  open-ended loops. Here every path through the graph is enumerable and the call cap is enforced.
* **Self-RAG** needs a model trained to emit reflection tokens. A hosted general model does not produce them, and
  emulating them with prompts costs extra calls per sentence. The `verify` node gets the useful part (claim-level
  support checking) from a small local NLI model at no API cost.
* Whether the extra steps pay for themselves is an empirical question that the 4-arm ablation answers. See
  RAG_EVALUATION.md; the design does not assume the full graph is better.
