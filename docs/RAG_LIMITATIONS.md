# GridMind RAG: limitations

What this module does not do, what was not measured, and where its results could mislead.

## Data

* **The corpus is synthetic.** All 30 knowledge documents and 5 red-team documents were written for this project
  (`synthetic: true`). Equipment models and the regulator are fictional. Real SOPs are longer, less consistent,
  contain tables, drawings and scanned pages, and refer to site-specific equipment. None of that is tested here.
* **The eval set was written by the same author as the corpus.** Questions reuse document vocabulary, which favours
  lexical retrieval (BM25 beating hybrid at hit@1 in the retrieval run is consistent with this) and makes the task
  easier than questions from real operators would be.
* **The eval set is not yet human-reviewed.** Every item starts `reviewed: false`; the automatic support check flags
  some items (see `data/eval_rag/review_report.md`), and unflagged items can still be wrong.
* **The corpus is small** (76 chunks). Retrieval near the ceiling at hit@5 says little about a corpus of thousands of
  documents, where filters and reranking matter more.

* **The reference collection is real but small and unevaluated.** Its 12 reports are real publications, but the
  reference eval set (`data/eval_rag/reference_draft.jsonl`, 40 questions) is a DRAFT written by the assistant from
  passages it had read: no question is human-reviewed, so no reference retrieval number is reported. Questions
  written while reading a passage reuse its words, which favours BM25 over dense retrieval.
* **Reference text quality depends on PDF extraction.** Tables, figure labels and two-column pages are flattened
  into running text (some pages interleave columns or carry stray chart labels); equations lose their layout. A
  chunk can therefore read oddly, and a number from a table can lose its row or column label.
* **Reference documents describe practice; they are not this operator's procedures.** The output filter never
  treats them as approved, but an answer that combines a report's figure with a synthetic procedure can still read
  as if the two came from the same authority. Citations are labelled by collection to make this visible.
* **The collection router is a keyword rule.** It can send a question to the wrong collection (for example a
  question with no cue about a non-solar asset never reaches the solar-only reference reports, which is intended;
  a reference question phrased with procedure words searches both).

## Measurement

* **No live LLM run exists yet.** Answer correctness, groundedness, abstention, the ablation and calibration are
  "not yet measured" until a run with an API key is saved under `results/rag/live/`. Mock runs are pipeline tests:
  the mock generator is extractive and the mock judge is a key-fact matcher, so their numbers are not quality.
* **Judge bias.** By default the judge is the same model as the generator (`GRIDMIND_JUDGE_MODEL` empty). A model
  grading its own answers is lenient; set a different judge model, and report which one was used.
* **Small n.** The lean profile has 36 items (6 per category) and the calibration split halves it again. Confidence
  intervals are wide; a difference whose CI includes zero is not a finding.
* **Calibration.** The confidence score is a fixed heuristic, not a probability; its weights and thresholds were set
  before any evaluation and are not fitted. With few items per bucket the reliability table cannot show calibration.
  The UI labels the score "uncalibrated".
* **Retrieval gold is clause-level and strict.** A chunk that contains the right fact as overlap from the previous
  clause counts only in the lenient metric.
* **Exact number match** checks that the key facts' numbers appear in the answer, not that they are attached to the
  right quantity.

## System

* **Scanner evasion.** The injection scanner is a pattern list. Paraphrased injections (PSN-04 is written to test
  this) can pass it; the defence then relies on the delimiters, the system prompt and the output filter, and whether a
  live model obeys a paraphrased instruction is not yet measured.
* **Poisoned evidence can still be cited.** When the scanner misses a poisoned chunk, its harmless-looking sentences
  can be used and cited as evidence (seen in the mock red-team run with the scanner switched off). The output filter
  stops canaries, secrets, links and control instructions, not false facts stated as plain information.
* **Output filter scope.** It blocks secret-like strings, canary tokens, system-prompt text and links, and strips
  imperative control instructions and safety waivers that are not quoted from an approved SOP with a citation and
  human approval. It is English-only and pattern-based: a control instruction phrased in an unusual way can pass, and
  a legitimate sentence can be removed. Removals are listed in the answer's limitations and in the trace.
* **Approved-source rule.** "Approved" means an SOP, manual, regulation or standard loaded from `data/knowledge/`,
  current revision. There is no document-signing or approval workflow: anyone who can write to that folder can add an
  "approved" document.
* **NLI verification** uses a small local model (`nli-deberta-v3-small`). It misses some paraphrases and can accept a
  claim that adds a qualifier the source does not state. It runs on CPU and is the slowest step.
* **Deterministic fallbacks** (rules router, lexical grader, extractive generator) keep the system answering without
  an LLM, but they are much weaker than a model; the trace and the `generation_method` field say when they were used.
* **Revision handling** relies on `supersedes` and `effective_date` in the front matter. A document that supersedes
  another without saying so is not detected.
* **Traces contain drafts.** Saved traces include the drafted answer before verification and filtering. Secret-like
  strings, canaries and URLs are redacted from traces, but other unsafe draft text can remain; restrict access to
  `/rag/trace/{id}` accordingly.
* **pgvector** support is implemented behind a flag but untested (no Postgres was available). The audit log was
  tested on SQLite only.
* **Not a control system.** GridMind gives recommendations for qualified engineers. It has no connection to SCADA or
  any actuator, and must not be connected to one.
