# Reproducibility: the reference environment

**Reference: Python 3.12.10** (`.python-version`; `pyproject.toml` requires `>=3.12,<3.13`). Python 3.14 was evaluated
and rejected; see [PYTHON_3_14_MIGRATION.md](PYTHON_3_14_MIGRATION.md).

## Requirement files are generated, never hand-written

`python scripts/build/gen_requirements.py` writes both files from the working 3.12 environment:

* **`requirements.txt`**: one pin per distribution the code needs. Every `.py` file in `src/`, `app/`, `api/`,
  `gridmind_rag/`, `scripts/` and `tests/` is scanned with `ast`. The scan covers `import` statements and modules
  named by a string in `importlib.import_module(...)` / `_optional(...)` calls; `src/models.py` loads xgboost and
  lightgbm that way. A few distributions are needed without being imported, each stated with its reason in the
  generator: `uvicorn[standard]`, `psycopg-binary`, `openpyxl`, `ruptures` and `ruff`. Each pin is the installed
  version, except where a run record says otherwise (below).
* **`requirements.lock`**: the same pins plus every transitive dependency, at the installed version. They are read
  from each distribution's own metadata, with markers evaluated on this machine, and no network is used.

`tests/test_requirements_generated.py` fails, listing the lines that differ, when either file no longer matches the
environment or the code's imports.

**What changed from the previous hand-written `requirements.txt`** (27 pins → 37):

* added, because the code imports them, the environment has them, and they were never pinned: `faiss-cpu` 1.16.0,
  `google-genai` 2.22.0, `psycopg` 3.2.12 (+ `psycopg-binary` 3.2.12), `SQLAlchemy` 2.0.46, `pydantic` 2.14.4,
  `PyYAML` 6.0.3, `starlette` 0.49.3, `packaging` 26.4;
* added as a tool: `ruff` 0.17.6 (the gate's lint step);
* `torch==2.6.0` became `torch==2.6.0+cpu` (the installed build), with the PyTorch CPU index as `--extra-index-url`;
* removed: none. Every other version is unchanged.

`xlrd` (legacy `.xls`) is imported behind a guard and is not installed. The app refuses `.xls` files with that reason,
and the generator lists it as optional.

## sentence-transformers: 5.7.0 (from the records); the environment has 6.3.0

The version is set from saved run records, not guessed:

| record | written | sentence_transformers |
|---|---|---|
| `data/processed/kb_index_meta.json` (the knowledge index) | 2026-11-20 17:28 | 5.7.0 |
| `artifacts/results/retrieval_eval.json` | 2026-11-20 20:12 | 5.7.0 |
| `data/benchmark/benchmark.json` | 2026-11-22 23:11 | 5.7.0 |
| `artifacts/results/retrieval_pool_current_index.json` | 2026-11-23 01:11 | 5.7.0 |

`src/rag/embed.py` writes the value from `sentence_transformers.__version__` when it builds the index. In the 3.12
environment the `sentence_transformers-6.3.0.dist-info` folder is dated 2026-11-30 21:59, after every record above.
`requirements.txt` therefore pins **5.7.0**, the version that produced the recorded retrieval results.

**Doubt, stated plainly:** the environment was not changed, and it still runs 6.3.0. Results produced after
2026-11-30 that embed queries or rerank were therefore produced with 6.3.0. This includes the GridMind mock run
`results/rag/mock/lean_mock_7e3679754e` (2026-12-07) and the test suite. Those records do not name the version, so this
is inferred from the install date, not recorded. The knowledge index itself (the document vectors) was built with
5.7.0. Whether 6.3.0 encodes queries identically to 5.7.0 for `BAAI/bge-small-en-v1.5` was not measured.
`pip install -r requirements.lock` installs 5.7.0, which reproduces the recorded index and retrieval results. Matching
the GridMind run may need 6.3.0.

## Frozen models

`artifacts/sites/FROZEN_MODEL_VERSIONS.json` (`scripts/build/frozen_model_versions.py`) records, for each of the
11 frozen hit_2010 models:

* its SHA-256;
* the scikit-learn version stored inside the pickle (`_sklearn_version`, read without loading it): 1.5.2 in all 10
  scikit-learn models; `conditional_env_solar` is an xgboost model with no scikit-learn object;
* its sidecar's `library_versions` (Python 3.12.10, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.5.2, xgboost 3.4.1,
  lightgbm 4.5.0, joblib 1.4.2).

No model and no sidecar was changed. Both are hash-recorded in `artifacts/sites/MOVE_SHA256.json`.
`tests/test_frozen_model_versions.py` fails with both versions named when the installed scikit-learn (or numpy,
pandas, xgboost, lightgbm, joblib, or the Python minor version) is not the one the frozen models were saved with.

## The parquet file hash is informational

pyarrow writes its own version into every parquet file (`created_by`), so the file SHA-256 changes with pyarrow
while the data does not. The regression guard (`scripts/cleaning/regression_guard.py`) and the two byte-identity
tests now assert the **content** SHA-256. They report the file hash as INFO (matches / differs) and never fail on it.
Every other regression check is unchanged.
