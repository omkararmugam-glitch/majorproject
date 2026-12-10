# Python 3.12 → 3.14: evaluation (do not switch yet)

Branch `python-3.14`, cut from `any-dataset` at `0300bef`. Evaluated 2026-12-10/11 on Windows 11. The interpreters were
CPython 3.12.10 (the existing global environment, untouched) and CPython 3.14.6 (a new venv outside the repository,
`C:\Users\Omkar\venvs\solar-py314`). **No file under `src/` was edited.** No marker was switched, because the results
differ (see the recommendation). Every number here comes from a file in `artifacts/python314/`.

## 1. Packages

`requirements.txt` with its pins could not be installed as written on 3.14: `pandas==2.2.3` has no 3.14 wheel, and
pip stops there. Each pin was then checked on its own for a 3.14 wheel (`pip download --only-binary=:all:`;
`wheel_pick.json`). Where none exists, the smallest newer version that has one was chosen
(`requirements_py314_candidate.txt`).

| package | 3.12 env | 3.14 env | why |
|---|---|---|---|
| pandas | 2.2.3 | 2.3.3 | no 3.14 wheel for 2.2.3; smallest newer; same major |
| numpy | 2.4.6 | 2.4.6 | same (no numpy change) |
| **pyarrow** | **17.0.0** | **22.0.0** | **MAJOR change, forced**: no 3.14 wheel for 17 to 21 |
| scikit-learn | 1.5.2 | 1.7.2 | no 3.14 wheel for 1.5.2 or 1.6.x; smallest newer |
| matplotlib | 3.9.2 | 3.10.5 | no 3.14 wheel for 3.9.2; smallest newer |
| torch | 2.6.0+cpu | 2.9.0 | no 3.14 wheel for 2.6.0; smallest newer |
| **ruptures** | **1.1.10** | **not installed** | **declares `Requires-Python <3.14`; the only later release (1.1.11rc1) declares `<=3.14`, which excludes 3.14.6. A source build with the cap ignored failed: there is no C compiler, and Application Control blocked Cython's DLL** |
| python-dateutil (indirect) | 2.9.0.post0 | 4.0.0 | major, chosen by the resolver for the new pandas |
| cryptography (indirect) | 50.0.2 | 51.0.1 | major, resolver |
| websockets (indirect) | 16.1.1 | 17.4 | major, resolver (uvicorn[standard]) |

All other direct pins are the same version in both environments: numpy, openpyxl, scipy, xgboost, lightgbm, joblib,
pytest, pvlib, pvanalytics, streamlit, altair, pdfplumber, rank-bm25, transformers, huggingface-hub, langgraph,
langchain-core, fastapi, uvicorn and httpx. In all, 41 installed packages differ; the full list is in `pkg_compare.json`, and
`freeze_py312.txt` / `freeze_py314.txt` are the complete freezes.

**Found in passing (true on 3.12 as well, and worth fixing regardless):** `requirements.txt` does not describe the
environment the project runs in.

* **Unpinned imports:** `src/` and `gridmind_rag/` import `google-genai` (2.22.0), `faiss-cpu` (1.16.0), `psycopg` +
  `psycopg-binary` (3.2.12) and `SQLAlchemy` (2.0.46). None of them is in requirements.txt. They were installed in the
  3.14 venv at the same versions.
* **Version drift:** the 3.12 environment has `sentence-transformers==6.3.0`, but requirements.txt pins 5.7.0. The
  3.14 venv was set to 6.3.0, to match the environment.

**Windows Application Control.** This machine's policy blocks newly installed, unrecognised native files. In the 3.14
venv it blocked:

* torch `c10.dll` (and so sentence-transformers and the knowledge index);
* statsmodels `robust/_qn` (and so pvanalytics);
* faiss `_swigfaiss`;
* psycopg-binary `pq`.

The same `_qn` file was also blocked once, intermittently, in the 3.12 environment on 2026-12-10. This is a machine
policy, not a Python version property. It was not bypassed.

## 2. Regression checks, side by side (`guard312.json`, `guard314.json`)

The checks of `scripts/cleaning/regression_guard.py` were run unchanged. The only difference is that a failure to load
the frozen model is recorded as a failing check instead of aborting the run.

| check | expected (record) | 3.12.10 | 3.14.6 |
|---|---|---|---|
| file SHA-256 of the re-cleaned parquet | 2d3141b6… | 2d3141b6… PASS | **8f48b807… FAIL** |
| content SHA-256 | 5de66331… | PASS | PASS |
| rows × columns | 18,581 × 16 | PASS | PASS |
| quarantined: null_target / ratio_high / ratio_low / temp_inversion_midday | 171 / 277 / 162 / 16 | PASS | PASS |
| quarantined total | 626 | PASS | PASS |
| held-out rows (n) | 2,727 | PASS | PASS |
| hit_2010 model MAE | 4.681848878 W | 4.681848878 W PASS | **not computable: the frozen model does not load** |
| hit_2010 PVWatts MAE | 8.083861156 W | 8.083861156 W PASS | 8.083861156 W PASS |
| model beats PVWatts | yes | PASS | **FAIL (no model)** |

**Causes, both from package versions, not the interpreter:**

1. **File SHA-256.** The cleaned data is identical (content SHA, shape, quarantine counts). The parquet file's bytes
   differ because the writer stamps its version into the file: `created_by` is `parquet-cpp-arrow version 17.0.0` on
   3.12 and `... 22.0.0` on 3.14, both with format 2.6.
2. **Frozen model.** `artifacts/sites/hit_2010/conditional_env_time.joblib` was pickled with scikit-learn 1.5.2.
   scikit-learn 1.7.2 cannot unpickle it: `AttributeError: module 'sklearn._loss._loss' has no attribute
   '__pyx_unpickle_CyHalfSquaredError'`. Keeping 1.5.2 is not possible on 3.14 (no wheel, and no way to build one here).
   Re-fitting the model would change a frozen result, which this task forbids.

## 3. Full test suite

| | 3.12.10 (baseline, branch `any-dataset` at `fc48d16`; code identical but for wording) | 3.14.6 (`junit314`, `fail314.json`) |
|---|---|---|
| passed | 1,036 | 957 |
| failed + errors | 2 (the known test_api provenance pair) | 77 + 4 = 81 |
| skipped | 270 | 270 |
| wall time | 27 min | 100 min (load and blocked imports) |

The 81 failures on 3.14, by cause (traceback text in `fail314.json`; the last rows were traced one by one):

| cause | tests | kind |
|---|---|---|
| frozen scikit-learn 1.5.2 models cannot be unpickled by 1.7.2 (forecast, day-ahead, API predictions, smoke states with a trained model, regression-guard tests) | 52 | package version |
| Application Control blocked a 3.14 binary (torch / statsmodels) | 11 | machine policy |
| Ask path returns "failure" / "tool_error" (one probed: torch `c10.dll` blocked; the performance-model examples fail on the model) | 11 | machine policy / package version |
| knowledge probe (torch blocked; seen in the log) | 1 | machine policy |
| API `/health`: models_loaded and index_loaded false | 1 | package version + machine policy |
| parquet byte-identity tests (`test_cleaning_layer`, `test_schema`) | 2 | package version (pyarrow writer stamp) |
| known provenance test (fails on 3.12 too) | 1 | pre-existing |
| one smoke-matrix state timed out at 300 s under load; passes when run alone on 3.14 | 1 | load, not a difference |
| upload → register → replay header not shown (`test_upload_registers_the_site_it_describes_with_no_form`; findings were computed). The same test failed intermittently on 3.12 under load | 1 | **not traced** |

**No failure was traced to the 3.14 interpreter itself.**

## 4. App smoke test: the nine pages (`smoke312.json`, `smoke314.json`)

Each of the nine visible pages in `app/main.py`'s navigation was loaded with Streamlit's AppTest: Ask, Sites,
Forecast, Data, Models, Knowledge base, Knowledge Copilot, Evaluation and RAG Evaluation. **All nine load on both
interpreters, with no exception and no error element.** Loading a page is shallow. The deeper states fail on 3.14
(see the 52 model-load failures above), and the app shows them as its own failure cards.

## 5. Recommendation: stay on 3.12

Do not switch, and do not add a 3.14 CI job yet: it would be red for reasons that are not about Python. The project
cannot reproduce its frozen headline result (4.68 W vs 8.08 W) on 3.14. Before switching or running both, these must
be resolved, in this order:

1. **Frozen models.** Decide how frozen results survive a scikit-learn upgrade. Either export the models in a
   version-independent format (for example the fitted parameters, re-checked to the recorded MAE within 1e-9), or
   accept a deliberate, documented re-freeze on scikit-learn ≥ 1.7. This decision changes frozen results and belongs
   to the project owner.
2. **Byte-identity tests.** Compare the content SHA-256 (already recorded), or write parquet with a fixed `created_by`.
   The file SHA-256 cannot survive any pyarrow upgrade.
3. **ruptures.** Wait for a release that allows 3.14, or accept that the "data shift in daily output" QC check reports
   "could not run" (`src/qc.py` already handles that) and record it.
4. **This machine's Application Control policy** must allow the 3.14 venv's native files (torch, statsmodels, faiss,
   psycopg). That is the machine owner's decision; nothing here bypasses it.
5. **requirements.txt:** add the unpinned imports and resolve the sentence-transformers drift. This is needed on 3.12
   too.

Once 1 to 4 hold, run both: keep 3.12 as the reference, and add 3.14 as an extra CI job. The repository has no CI
configuration, `.python-version` or `pyproject.toml` today, so those markers would be created then. The provenance
that records the Python version (`src/models.py`, `platform.python_version()`) already records whichever interpreter
ran, and needs no change.
