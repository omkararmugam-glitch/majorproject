# Current architecture | December 2026

```text
Streamlit app/main.py      FastAPI api/main.py + api/routes
      | direct imports          | schemas, request IDs, limits
      +------------ Python domain services -------------+
Data Hub -> ingestion -> cleaning -> model selection -> site registry
site record + provider -> tomorrow / month / rolling forecasts
    -> SQLite issued values -> matching -> error metrics -> reports
Ask -> model / documents / data -> gates -> synthesis -> verification
Copilot -> router -> search or tools -> grade -> generate -> verify
```

|Report capability|Code or artifact checked|Boundary|
|---|---|---|
|Upload, mappings, units, site lifecycle|app/components/upload_chain.py, src/ingestion, src/cleaning, registry.py|Optional replay after registration. Dataset quality and site validation differ.|
|Regression and physics|src/models.py, src/features.py, src/ingestion/train.py, src/site_training.py|Conditional and expanding-window forecast tasks. PVWatts comparison, diagnostic intervals, per-site version files.|
|Weather, prediction and reports|src/weather/client.py, privacy.py, tomorrow.py, month_ahead.py, site_outlook.py, reports/outlook.py|Open-Meteo, fallback, 24/168/672/720-hour rolling windows. First week and long-range estimates use different sources.|
|Feedback|app/components/activity.py and verification.py|SQLite plus site Parquet and JSON. Later meter rows can update the profile. No automatic model promotion.|
|Ask|src/agents/graph.py, src/rag, src/answer.py, src/verify|Selected parallel branches, deterministic prechecks, verification, bounded retry and abstention.|
|Copilot|gridmind_rag/graph.py, retrieval.py, service.py, solar_library.py, app/app_pages/copilot.py|Procedure hybrid retrieval, optional reranking, read-only tools. SQLite solar search is a separate path. UI can enable it when available.|
|Operations|api/settings.py, docker-compose.yml, docker-compose.prod.yml, .github/workflows, scripts/dev.ps1|UI runs without HTTP. Separate interfaces need separate access boundaries.|

The solar evaluation uses a different corpus than the procedure experiment. Reference the baseline file for the measured scope. Independent workers, full issue provenance and authenticated shared access are release gates.

## Incremental changes on 17 December

A separate opt-in offline worker now calls the shared solar profile and saves immutable issues to SQLite. The interactive weather path can also save provider payloads and normalized inputs. See RESEARCH_OPERATIONS.md for limitations. The optional FastAPI policy restricts reader access to explicitly assigned site metadata. Original local access remains the default. Experimental ML, forecasting and advisory routines stay outside the live selection path. The current Streamlit application remains the product surface.
