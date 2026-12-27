# Frontend migration gate

The existing Streamlit UI remains the reference. No replacement client was generated. Before migration, freeze OpenAPI request and response examples, implement scoped permissions across all services and verify deployments under realistic load.

Proposed Next.js client uses React, TypeScript generated from versioned FastAPI contracts, Tailwind themes and accessible ECharts with equivalent tables. UI modules own navigation, filters and local view state. The backend owns eligibility, prediction values, provenance, confidence, access and report status. No use of example measurements as live data.

|Area|Planned views|
|---|---|
|Workspaces|Overview, Data Hub, multi-site, live monitoring|
|Forecasts|Hourly, daily, weekly, monthly, probabilistic, historical analysis|
|Performance|Anomalies, fault evidence, advisory maintenance, digital twin, what-if|
|Evidence|AI Copilot, research library, model registry, model evaluation, RAG evaluation, agent monitoring|
|Operations|Reports, settings, access administration|

All time series require site ID, issue and target UTC, display zone, unit, data origin, model/feature versions, weather source, quality and validation status. Distinguish calibrated quantiles, heuristic scenarios, unavailable values and real zero generation. Each screen needs loading, empty, permission-denied, stale and failed states, keyboard access, responsive tables and contrast-tested light and dark themes. Keep synthetic and measured labels visible in exports. Require end-to-end parity before switching users.
