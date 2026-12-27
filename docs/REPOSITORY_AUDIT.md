# GridMind AI | engineering audit, 17 December 2026

Scope is the local working tree rooted at solar-prediction, HEAD f64266843e490cd667e22b91c4d3102b51c9173e plus 43 modified and 28 untracked status entries. No reset, commit or model replacement. The 16-page technical report in the parent directory is a starting point. The pre-change snapshot excluded secrets, activity DB, audit DB, privacy state and build caches. A recursive inventory hashed 580 source, config, script and document files including 425 AST-parsed Python files. This was a static inventory plus focused code inspection and experiments, not a line-by-line certification.

## Findings ordered by consequence

|Priority|Observed implementation or risk|Action and evidence required|
|---|---|---|
|P0|api/main.py is explicitly local and unauthenticated. api/ops.py implements operational limits. Site selection in the UI is not an authorization boundary.|Keep loopback access. Require negative cross-user, cross-site and role tests before shared release. Review proxy, logging and uploads.|
|P0|src/site_data.py tags canonical rows MEASURED even for synthetic workbooks. The tag describes a stored input, not independent origin.|Require explicit dataset provenance in experiments. Never infer real status from that tag.|
|P0|app/components/verification.save_outlook reads existing rows before insert. issued_values keys include issue time. Concurrent writers can save two different first issues.|Serialize the check and write, test two connections. Preserve current immutable rows.|
|P1|src/splits.py stratifies held-out days by month. artifacts/prediction_v2/REPORT.md discloses a reused test period. Power conversion with observed irradiance cannot measure forward skill.|Freeze new chronological splits. Keep synthetic, measured and reanalysis results separate. Audit preprocessing for use of later rows.|
|P1|src/site_outlook.py weights the first week with a fixed 48-hour break, 35% maximum historical weight and manually chosen cloud spread. Local estimates can survive outages.|Benchmark lead-dependent weights on prior issues. Show scenarios separately from calibrated intervals.|
|P1|Rolling storage loses raw provider metadata and scenario bounds. st.fragment refresh depends on a session. scheduler.run is a clock-driven issuer with separate live/replay semantics.|Add immutable issue snapshots and opt-in persistent workers before prospective comparisons.|
|P1|src/month_ahead.py and src/site_outlook.py both produce monthly views with different periods and methods. src/agents and gridmind_rag use separate evidence paths.|Keep product IDs explicit. Document each contract before attempting consolidation.|
|P1|A historical 76-chunk retrieval run cannot validate the installed SQLite library. docs/related_work.md contains placeholder references.|Build source-linked benchmark items, hold out reviewed questions, verify citations and compare ranking changes per question.|
|P2|app/components/site_outlook._climate can request five years on first use. Repeated archive failures and large report generation can delay interaction.|Measure cold and hot latency, cache by issue and revision, record service failures.|
|P2|src/clean.py is a compatibility alias. README and historical documents describe multiple development phases. No safe deletion established.|Retain aliases and historical reports. Check import and CLI usage before removal.|
|P2|pip check reported lifelines 0.29.0 versus NumPy 2.4.6 and pinecone-plugin-assistant 1.8.0 versus packaging 26.4. These two consumers are absent from requirements.txt.|Use an isolated Python 3.12 environment. No global dependency change. Verify optional imports separately.|

## Infrastructure and risk boundary

Inspected .github/workflows, Dockerfile, compose definitions, deploy, docs/DEPLOYMENT.md, docs/PRIVACY.md, tests, fixtures, configs, kb, data indexes, results and artifacts. CI/CD definitions are not evidence of a successful remote deployment. No credentials read, no paid LLM execution requested, no deployment or third-party security testing. No destructive migration. Resource budget is the existing Windows Python 3.12.10 CPU environment. The torch pin is CPU-only. The 16 GB laptop calls for bounded jobs and lazy optional imports. Full dependency vulnerability analysis, restore testing and real multi-tenant isolation remain open.
