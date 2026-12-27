"""Health, today's LLM budget, and the machine-readable limitations list (read from the artifacts, not restated)."""
from __future__ import annotations

import csv
import json

from fastapi import APIRouter

from api import deps
from api.schemas import plain

router = APIRouter(tags=["system"])


@router.get("/health", summary="Service up, models loaded, index loaded")
def health() -> dict:
    s = deps.STATE
    from src.registry import list_sites
    expected = [f"{n}@{sid}" for sid in list_sites() for n in deps.model_names(sid)]
    models_ok = all(n in s["models"] for n in expected)
    ok = models_ok and s["index"] is not None and "input_checks" not in s["errors"]
    return {"status": "ok" if ok else "degraded", "models_loaded": models_ok,
            "models": {n: n in s["models"] for n in expected}, "index_loaded": s["index"] is not None,
            "verifier_models_loaded": s["verifier"] is not None, "load_seconds": {**s["models"], "index": s["index"], "input_checks": s.get("input_checks"),
                                                                                 "verifier": s["verifier"]},
            "errors": s["errors"], "loaded_at": s["loaded_at"], "pipeline_version": deps.src_version(),
            "llm_key_configured": deps.budget()["key_configured"]}


@router.get("/budget", summary="LLM calls used and remaining today, with the reset time")
def budget() -> dict:
    return deps.budget()


def _corpus() -> dict:
    from src.config import PROJECT_ROOT
    rows = list(csv.DictReader((PROJECT_ROOT / "data" / "knowledge_base" / "sources.csv").open(encoding="utf-8-sig")))
    years = sorted(int(r["year"]) for r in rows if str(r.get("year", "")).isdigit())
    return {"documents": len(rows), "oldest_year": years[0] if years else None,
            "newest_year": years[-1] if years else None,
            "per_document": [{"title": r.get("title"), "publisher": r.get("publisher"), "year": r.get("year")}
                             for r in rows]}


@router.get("/limitations", summary="What this system cannot do, as data (site-scoped items need ?site_id=)")
def limitations(site_id: str | None = None) -> dict:
    """System-wide limitations always; site-scoped ones only for the site named. No site is described by default."""
    from src.config import CFG
    from src.registry import list_sites, site_dir, site_metadata

    def side(name):
        p = site_dir(site_id) / f"{name}.json" if site_id else None
        return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else {}
    meta, f10, timed = side("conditional_env"), side("forecast_h10"), side("conditional_env_time")
    site = site_metadata(site_id) if site_id else {}
    dom = meta.get("validity_domain") or {"irradiance": {"min": None, "max": None}}
    corpus = _corpus()
    tier2 = (timed.get("tier2") or {}).get("reliability_by_input_regime", {})
    items = [
        {"id": "irradiance_domain", "applies_to": ["/predict/*"],
         "statement": "Below the lowest validated irradiance no prediction is made (hard out-of-domain: "
                      "predicted_pmax is null). Above the training maximum a number is given with "
                      "expected_mae_extrapolated = true.",
         "min_w_m2": dom["irradiance"]["min"], "max_trained_w_m2": dom["irradiance"]["max"],
         "training_ranges": dom},
        {"id": "errors_are_per_site", "applies_to": ["/predict/*", "/sites"],
         "statement": "Every error figure was measured on its own site's hold-out. None is applied to another site: "
                      "a site without its own measured record has no error estimate.",
         "site_id": site_id, "registered_sites": list_sites(),
         "coordinates_inferred": bool(site.get("coordinates_inferred")),
         "rated_capacity_assumed": bool(site.get("rated_capacity_assumed"))},
        {"id": "forecast_history_requirement", "applies_to": ["/predict/forecast"],
         "statement": "Short-horizon forecasts need a complete same-day history window before the origin with no "
                      "flagged row; otherwise persistence is returned with used_fallback = true.",
         "history_minutes": f10.get("max_lookback_minutes"), "horizons_minutes": list(deps.FORECAST_HORIZONS)},
        {"id": "dayahead_unvalidated", "applies_to": ["/predict/dayahead", "/predict/day-profile"],
         "statement": "Day-ahead accuracy is not validated on historical forecasts. The Tier 2 error (reanalysis "
                      "inputs on held-out days) is a LOWER bound on it. Day-ahead is not an agent tool: /ask "
                      "does not produce day-ahead forecasts.",
         "tier2_mae_by_regime_w": {k: v.get("mae") for k, v in tier2.items()}, "weather_source": "forecast"},
        {"id": "day_profile_energy_excludes_low_irradiance", "applies_to": ["/predict/day-profile"],
         "statement": "The daily energy total omits hours below the irradiance domain (see energy.excludes)."},
        {"id": "corpus_publication_horizon", "applies_to": ["/ask"],
         "statement": "Answers come only from the curated documents. Nothing after their publication dates is "
                      "known, and no step checks how recent a passage is: a question about 'the latest' "
                      "developments is answered from the corpus as of its sources, not from today.",
         "newest_source_year": corpus["newest_year"], "oldest_source_year": corpus["oldest_year"],
         "documents": corpus["documents"], "sources": corpus["per_document"]},
        {"id": "llm_budget", "applies_to": ["/ask"],
         "statement": "New questions need live LLM calls within a daily budget; repeated questions are served "
                      "from cache at no cost.", "limit_per_day": CFG.LLM_DAILY_CALL_LIMIT,
         "worst_case_attempts_per_question": deps.worst_case_attempts(), "model": CFG.LLM_MODEL},
        {"id": "no_authentication", "applies_to": ["*"],
         "statement": "Unauthenticated and intended for localhost only. Do not expose it on a network."},
        # prediction v2 (branch only; post-evaluation, not part of the graded run)
        {"id": "no_valid_interval", "applies_to": ["/ask", "/predict/conditional"], "code": "A7_NO_VALID_INTERVAL",
         "statement": "A claim about the predicted quantity is checked against the model's conformal interval at "
                      "the stated level: inside it the verdict is NOT_REFUTED (the model cannot rule the claim out; "
                      "this does not mean it is correct), outside it REFUTED. Only the deterministic exact match of a "
                      "quoted model output earns 'verified'. Where fewer comparable calibration residuals exist than that level needs "
                      "(effective sample size < (1 - alpha)/alpha), or the weighted calibration mass cannot reach "
                      "it, no valid interval exists and the system abstains with A7 instead of judging the claim. "
                      "Without a timestamp there is no context, so A7 cannot be evaluated and the split interval "
                      "is used. A1 still covers hard physical-domain violations.",
         "verdicts": ["NOT_REFUTED", "REFUTED", "A7_NO_VALID_INTERVAL"],
         "level": 1 - CFG.CONFORMAL_ALPHA, "ess_threshold": (1 - CFG.CONFORMAL_ALPHA) / CFG.CONFORMAL_ALPHA},
        {"id": "input_data_rejected", "applies_to": ["/predict/dayahead", "/predict/day-profile", "/ask"],
         "code": "A8_INPUT_DATA_REJECTED",
         "statement": "Every prediction's inputs pass through one cleaning layer first. If the hour a prediction "
                      "rests on is missing and not imputable, or physically impossible, or more of the window was "
                      "quarantined than the frozen rule set allows, nothing is predicted (A8). Unlike A1 (a requested "
                      "input outside the physical domain), A8 may resolve on a refetch.",
         "rule_version": "v1", "max_quarantined_fraction_of_window": 0.25, "target_hour_must_survive": True},
    ]
    return plain({"limitations": items})
