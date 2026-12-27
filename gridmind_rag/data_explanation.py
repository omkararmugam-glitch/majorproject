"""Local LLM explanations grounded in the same read-only records as the numerical answer."""
import hashlib
import json

from gridmind_rag import data_agent
from gridmind_rag.grounded import synthesize
from gridmind_rag.io_utils import atomic_write_json, read_json


def evidence(results):
    chunks = []
    for result in results:
        if not result.get("ok"):
            continue
        tool = result["tool"]
        text = data_agent.template_answer([result])
        if tool == "get_forecast":
            totals = result.get("totals") or {}
            if totals.get("predicted_energy_kwh") is not None:
                text += (f"\nThe saved {result.get('mode')} prediction estimates generation of "
                         f"{totals['predicted_energy_kwh']} kWh over {totals['n_steps']} time steps.")
            text += (
                " Energy in kWh is generation accumulated over the stated period; power in kW is a rate."
                " A prediction interval expresses uncertainty around a prediction, not a model accuracy percentage."
            )
            if result.get("mode") == "replay":
                text += (
                    " Historical replay uses measured weather as model input. It demonstrates the model on"
                    " historical conditions and does not establish tomorrow's forecast accuracy."
                )
            elif result.get("mode") == "live":
                text += ("\nThis saved day-ahead forecast estimates solar generation using forecast weather."
                         " It is an estimate, not a measured generation record. Its accuracy must be checked"
                         " against actual generation measurements after the forecast period.")
        if tool in ("get_validation_metrics", "compare_actual_vs_predicted"):
            text += (
                " MAE measures average absolute prediction error in watts; lower MAE means better performance"
                " when compared on the same evaluation readings. Historical error does not establish live future accuracy."
            )
            # A table supplies numbers, but a sentence-level entailment model
            # needs the relation in prose to verify an LLM's comparison.
            comparators = result.get("comparators") or []
            own = next((c for c in comparators if c.get("comparator") == "own model"), None)
            labels = {"pvwatts": "PVWatts", "persistence step": "previous reading",
                      "persistence day": "previous day", "climatology hour": "historical hourly average"}
            if own and own.get("mae_w") is not None:
                lower = [c for c in comparators if c.get("mae_w") is not None and c["mae_w"] > own["mae_w"]]
                if lower:
                    others = ", ".join(f"{labels.get(c['comparator'], c['comparator'])} ({c['mae_w']} W)" for c in lower)
                    site = (result.get("context") or {}).get("site_name") or "this site"
                    text += (f"\nThe GridMind model has a lower mean absolute error (MAE) of {own['mae_w']} W"
                             f" compared to {others} predictions for {site} on the matched historical test readings.")
                    text += ("\nThis means smaller average prediction errors on these historical test readings."
                             " It does not prove the same accuracy on future forecasts using forecast weather.")
        chunks.append({"chunk_id": f"SITE-DATA#{len(chunks)+1}", "doc_id": "SITE-DATA",
                       "title": f"Read-only evidence: {tool}", "text": f"{tool}\n{text}",
                       "source_path": result.get("source", "read-only site tool"),
                       "tool": tool})
    return chunks


def explain(run, question, results):
    chunks = evidence(results)
    if not chunks:
        return "", {"method": "unavailable", "sources": []}
    settings = run.settings
    identity = {"revision": "verified-site-explanation-2", "question": question, "results": results,
                "evidence": chunks, "model": settings.synthesis_model or settings.model,
                "provider": settings.provider, "base_url": settings.base_url,
                "temperature": settings.temperature, "seed": settings.seed,
                "nli": settings.nli, "nli_model": settings.nli_model, "threshold": settings.nli_entail_threshold}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    path = settings.cache_dir / "site_explanations" / digest[:2] / f"{digest}.json"
    cached = read_json(path)
    if isinstance(cached, dict) and cached.get("identity") == digest:
        content = cached.get("content") or {}
        checksum = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
        if checksum == cached.get("sha256") and isinstance(content.get("text"), str) and isinstance(content.get("info"), dict):
            numeric = data_agent.verify_numbers(content["text"], results, [])
            if numeric["ok"]:
                return content["text"], {**content["info"], "cached": True, "number_check": numeric}
    text, report = synthesize(
        run, question + " Explain what this result means and what it does not prove, using the supplied site evidence. "
        "Prefer a simple interpretation and its limitation rather than repeating the numeric table.",
        chunks, "local_data_explanation", site_data=True)
    # Cite tools rather than pretend that site records are published documents.
    for chunk in chunks:
        text = text.replace(f"[{chunk['chunk_id']}]", f"({chunk['tool']})")
    numeric = data_agent.verify_numbers(text, results, [])
    if not numeric["ok"]:
        text = ""
    info = {"method": "verified_evidence" if report.get("fallback") else "local_llm",
                  "model": run.settings.synthesis_model or run.settings.model,
                  "verification": report, "number_check": numeric,
                  "sources": chunks}
    supported = [claim for claim in report.get("claims", []) if claim["supported"]]
    if text and info["method"] == "local_llm" and supported and (not settings.nli or all(c["method"] == "nli" for c in supported)):
        content = {"text": text, "info": info}
        try:
            atomic_write_json(path, {"identity": digest, "content": content,
                "sha256": hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()})
        except OSError:
            pass  # A read-only cache never prevents a verified answer.
    return text, info
