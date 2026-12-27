"""Run local Ollama and in-process HTTP checks against the real indexed library."""
from pathlib import Path
import json
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import rag_middleware
from api.routes import rag
from gridmind_rag.local_assistant import local_settings, answer, installed_models
from gridmind_rag.service import RagService
from gridmind_rag import solar_library

out = Path("../RAG-Audit")
out.mkdir(exist_ok=True)
s = local_settings("qwen2.5:3b").with_(
    include_reference_corpus=True, reference_source="solar_library",
    trace_dir=(out/"traces").resolve(), audit_db_url="sqlite:///"+(out/"audit.db").resolve().as_posix())
svc = RagService(s)
results = []
app = FastAPI()
app.include_router(rag.router)
rag_middleware.install(app, ["http://localhost:8501"])
app.dependency_overrides[rag.get_service] = lambda: svc
cases = [
    ("general", "assistant", "In two sentences, why do solar panels produce less electricity in winter?"),
    ("site", "assistant", "How does the Colorado model compare with PVWatts and previous-day prediction?"),
    ("documents", "documents", "What does published research say about soiling losses in photovoltaic systems?"),
    ("assistant_sources", "assistant", "What does published research say about soiling losses in photovoltaic systems?"),
    ("missing", "assistant", "Show the Colorado actual generation on 2040-01-01."),
]
with TestClient(app) as http:
    for name,mode,q in cases:
        start = time.perf_counter()
        response = http.post("/rag/ask",json=dict(query=q,answer_mode=mode,include_trace=True))
        body=response.json()
        entry=dict(name=name,http_status=response.status_code,seconds=round(time.perf_counter()-start,2),
                   question=q,status=body.get("status"),route=body.get("route"),mode=body.get("mode"),
                   answer=body.get("answer"),citations=body.get("citations"),abstention=body.get("abstention"),
                   confidence=body.get("confidence"),usage=body.get("usage"),
                   verification=body.get("trace",{}).get("verification"),trace_id=body.get("trace_id"))
        if response.status_code!=200: entry["error"]=body
        if name=="site":
            entry["matches_saved_metrics"]=all(x in body.get("answer","") for x in ["7.456","11.089","123.323"])
        if name in ("documents", "assistant_sources"):
            entry["sources_resolve"]=all(svc.source(c["chunk_id"]) is not None for c in body.get("citations",[]))
        results.append(entry)
        (out/"live_api_results.json").write_text(json.dumps(results,indent=2,ensure_ascii=True))
        print(name,response.status_code,body.get("status"),body.get("route"),entry["seconds"],
              len(body.get("citations",[])),flush=True)
print("models",installed_models(),flush=True)

