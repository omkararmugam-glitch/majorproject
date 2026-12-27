"""Final integration audit with real local LLM, real sources and registered site data."""
from pathlib import Path
import json
import time
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api import rag_middleware
from api.routes import rag
from gridmind_rag.local_assistant import local_settings
from gridmind_rag.service import RagService

out=Path("../RAG-Final-Audit")
out.mkdir(exist_ok=True)
s=local_settings("qwen2.5:3b").with_(include_reference_corpus=True,reference_source="solar_library",
 trace_dir=(out/"traces").resolve(),audit_db_url="sqlite:///"+(out/"audit.db").resolve().as_posix())
svc=RagService(s)
app=FastAPI()
app.include_router(rag.router)
rag_middleware.install(app,["http://localhost:8501"])
app.dependency_overrides[rag.get_service]=lambda:svc
sid="03_colorado_forecast_pvdaq_4_ec4601d1"
cases=[
 ("general","assistant","In two sentences, why do solar panels produce less electricity in winter?",None),
 ("selected_dataset","assistant","What is its MAE?",sid),
 ("documents","documents","What does published research say about soiling losses in photovoltaic systems?",None),
 ("assistant_sources","assistant","What does published research say about soiling losses in photovoltaic systems?",None),
 ("mixed","assistant","How does the Colorado model compare with PVWatts and previous-day prediction, and what does published research say about module temperature and solar power?",None),
 ("mixed_soiling","assistant","How does the Colorado model compare with PVWatts and previous-day prediction, and what does published research say about soiling losses in photovoltaic systems?",None),
 ("missing","assistant","Show the Colorado actual generation on 2040-01-01.",None),
 ("ambiguous","assistant","What is the Nevada model MAE?",None),
 ("invalid_selection","assistant","What is its MAE?","unregistered_dataset"),
]
records=[]
with TestClient(app) as client:
 for name,mode,q,site in cases:
  payload=dict(query=q,answer_mode=mode,include_trace=True)
  if site:payload["site_id"]=site
  t=time.perf_counter()
  response=client.post("/rag/ask",json=payload)
  body=response.json()
  trace=body.get("trace") or {}
  citations=body.get("citations") or []
  record=dict(name=name,question=q,selected_site=site,http=response.status_code,
    seconds=round(time.perf_counter()-t,2),status=body.get("status"),route=body.get("route"),
    answer=body.get("answer"),error=body.get("detail"),tools=(body.get("data") or {}).get("tools"),
    citations=citations,verification=trace.get("verification"),usage=body.get("usage"),
    data_verification=(body.get("data") or {}).get("verification"),
    nodes=trace.get("nodes"),trace_id=body.get("trace_id"),
    synthesis_model=s.synthesis_model or s.model)
  expected_http=422 if name=="invalid_selection" else 200
  passed=response.status_code==expected_http
  if name in ("mixed","mixed_soiling","selected_dataset"):
   required=["7.456","11.089","123.323"] if name in ("mixed","mixed_soiling") else ["7.456"]
   passed &= body.get("status")=="answered" and all(n in body.get("answer","") for n in required)
   passed &= "get_validation_metrics" in (record["tools"] or [])
  if name in ("mixed","mixed_soiling","documents","assistant_sources"):
   passed &= bool(citations) and all(c.get("exists") and c.get("supported") is not False
                                    and svc.source(c["chunk_id"]) is not None for c in citations)
   if name in ("mixed","mixed_soiling"):
    passed &= body.get("route")=="mixed" and bool((body.get("usage") or {}).get("llm_calls"))
    passed &= (trace.get("verification") or {}).get("n_supported",0)>0
  if name=="ambiguous":passed &= body.get("status")=="abstained"
  if name=="missing":passed &= "not measured" in body.get("answer","").lower()
  if name=="general":passed &= body.get("route")=="general" and not citations
  record["passed"]=bool(passed)
  records.append(record)
  (out/"live_results.json").write_text(json.dumps(records,indent=2,ensure_ascii=True))
  print(name,response.status_code,record["status"],record["route"],len(citations),record["seconds"],"PASS" if passed else "FAIL",flush=True)
print("Summary",sum(r["passed"] for r in records),"/",len(records),flush=True)

