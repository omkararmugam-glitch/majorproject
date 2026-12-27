"""Small deterministic local routing and ASGI checks. No language model or site reads."""

import json
import platform
import time
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from gridmind_rag.data_agent import classify, pin_sites, plan_rules


def router_check() -> dict:
    sites = [{"site_id": "demo_a", "site_name": "Test Plant"}]
    cases = [
        ("What was the validation MAE for demo_a?", "data", ["get_validation_metrics"]),
        ("Show quality flags for demo_a", "data", ["get_quality_summary"]),
        (
            "Why was demo_a not validated and what does the SOP say?",
            "mixed",
            ["get_validation_metrics", "get_site_status"],
        ),
        ("Delete demo_a", "refuse", []),
        ("Show registered sites", "data", ["list_sites"]),
        ("What is an inverter?", None, []),
        ("What is the capacity of demo_a?", "data", ["get_site_status"]),
        ("What is the forecast for demo_a tomorrow?", "data", ["get_forecast"]),
    ]
    result = []
    for question, route, tools in cases:
        start = time.perf_counter()
        r = classify(question, sites)
        selected = "refuse" if r["action"] else r["route"]
        calls = (
            plan_rules(question, r["sites"]) if selected in ("data", "mixed") else []
        )
        allowed, _ = pin_sites(calls, r["sites"])
        result.append(
            dict(
                question=question,
                route_match=selected == route,
                tools_match=[c["name"] for c in allowed] == tools,
                arguments_match=all(
                    c["arguments"].get("site_id") == "demo_a"
                    for c in allowed
                    if c["name"] != "list_sites"
                )
                and all(
                    c["arguments"].get("mode") == "live"
                    for c in allowed
                    if c["name"] == "get_forecast"
                ),
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )
        )
    return {
        "scope": "Development fixtures only. No answer generation or tool execution.",
        "cases": result,
    }


def load_check() -> dict:
    import psutil

    from api.main import app

    process = psutil.Process()

    def probe(_):
        start = time.perf_counter()
        response = TestClient(app).get("/api/v1/health")
        return (
            response.status_code,
            1000 * (time.perf_counter() - start),
            process.memory_info().rss,
        )

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = list(pool.map(probe, range(40)))
    seconds = time.perf_counter() - start
    return dict(
        scope="in-process ASGI health endpoint including TestClient setup",
        concurrency=4,
        requests=len(samples),
        errors=sum(s[0] != 200 for s in samples),
        requests_per_s=len(samples) / seconds,
        latency_ms_p50_p95_p99=np.percentile(
            [s[1] for s in samples], [50, 95, 99]
        ).tolist(),
        max_sampled_rss_mib=max(s[2] for s in samples) / 2**20,
        processor=platform.processor(),
        logical_cores=psutil.cpu_count(),
        ram_gib=psutil.virtual_memory().total / 2**30,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = {"router": router_check(), "asgi": load_check()}
    with args.output.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2)
    print(results["asgi"])
