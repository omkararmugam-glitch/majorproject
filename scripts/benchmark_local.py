"""Run from the project root with python -m scripts.benchmark_local. No network."""

import hashlib
import json
import os
import secrets
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import psutil
from fastapi.testclient import TestClient

from scripts.research_ops import router_check


def measure(call, repeats=30):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(1000 * (time.perf_counter() - start))
    return stats(times)


def stats(times):
    return dict(
        samples=len(times), p95_ms=float(np.percentile(times, 95)), max_ms=max(times)
    )


def site_requests():
    from api.access import ENV_KEY
    from api.main import app

    token = secrets.token_urlsafe(48)
    policy = {
        hashlib.sha256(token.encode()).hexdigest(): {
            "role": "reader",
            "sites": ["hit_2010"],
        }
    }
    headers = {"Authorization": "Bearer " + token}

    def client(_):
        session = TestClient(app)
        try:

            def request():
                response = session.get("/api/v1/sites/hit_2010", headers=headers)
                if (
                    response.status_code != 200
                    or response.json()["site_id"] != "hit_2010"
                ):
                    raise RuntimeError("Invalid scoped response")

            samples = [measure(request, 1)["max_ms"] for i in range(10)]
            if session.get("/api/v1/sites/other", headers=headers).status_code != 403:
                raise RuntimeError("Reader escaped scope")
            return samples
        finally:
            session.close()

    with (
        patch.dict(os.environ, {ENV_KEY: json.dumps(policy)}),
        ThreadPoolExecutor(10) as pool,
    ):
        return stats([ms for row in pool.map(client, range(10)) for ms in row])


def training_drill(root):
    """Rebuild synthetic candidates in isolation. Restore only our own local output."""
    import joblib
    import shutil
    from src.research_ml import FIELDS, add_physical_features, conditional
    from src.site_data import load_site_clean

    data = load_site_clean("01_upload_synthetic_udaipur_4c22c9b0").set_index(
        "timestamp"
    )
    results = {}
    for name in ("hist_gradient_boosting", "extra_trees", "elastic_net"):
        start = time.perf_counter()
        run = conditional(data, 10000, -0.0035, name, root / name, "synthetic", True)
        results[name] = dict(wall_s=time.perf_counter() - start, timing=run["timing"])
    source = root / "hist_gradient_boosting" / "candidate.joblib"
    reference = joblib.load(source)
    sample = add_physical_features(data[FIELDS].iloc[-720:])
    expected = {k: m.predict(sample) for k, m in reference["models"].items()}
    digest = hashlib.sha256(source.read_bytes()).digest()
    backup = root / "backup.joblib"
    shutil.copyfile(source, backup)

    def restore():
        dest = root / "restored.joblib"
        shutil.copyfile(backup, dest)
        if hashlib.sha256(dest.read_bytes()).digest() != digest:
            raise RuntimeError("Damaged backup")
        restored = joblib.load(dest)
        for k, pred in expected.items():
            np.testing.assert_array_equal(restored["models"][k].predict(sample), pred)

    results["restore_verify_720"] = measure(restore, 5)
    return results


def library_probes():
    from gridmind_rag.solar_library import search

    probes = pd.read_csv(
        Path(__file__).resolve().parents[1]
        / "research/results/retrieval_17dec/probes.csv"
    )
    times = []
    for row in probes.itertuples():
        start = time.perf_counter()
        hits = search(row.query, 5)
        times.append(1000 * (time.perf_counter() - start))
        if row.doc not in {hit["doc_id"] for hit in hits}:
            raise RuntimeError("Title probe regression")
    return stats(times)


def main():
    from app.components import activity, site_outlook
    from src.config import CFG
    from src.solar_advisory import performance, screen

    idx = pd.date_range("2025-01-01", periods=8760, freq="h", tz="UTC")
    power = np.maximum(0, np.sin((idx.hour - 6) * np.pi / 12))
    frame = pd.DataFrame(
        dict(expected_kw=power, actual_kw=power * 0.95, poa_w_m2=power * 1000),
        index=idx,
    )
    record = pd.DataFrame({CFG.TIME_COL: idx, CFG.TARGET: power * 950})
    result = {
        "scope": "Local CPU, synthetic site-year, offline router fixtures, installed library, ASGI in process"
    }
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(os.environ, {activity.DB_ENV: str(Path(tmp) / "empty.db")}),
        patch("src.site_data.load_site_clean", return_value=record),
        patch(
            "src.registry.site_metadata",
            return_value=dict(latitude=25.0, longitude=0.0, rated_capacity_w=1000),
        ),
    ):

        def forecast():
            table, _ = site_outlook._local(
                "benchmark", pd.Timestamp("2026-01-01T01:00Z"), "bench1"
            )
            if len(table) != 720 or not np.isfinite(table.kWh).all():
                raise RuntimeError("Invalid hourly outlook")

        result["cold_outlook"] = measure(forecast, 1)
        result["cached_outlook"] = measure(forecast)
    result["solar_year"] = measure(
        lambda: (performance(frame, 1.0), screen(frame, 1.0)), 5
    )
    cases = [case for i in range(20) for case in router_check()["cases"]]
    if not all(
        c["route_match"] and c["tools_match"] and c["arguments_match"] for c in cases
    ):
        raise RuntimeError("Router regression")
    result["router"] = stats([c["elapsed_ms"] for c in cases])
    result["site_metadata_10_clients"] = site_requests()
    result["library_titles"] = library_probes()
    with tempfile.TemporaryDirectory() as root:
        result["training"] = training_drill(Path(root))
    memory = psutil.Process().memory_info()
    result["peak_bytes"] = getattr(memory, "peak_wset", None)
    result["physical_bytes"] = psutil.virtual_memory().total
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
