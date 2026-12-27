"""Research-only evidence gates. No write access to the live model registry."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from platform import python_version

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Evidence:
    mae: float
    rmse: float
    normalized_mae: float
    bias: float
    skill: float
    delta_mae_ci_upper: float
    p95_ms: float
    peak_mib: float
    ood_fraction: float
    physical_violations: int
    matched: int
    sample_hash: str
    independent: bool


def review(
    champion: Evidence,
    challenger: Evidence,
    *,
    p95_ms: float,
    peak_mib: float,
    minimum_gain: float,
) -> list[str]:
    """Return blockers. An empty result only permits human review."""
    if not (
        0 <= minimum_gain < 1 and 0 < p95_ms < math.inf and 0 < peak_mib < math.inf
    ):
        raise ValueError("Provide finite resource limits and improvement floor")
    for run in (champion, challenger):
        if any(
            not math.isfinite(getattr(run, f.name))
            for f in fields(run)
            if f.name not in ("sample_hash", "independent")
        ):
            return ["Incomplete metrics"]
        if (
            min(
                run.mae,
                run.rmse,
                run.normalized_mae,
                run.p95_ms,
                run.peak_mib,
                run.physical_violations,
            )
            < 0
            or not 0 <= run.ood_fraction <= 1
            or run.matched <= 0
            or not run.sample_hash
            or run.independent is not True
        ):
            return ["Invalid or non-independent evidence"]
    c = challenger
    failures = {
        "Unmatched samples": champion.matched != c.matched
        or champion.sample_hash != c.sample_hash,
        "Insufficient MAE gain": c.mae >= champion.mae * (1 - minimum_gain),
        "Uncertain gain": c.delta_mae_ci_upper >= 0,
        "Worse secondary errors": c.rmse > champion.rmse
        or abs(c.bias) > abs(champion.bias)
        or c.normalized_mae > champion.normalized_mae
        or c.skill < champion.skill,
        "Resource limit": c.p95_ms > p95_ms or c.peak_mib > peak_mib,
        "Domain or physical failures": c.ood_fraction > champion.ood_fraction
        or c.physical_violations != 0,
    }
    return [key for key, fail in failures.items() if fail]


def drift(reference: pd.Series, recent: pd.Series) -> dict:
    """Use frozen reference quartiles and report missingness separately."""
    old, new = [
        pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan)
        for x in (reference, recent)
    ]
    if min(old.count(), new.count()) < 30:
        raise ValueError("Insufficient finite data")
    q1, median, q3 = old.quantile([0.25, 0.5, 0.75])
    return {
        "iqr_shift": float((new.median() - median) / (q3 - q1)) if q3 > q1 else None,
        "outside_reference": float(
            (~new.dropna().between(old.min(), old.max())).mean()
        ),
        "missing_change": float(new.isna().mean() - old.isna().mean()),
    }


def manifest(files: list[Path]) -> dict:
    if len(set(f.name for f in files)) != len(files):
        raise ValueError("File names must be distinct")
    return {
        "schema": 1,
        "python": python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }


def local_mlflow(folder: Path, evidence: Evidence, model: str, fingerprint: str):
    """Optional metrics-only local mirror. No model registration or remote storage."""
    from mlflow.tracking import MlflowClient

    folder.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(
        tracking_uri="sqlite:///" + (folder / "tracking.db").resolve().as_posix()
    )
    experiment = client.get_experiment_by_name("gridmind-local")
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            "gridmind-local", artifact_location=folder.resolve().as_uri()
        )
    )
    run = client.create_run(experiment_id)
    rid = run.info.run_id
    try:
        client.log_param(rid, "candidate", model)
        client.log_param(rid, "input_sha256", fingerprint)
        for key, value in asdict(evidence).items():
            if type(value) in (float, int) and math.isfinite(value):
                client.log_metric(rid, key, value)
    except Exception:
        client.set_terminated(rid, status="FAILED")
        raise
    client.set_terminated(rid)
    return rid
