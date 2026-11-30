"""Per-site training flow: give a plant with history its own validated model.

``train_site_models`` runs the EXISTING pipeline for an arbitrary dataset — a confirmed column
mapping (``schema.ColumnMapping``; proposed by ``schema.detect_schema``, never auto-accepted),
canonical conversion with logged unit conversions and leakage detection (``ingest.prepare``),
schema check (``validate.check_schema``), cleaning (``clean.clean``),
features + whole-day hold-out + per-task CV + model comparison + evaluation + persistence
(``models.train_and_compare``) — and stores the result under the site's registry entry. No step
is re-implemented here; this module only adds the volume guards and the registry bookkeeping.

Each site model carries its own validity domain: ``feature_ranges``, the Mahalanobis reference,
regime errors and conformal intervals are all computed from THAT site's data inside
``train_and_compare``.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

DEFAULT_FEATURE_SETS = ("env", "env_time")    # the conditional models predict_conditional/dayahead use


class InsufficientHistory(ValueError):
    """Raised when a dataset has fewer than ``CFG.MIN_TRAIN_DAYS`` days of trainable data."""


def history_days(clean_df: pd.DataFrame) -> int:
    """Distinct calendar days that contain at least one trainable row."""
    t = clean_df.loc[clean_df["is_trainable"], CFG.TIME_COL]
    return int(t.dt.normalize().nunique())


def volume_assessment(n_days: int) -> dict:
    """Guard verdict for ``n_days`` of history (CONFIG minimum and warning thresholds only).

    No other dataset's learning curve is quoted: an expected error or crossover measured on one site is FITTED to it
    and says nothing about this one."""
    out = {"n_days": n_days, "min_days": CFG.MIN_TRAIN_DAYS, "warn_days": CFG.WARN_TRAIN_DAYS,
           "learning_curve": None, "allowed": n_days >= CFG.MIN_TRAIN_DAYS, "warning": None, "refusal": None}
    if not out["allowed"]:
        out["refusal"] = (f"Only {n_days} days of usable history; at least {CFG.MIN_TRAIN_DAYS} are required (CONFIG). "
                          "Below that the whole-day hold-out and the day-blocked cross-validation cannot be built, so "
                          "the model's error could not be measured. The physics chain needs no training.")
    elif n_days < CFG.WARN_TRAIN_DAYS:
        out["warning"] = (f"Only {n_days} days of history (under {CFG.WARN_TRAIN_DAYS}, CONFIG): the hold-out is small, "
                          "so this site's measured error is itself uncertain; compare with its physics chain.")
    return out


def train_site_models(df: pd.DataFrame, site_id: str, site_metadata: dict,
                      feature_sets: tuple[str, ...] = DEFAULT_FEATURE_SETS,
                      horizons: Optional[tuple[int, ...]] = None, mapping=None, prepared: Optional[dict] = None,
                      excluded_extra: tuple[str, ...] = (), model_version: Optional[str] = None) -> dict:
    """Clean, guard, train, evaluate and register models for one site.

    Args:
        df: raw frame in the source schema (as read from the plant's export).
        site_id: registry key (letters, digits, ``_`` or ``-``); must not be the 2010 site.
        site_metadata: at least latitude, longitude, tilt, azimuth, rated_capacity_w
            (optional: utc_offset_hours, module, name).
        feature_sets: conditional feature sets to train (default ``env`` and ``env_time``).
        horizons: optional short-horizon forecast horizons to train as well.
        mapping: the CONFIRMED ``ColumnMapping`` for ``df``. Without one, ``detect_schema`` proposes a
            mapping and training proceeds only if nothing needs a human decision (no ambiguity, no unit
            conversion, all required columns found) — the acceptance is recorded as automatic.

    Returns:
        A summary dict: volume verdict (with any warning), cleaning counts, and per-model
        selected algorithm / CV MAE / test MAE.

    Raises:
        ValueError: invalid site id or schema; ``InsufficientHistory`` below the minimum volume.
    """
    import re

    from src import validate as V
    from src.clean import clean, cleaning_limits
    from src.ingest import parse_raw, prepare
    from src.models import train_and_compare
    from src.registry import register_site, site_dir
    from src.schema import TIMESTAMP, detect_schema
    from src.utils.io import save_json

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", site_id or ""):
        raise ValueError(f"invalid site_id {site_id!r}: use letters, digits, '_' or '-'")
    if site_id == CFG.FROZEN_EVALUATION_SITE_ID:
        raise ValueError(f"{site_id!r} carries the frozen evaluation; it is never retrained in place")
    if prepared is not None:                       # the ingestion graph already cleaned it with THIS dataset's limits
        mapping, clean_df, report, limits = (prepared["mapping"], prepared["clean"], prepared["report"],
                                             prepared["limits"])
        conv_log = []
    elif mapping is None:
        mapping = detect_schema(df, source_name=site_metadata.get("source_file"))
        if mapping.ambiguities or mapping.conversions or mapping.missing_required:
            raise ValueError("column mapping needs a decision before training: "
                             + "; ".join(mapping.blocking_reasons()[:-1]))
        mapping.confirm()
        mapping.choices["_acceptance"] = {"chosen": "automatic", "candidates": [],
                                          "why": "unambiguous aliases, plausible values, no unit conversion"}
    if prepared is None:
        raw = parse_raw(df, mapping.source(TIMESTAMP))    # parse + sort + 0-based index
        canon, conv_log = prepare(raw, mapping)          # rename, convert units (confirmed), detect leakage
        errors = V.check_schema(canon)
        if errors:
            raise ValueError(f"schema errors: {errors}")
        raise ValueError("train_site_models needs the ingestion graph's prepared output (src.ingestion.train): "
                         "there are no default cleaning limits")
    from src.cleaning.provenance import Provenance, tag
    clean_df = tag(clean_df, Provenance.MEASURED)          # the plant's own export: on-site instruments
    verdict = volume_assessment(history_days(clean_df))
    if not verdict["allowed"]:
        raise InsufficientHistory(verdict["refusal"])
    if verdict["warning"]:
        log.warning("[%s] %s", site_id, verdict["warning"])

    t = clean_df.loc[clean_df["is_trainable"], CFG.TIME_COL]
    from src.clean import derived_domain_from_report
    meta = {**site_metadata, "training_days": verdict["n_days"],
            "training_span": [t.min().isoformat(), t.max().isoformat()],
            "validity_domain": derived_domain_from_report(report),
            "inputs_absent": mapping.missing_optional, "inputs_excluded_as_leakage": mapping.excluded_canonical,
            "power_bounds": [None if v is None else float(v) for v in limits["power_bounds"]],
            "volume_warning": verdict["warning"], "coordinates_inferred": site_metadata.get("coordinates_inferred", False)}
    register_site(site_id, meta)
    save_json(report, site_dir(site_id) / "cleaning_report.json")
    mapping.save(site_dir(site_id) / "column_mapping.json")
    if conv_log:
        save_json(conv_log, site_dir(site_id) / "unit_conversions.json")
    excluded = tuple(mapping.excluded_canonical) + tuple(excluded_extra)

    models = {}
    for fs in feature_sets:
        s = train_and_compare(clean_df, "conditional", fs, site_id=site_id, excluded=excluded, limits=limits,
                              model_version=model_version)
        sel = next(r for r in s["runs"] if r["name"] == s["selected_model"])
        models[f"conditional_{fs}"] = {"selected": s["selected_model"], "cv_mae": sel["cv_mae"],
                                       "test_mae": sel["result"].mae, "n_test_days": s["n_test_days"]}
    for h in horizons or ():
        s = train_and_compare(clean_df, "forecast", horizon_minutes=h, site_id=site_id, model_version=model_version,
                              excluded=excluded,
                              limits=limits)
        sel = next(r for r in s["runs"] if r["name"] == s["selected_model"])
        models[f"forecast_h{h}"] = {"selected": s["selected_model"], "cv_mae": sel["cv_mae"],
                                    "test_mae": sel["result"].mae, "n_test_days": s["n_test_days"]}
    summary = {"site_id": site_id, "volume": verdict, "warning": verdict["warning"],
               "mapping": mapping.columns, "unit_conversions": conv_log,
               "leakage_excluded": mapping.excluded_columns, "inputs_absent": mapping.missing_optional,
               "cleaning": {"rows_in": report.rows_in, "rows_trainable": report.rows_trainable,
                            "flagged": report.rows_out - report.rows_trainable},
               "models": models}
    save_json(summary, site_dir(site_id) / "training_summary.json")
    log.info("[%s] trained %s", site_id, list(models))
    return summary
