"""One upload, start to end, as the Data page runs it: read -> ingestion graph -> tier + metadata -> train or baselines ->
register -> validate on the site's own held-out days.

The page runs these steps one at a time (its upload chain); the conformance suite (scripts/conformance) runs
``ingest_upload``, which calls the SAME functions in the same order, so what the suite measures is what the page does.

Nothing here invents a value: a refusal carries its rule and reason; an output the tier does not support is never
computed; capacity is a proposal until a person confirms it; coordinates are only what the file states or a person
enters (``answers``). No site's model or parameter is read for another site.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.schema import IRRADIANCE, TIMESTAMP

REPAIR_RANK = ("repaired", "quarantined", "reported", "refused", "reverted", "not testable", "none found")


@dataclass
class Upload:
    """What the reading and the graph established, before anything is registered."""
    filename: str
    choice: object = None                    # src.ingestion.sheets.Choice
    state: dict = field(default_factory=dict)
    tier: object = None                      # src.ingestion.tiers.TierRecord
    metadata: object = None                  # src.ingestion.metadata.MetadataRecord
    refusal: Optional[dict] = None           # {"rule", "detail", "stage"}
    native_resolution: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- 1. read
def read(data: bytes, filename: str, sheet: Optional[str] = None) -> Upload:
    """Read the bytes into one table (sheets.choose_table: format check, sheet and header choice, units row, delimiter,
    decimal comma, long-to-wide, date + time columns, epoch, day-first, channel aggregation). A file that is not a table
    is refused here with the specific reason."""
    from src.ingestion.sheets import NoSheetMaps, UnreadableFile, choose_table
    up = Upload(filename)
    try:
        up.choice = choose_table(data, filename, sheet)
    except UnreadableFile as exc:
        up.refusal = {"rule": "Unreadable file", "detail": str(exc), "stage": "read"}
    except NoSheetMaps as exc:
        up.refusal = {"rule": "No table maps", "detail": str(exc), "stage": "read"}
    except Exception as exc:  # noqa: BLE001  (no raw traceback: an explained error, never a refusal)
        up.refusal = _explained(exc, "reading the file", "read")
    return up


def _explained(exc: BaseException, stage: str, where: str) -> dict:
    """``src.errors.explain`` as an Upload refusal record, with the traceback logged and kept (never displayed)."""
    import logging
    import traceback as tb

    from src.errors import explain
    e = explain(exc, stage)
    text = "".join(tb.format_exception(type(exc), exc, exc.__traceback__))
    logging.getLogger(__name__).error("upload failed while %s:\n%s", stage, text)
    return {"rule": e["rule"], "detail": e["detail"], "action": e["action"], "stage": where, "error": e["error"],
            "exception": e["exception"], "traceback": text}


# --------------------------------------------------------------------------- 2. the graph, tier, metadata
def analyse(up: Upload, name: str, disabled_repairs=(), confirmed_mapping=None) -> Upload:
    """Run the ingestion graph on the table, then classify the tier and infer the metadata."""
    from src.ingestion import metadata as MD
    from src.ingestion.graph import run
    from src.ingestion.tiers import classify
    if up.refusal:
        return up
    frame = up.choice.frame
    st = run(frame, name, disabled_repairs=disabled_repairs, confirmed_mapping=confirmed_mapping,
             site_sheet=up.choice.site_sheet)
    up.state = st
    res = st.get("result") or {}
    if res.get("status") in ("refused", "error"):
        r = res.get("refusal") or {}
        up.refusal = {"rule": r.get("rule"), "detail": r.get("detail", ""), "count": r.get("count"), "stage": "graph"}
        for k in ("error", "action", "exception", "traceback", "node"):
            if r.get(k) is not None:
                up.refusal[k] = r[k]
        return up
    if res.get("status") not in ("ok", None):
        up.refusal = {"rule": "Checks did not run", "detail": str(res.get("status")), "stage": "graph",
                      "error": True}
        return up
    try:
        m = st.get("mapping")
        tcol = m.source(TIMESTAMP) if m is not None and TIMESTAMP in m.columns else None
        if tcol is not None and tcol in frame:
            up.native_resolution = MD.resolution(pd.to_datetime(frame[tcol], errors="coerce", utc=True).dropna())
        dropped = tuple(c for c in (st["intake"].dropped_features if st.get("intake") else []))
        up.tier = classify(m.columns, dropped=dropped)
        up.metadata = MD.infer(st, up.choice.summary())
    except Exception as exc:  # noqa: BLE001  (no raw traceback: an explained error, never a refusal)
        up.refusal = _explained(exc, "classifying the tier and inferring the metadata", "metadata")
    return up


# --------------------------------------------------------------------------- 3. register (train, or baselines at T0)
def register(up: Upload, site_id: str, name: str, identity: Optional[dict] = None, update: bool = False) -> dict:
    """Train and register (T1+), or register the power-only site with its baselines (T0)."""
    if up.state.get("power_only"):
        from src.ingestion.power_only import register as register_t0
        return register_t0(up.state, site_id, name=name, identity=identity, update=update)
    from src.ingestion.train import train_and_register
    return train_and_register(up.state, site_id, name=name, identity=identity, update=update)


def finish_registration(site_id: str) -> dict:
    """Mark the site registered, then measure it against its own baselines and PVWatts on its own held-out days and
    move its state on that evidence only (src.ingestion.validation). Returns the evidence (with ``state``)."""
    from datetime import datetime, timezone

    from src.ingestion import validation as V
    from src.registry import register_site, site_metadata
    meta = site_metadata(site_id)
    meta.update(registration="registered", registered_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    register_site(site_id, meta)
    if meta.get("tier") == "T0":
        from src.site_data import load_site_clean
        ev = V.power_only_baselines(load_site_clean(site_id))
    else:
        ev = V.compare(site_id)
    state = V.apply(site_id, ev)
    meta = site_metadata(site_id)
    meta["validation"] = {k: v for k, v in ev.items() if k != "frame"}
    meta.setdefault("field_provenance", {})["site_state"] = {
        "value": state, "source": "measured" if ev.get("n_rows") else "inferred",
        "method": "site state machine (src.site_state) on this site's own held-out evidence "
                  "(src.ingestion.validation): " + (ev.get("rule") or "")}
    register_site(site_id, meta)
    return {**{k: v for k, v in ev.items() if k != "frame"}, "state": state}


def apply_answers(site_id: str, answers: dict, who: str = "user (answered on Data after upload)") -> dict:
    """A person's answers to the metadata questions (coordinates, capacity, ...), through the one edit path
    (src.ingestion.identity.edit_fields): recorded as edited, with who and when. Entered coordinates are a place, so
    the "clock longitude" marker of a fitted longitude no longer applies."""
    from src.ingestion.identity import edit_fields
    from src.registry import register_site, site_metadata
    if not answers:
        return {}
    after = edit_fields(site_id, answers, who=who)
    if {"latitude", "longitude"} & set(after):
        meta = site_metadata(site_id)
        meta["longitude_is_clock_longitude"] = False
        register_site(site_id, meta)
    return after


def confirm_location(site_id: str, latitude: float, longitude: float, *, tilt: Optional[float] = None,
                     azimuth: Optional[float] = None, azimuth_convention: str = "pvlib (180 = south)",
                     timezone: Optional[str] = None, who: str = "a person on Sites") -> dict:
    """A person confirms an EXISTING site's location (not a site created from a place: a site is still what its
    dataset describes). Recorded as edited, with who and when; azimuth stored in pvlib's convention. Then the site's
    tier is decided again: confirmed coordinates and a forecast source that answers make it T3."""
    from src.ingestion.site_sheet import azimuth_to_pvlib, parse_pairs
    if not (-90 <= float(latitude) <= 90 and -180 <= float(longitude) <= 180):
        raise ValueError("latitude must be within -90 to 90 and longitude within -180 to 180")
    answers: dict = {"latitude": float(latitude), "longitude": float(longitude)}
    if tilt is not None:
        if not 0 <= float(tilt) <= 90:
            raise ValueError("tilt must be within 0 to 90 degrees")
        answers["tilt"] = float(tilt)
    if azimuth is not None:
        answers["azimuth"] = azimuth_to_pvlib(float(azimuth), azimuth_convention)[0]
    if timezone:
        tz = parse_pairs([("timezone", timezone), ("latitude", latitude)], "form")
        if not tz or "timezone" not in tz["fields"]:
            raise ValueError(f"'{timezone}' is not an IANA time-zone name (for example Asia/Kolkata)")
        answers.update(timezone=tz["fields"]["timezone"]["value"],
                       utc_offset_hours=tz["fields"]["utc_offset_hours"]["value"])
    after = apply_answers(site_id, answers, who=who)
    tier, probe = reclassify(site_id)
    return {"edited": after, "tier": tier.tier, "probe": probe}


def reclassify(site_id: str):
    """The site's tier decided again from its stored mapping and facts (after its location was confirmed)."""
    from src.registry import has_model, site_dir
    from src.schema import ColumnMapping
    m = ColumnMapping.load(site_dir(site_id) / "column_mapping.json")
    return classify_site(site_id, {"mapping": m}, trained=has_model("conditional_env", site_id))


# --------------------------------------------------------------------------- T3: a forecast source for the site
def forecast_probe(meta: dict) -> Optional[dict]:
    """Ask the forecast source for tomorrow at the site's confirmed coordinates. None when the site has no real
    coordinates (no weather service is ever asked about a guessed place)."""
    from datetime import date, timedelta

    from src.site_state import has_geographic_coordinates
    if not has_geographic_coordinates(meta):
        return None
    from src.weather.client import WeatherUnavailable, fetch
    d = date.today() + timedelta(days=1)
    try:
        f = fetch("forecast", float(meta["latitude"]), float(meta["longitude"]), d, d, averaging="preceding_hour")
    except (WeatherUnavailable, ValueError) as exc:
        from src.privacy import needs_consent
        n = needs_consent(exc)
        if n is not None:                      # held back by the coordinate-sharing setting: nothing was sent
            return {"ok": False, "detail": f"forecast source not asked: {exc}", "needs_consent": n}
        return {"ok": False, "detail": f"forecast source did not answer: {exc}"}
    radiation = next((c for c in ("ghi", "ghi_w_m2", "gti") if c in f and f[c].notna().any()), None)
    n = int(f[radiation].notna().sum()) if radiation else 0
    return {"ok": n > 0, "detail": f"forecast source answered for {d.isoformat()} at the site's coordinates "
                                   f"({n} hourly values)"}


# --------------------------------------------------------------------------- the whole path
def _best_repairs(repairs: list) -> list:
    best: dict = {}
    for r in repairs or []:
        d = r.get("defect")
        o = r.get("outcome", "none found")
        if d not in best or REPAIR_RANK.index(o if o in REPAIR_RANK else "none found") < \
                REPAIR_RANK.index(best[d] if best[d] in REPAIR_RANK else "none found"):
            best[d] = o
    return [{"defect": d, "outcome": o} for d, o in best.items()]


def scored_metadata(up: Upload) -> dict:
    """The metadata facts the conformance keys check, read from what the pipeline decided (never from the key)."""
    st, md = up.state, up.metadata
    m = st.get("mapping")
    out: dict = {}
    nr = up.native_resolution or {}
    if nr.get("minutes"):
        from src.config import CFG
        out["resolution_min"] = ((round(nr["minutes"]) if nr["minutes"] >= 1 else round(nr["minutes"], 4))
                                 if nr["share"] >= CFG.RESOLUTION_REGULAR_SHARE
                                 else "irregular")
    tz = md.get("timezone") if md is not None else None
    out["timezone_aware"] = bool(tz is not None and tz.value == "in the data")
    co = md.get("coordinates") if md is not None else None
    out["coordinates_in_file"] = bool(co is not None and co.source == "read")
    cap = md.get("capacity") if md is not None else None
    out["capacity_w"] = cap.value if cap is not None else None
    if cap is not None and cap.source == "unreliable":      # no number shown: the checks disagreed (person asked)
        out["capacity_declined"] = cap.evidence
    out["units"] = dict(m.units) if m is not None else {}
    out["channels_aggregated"] = bool(any(g.get("action") == "summed" for g in
                                          (up.choice.channels or {}).get("groups", [])))
    out["utc_offset_h"] = getattr(st.get("intake"), "clock_offset_hours", None)
    can = st.get("canonical")
    out["first_timestamp"] = str(pd.to_datetime(can[TIMESTAMP]).min()) if can is not None and len(can) else None
    return out


def ingest_upload(data: bytes, filename: str, *, site_hint: str, answers: Optional[dict] = None,
                  coords_for_t3: Optional[dict] = None, register_site_: bool = True) -> dict:
    """Upload -> site -> forecast, recorded for scoring. ``coords_for_t3``: coordinates a person would enter when asked
    (the suite passes the PUBLISHED coordinates of a public system, recorded as such), applied only after the site is
    registered and used only for the T3 check; never to clean or fit anything."""
    up = analyse(read(data, filename), site_hint)
    rec: dict = {"filename": filename, "notes": list(getattr(up.choice, "notes", []) or [])}
    if up.refusal:
        ref = {k: v for k, v in up.refusal.items() if k != "traceback"}
        rec.update(outcome="error" if up.refusal.get("error") else "refused", refusal=ref)
        if up.refusal.get("error"):          # the report's error table: what failed, where (never a refusal)
            rec["error"] = f"{ref.get('rule')}: {ref.get('exception') or ref.get('detail')}"
        if up.refusal.get("traceback"):
            rec["traceback"] = up.refusal["traceback"]          # for the log and the results file, never shown
        if up.state:
            rec["mapping"] = dict(up.state["mapping"].columns) if up.state.get("mapping") is not None else {}
            rec["repairs"] = _best_repairs((up.state.get("result") or {}).get("repairs"))
        return rec
    st = up.state
    m = st["mapping"]
    rec.update(outcome="accepted", tier=up.tier.tier, file_tier=up.tier.tier, tier_record=up.tier.to_dict(),
               mapping=dict(m.columns),
               metadata=up.metadata.to_dict(), metadata_scored=scored_metadata(up),
               repairs=_best_repairs(st["result"].get("repairs")), power_only=bool(st.get("power_only")),
               resampled=st["result"].get("resampled"))
    if not register_site_:
        return rec
    try:
        return _register_and_check(rec, up, data, site_hint, coords_for_t3)
    except Exception as exc:  # noqa: BLE001  (an internal error after acceptance: counted as a failure, not a refusal)
        r = _explained(exc, "registering, training and validating the site", "register")
        rec.update(outcome="error" if r["error"] else "refused",
                   refusal={k: v for k, v in r.items() if k != "traceback"}, traceback=r["traceback"])
        if r["error"]:
            rec["error"] = f"{r['rule']}: {r['exception']}"
        return rec


def _register_and_check(rec: dict, up: Upload, data: bytes, site_hint: str, coords_for_t3: Optional[dict]) -> dict:
    import hashlib

    from src.ingestion.identity import dataset_identity, derive_identity
    st = up.state
    m = st["mapping"]
    sha = hashlib.sha256(data).hexdigest()
    did = dataset_identity(sha, up.choice.chosen.sheet, m)
    ident = {**derive_identity(up.choice.frame, site_hint, dataset_id=did), "dataset_sha256": sha}
    sid = ident["site_id"]
    out = register(up, sid, ident["name"], identity=ident, update=bool(ident.get("existing")))
    rec.update(site_id=sid, model_rung=out.get("model_rung"), model_version=out.get("model_version"))
    ev = finish_registration(sid)
    rec["validation"] = ev
    rec["state"] = ev["state"]
    if up.choice.site_sheet:                   # the workbook's site sheet: coordinates, timezone, tilt... read
        from src.ingestion.site_sheet import apply_site_sheet
        rec["site_sheet"] = {"sheet": up.choice.site_sheet["sheet"],
                             "read": sorted(apply_site_sheet(sid, up.choice.site_sheet))}
    if coords_for_t3 and all(coords_for_t3.get(k) is not None for k in ("latitude", "longitude")) \
            and not (up.metadata.get("coordinates") and up.metadata.get("coordinates").source == "read"):
        apply_answers(sid, {"latitude": coords_for_t3["latitude"], "longitude": coords_for_t3["longitude"]},
                      who="conformance suite (the system's PUBLISHED coordinates, standing in for a person's answer)")
    tier, probe = classify_site(sid, st, trained=bool(out.get("summary")) if not st.get("power_only") else None)
    rec.update(tier=tier.tier, tier_record=tier.to_dict(), t3_probe=probe)
    rec["forecast_ok"] = forecasts_exist(sid, tier)
    return rec


def classify_site(site_id: str, state: dict, trained: Optional[bool], probe_forecast: bool = True):
    """The site's tier from its file AND its own facts (coordinates, a forecast source answer, the training signal of
    its cleaned record), stored in its record. Returns (TierRecord, forecast probe or None)."""
    from src.ingestion.tiers import classify
    from src.registry import register_site, site_metadata
    meta = site_metadata(site_id)
    m = state["mapping"]
    probe = forecast_probe(meta) if probe_forecast and not state.get("power_only") else None
    signal = None
    if not state.get("power_only"):
        try:
            from src.quality import training_signal
            from src.site_data import load_site_clean
            signal = training_signal(load_site_clean(site_id))
        except Exception:  # noqa: BLE001  (the signal is optional evidence for the tier record)
            signal = None
    tier = classify(m.columns, dropped=tuple(getattr(state.get("intake"), "dropped_features", []) or []), meta=meta,
                    forecast=probe, signal=signal, trained=trained)
    meta["tier"], meta["tier_record"] = tier.tier, tier.to_dict()
    meta["t3_probe"] = probe                       # with ``needs_consent`` when the setting held the request back
    register_site(site_id, meta)
    return tier, probe


def forecasts_exist(site_id: str, tier) -> bool:
    """The forecasts the tier permits exist for this site: T0 its baselines on its own held-out days; T1+ the model
    (or physics-chain) expectation over its record; T3 additionally a day-ahead answer from the forecast source."""
    from src.registry import site_metadata
    meta = site_metadata(site_id)
    ev = meta.get("validation") or {}
    if tier.tier == "T0":
        return bool(ev.get("comparators")) and all(c.get("n_rows") for c in ev["comparators"].values())
    ok = bool(ev.get("n_rows"))
    if tier.tier == "T3":
        ok = ok and bool((tier.t3_check or {}).get("forecast"))
    return ok


def irradiance_present(m) -> bool:
    return m is not None and IRRADIANCE in m.columns
