"""The states the smoke matrix renders every page under, built once per test session in a temporary directory.

Nothing here touches the real registry, the real activity store or artifacts/evaluation: every registry variant is a
directory of its own (``CFG.MODELS_DIR`` is pointed at it per combination), every archive is its own SQLite file
(``SOLAR_ACTIVITY_DB``), and every upload bundle is produced by the upload chain's OWN step functions on SYNTHETIC data
(tests/fixtures/synthetic.py), not hand-written.

Dimensions (tests/test_smoke_matrix.py):

  sites      none · one unvalidated · one validated · two sites
  artifacts  present · absent (the site is registered, nothing else is on disk)
  model      trained · reduced (a model on a reduced input set) · none (physics chain only)
  upload     nothing · mid-chain (stopped before Train) · refused · completed (registered)
  archive    empty · populated · populated across a model-version boundary
  theme      light · dark

To keep the session short, the reduced model is trained through the real chain (``train_and_register``) with a
two-entry model zoo (mean baseline + linear): the artifact is a genuine reduced-input model and sidecar; which
algorithm won does not change what a page has to render.
"""
from __future__ import annotations

import copy
import json
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL_SITES = ROOT / "artifacts" / "sites"
UNVALIDATED_SRC = REAL_SITES / "syn_test_01_df5e442d"       # a trained, registered, unvalidated site
VALIDATED_SRC = REAL_SITES / "hit_2010"                     # the site validated on its own hold-out

U_ID = "syn_test_01_df5e442d"
V_ID = "hit_2010"
V_ALT = "validated_site"          # validated site for the reduced / physics-only variants
SECOND = "second_site"
ALL_IDS = (U_ID, V_ID, V_ALT, SECOND)

SITES = ("none", "unvalidated", "validated", "two")
ARTIFACTS = ("present", "absent")
MODEL = ("trained", "reduced", "none")
UPLOAD = ("nothing", "mid_chain", "refused", "completed")
ARCHIVE = ("empty", "populated", "version_boundary")
THEME = ("light", "dark")
THEME_NAME = {"light": "daylight", "dark": "emerald"}

MODEL_FILES = ("conditional_*.joblib", "conditional_*.json", "forecast_*.joblib", "forecast_*.json",
               "training_summary.json", "model_comparison.md")


@dataclass(frozen=True)
class Combo:
    sites: str
    artifacts: str
    model: str
    upload: str
    archive: str
    theme: str

    @property
    def id(self) -> str:
        return "-".join((self.sites, self.artifacts, self.model, self.upload, self.archive, self.theme))


def valid(c: Combo) -> Optional[str]:
    """None if the combination can occur; otherwise why it cannot (it is skipped and counted, never silently)."""
    if c.sites == "none":
        if (c.artifacts, c.model) != ("absent", "none"):
            return "no site registered: there is no selected site to have artifacts or a model"
        if c.upload == "completed":
            return "a completed upload registers a site, so 'no site registered' cannot hold"
    elif c.artifacts == "absent" and c.model != "none":
        return "artifacts absent: no model file exists, so the model dimension is 'none'"
    return None


def all_combos() -> list[Combo]:
    import itertools
    return [Combo(*x) for x in itertools.product(SITES, ARTIFACTS, MODEL, UPLOAD, ARCHIVE, THEME)]


# --------------------------------------------------------------------------- helpers
@contextmanager
def models_dir(path: Path):
    from src.config import CFG
    old = CFG.MODELS_DIR
    object.__setattr__(CFG, "MODELS_DIR", path)            # CFG is frozen by design; tests redirect it explicitly
    try:
        yield path
    finally:
        object.__setattr__(CFG, "MODELS_DIR", old)


def _copy_site(src: Path, dest: Path, site_id: str, **meta_update) -> Path:
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("versions", "__pycache__"))
    p = dest / "site.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m.update(site_id=site_id, **meta_update)
    p.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return dest


def _strip_to_physics(d: Path) -> None:
    """Turn a trained site into a physics-chain-only one, the shape ``_train_and_register`` writes when it cannot
    train (pvwatts_physics.json, cannot_train in site.json, no conditional model)."""
    for pat in MODEL_FILES:
        for p in d.glob(pat):
            p.unlink()
    shutil.rmtree(d / "results", ignore_errors=True)
    m = json.loads((d / "site.json").read_text(encoding="utf-8"))
    reason = "SYNTHETIC smoke state: no regime keeps enough clean calibration rows to train"
    pv = {"model_name": "pvwatts_physics", "rated_capacity_w": m.get("rated_capacity_w"),
          "temp_coefficient": m.get("temp_coefficient"), "test_metrics": {"mae": None}, "site_id": m["site_id"],
          "reason": reason, "model_version": "1.0.0", "cannot_train": {"reason": reason, "training_signal": {}},
          "quality": {}}
    (d / "pvwatts_physics.json").write_text(json.dumps(pv, indent=2), encoding="utf-8")
    m.update(cannot_train=reason, degradations=list(m.get("degradations") or []) +
             ["model: PVWatts physics chain (no training)"])
    (d / "site.json").write_text(json.dumps(m, indent=2), encoding="utf-8")


def _strip_to_record(d: Path) -> None:
    """Artifacts absent: the site is registered (site.json) and nothing else is on disk."""
    for p in list(d.iterdir()):
        if p.name != "site.json":
            shutil.rmtree(p) if p.is_dir() else p.unlink()


@contextmanager
def _fast_zoo():
    """Two-entry model zoo (baseline + linear) so the reduced fixture trains in seconds through the real chain."""
    import src.models as M
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression
    old = M.model_registry

    def small(task="conditional", horizon_minutes=0):           # train_and_compare needs one tree model
        return {"mean": (lambda: DummyRegressor(strategy="mean"), {}), "linear": (lambda: LinearRegression(), {}),
                "random_forest": (lambda: M.DeterministicRandomForest(n_estimators=10, n_jobs=1, random_state=0), {})}
    M.model_registry = small
    try:
        yield
    finally:
        M.model_registry = old


# --------------------------------------------------------------------------- upload bundles (the chain's own steps)
def _chain(raw: pd.DataFrame, name: str, through: str):
    """Run the upload chain's step functions in order up to and including ``through`` (bare Streamlit session)."""
    import streamlit as st
    from app.components import upload_chain as U
    st.session_state.clear()
    ds = U.new_bundle(raw, name)
    for step in U.STEPS:
        if not U._ready(ds, step):
            break
        if step == "confirm":
            if (ds["steps"].get("detect") or {}).get("unresolved"):
                break                                      # a tie: the chain waits for a person
            U._auto_confirm(ds)
        elif step == "train":
            U._train(ds, U.Live(None))
        else:
            try:
                U.RUNNERS[step](ds)
            except Exception as exc:  # noqa: BLE001  (as U._advance does: a raising step is an ERROR)
                U._error(ds, step, exc, "smoke fixture")
        if step == through or U.status(ds, step) in ("failed", "error"):
            break
    return ds


def build_bundles(factory: Path) -> dict:
    from tests.fixtures.synthetic import SITE_A, SITE_B, generate
    from app.components import upload_chain as U
    out = {"nothing": None}
    with models_dir(factory):
        a = generate(replace(SITE_A, days=60)).drop(columns=["GHI_Wm2", "DHI_Wm2", "DNI_Wm2"])   # no POA/GHI tie
        mid = _chain(a, "SYNTHETIC_site_A.csv", "explore")
        assert U.status(mid, "explore") == "ok", ("mid-chain fixture did not reach Explore", mid["steps"])
        mid["stop_before"] = "train"
        out["mid_chain"] = mid

        bad = a.copy()
        bad["Timestamp"] = "not recorded"                  # no parseable timestamp: a refusal rule, not an error
        with _fast_zoo():
            ref = _chain(bad, "SYNTHETIC_no_timestamp.csv", "register")
        assert any(v.get("status") == "failed" for v in ref["steps"].values()), ("refused fixture", ref["steps"])
        out["refused"] = ref

        b = generate(SITE_B)
        b = b.drop(columns=[SITE_B.columns[k] for k in ("tmod", "tamb", "wind")])     # irradiance only: reduced
        # a few real-world defects: perfectly clean synthetic data trips the near-zero-flag guard ("checks not running")
        spikes = b.index[b[SITE_B.columns["power"]] > 0][::40][:40]
        b.loc[spikes, SITE_B.columns["power"]] = SITE_B.capacity_w * 5
        with _fast_zoo():
            done = _chain(b, "SYNTHETIC_site_B_irradiance_only.csv", "register")
        assert U.status(done, "register") == "ok", ("completed fixture did not register", done["steps"])
        done["findings_ran"] = True                        # the replay/findings are their own (slow) step
        out["completed"] = done
    return out


def bundle_for(bundles: dict, upload: str, slot_site: str, selected: Optional[str]) -> Optional[dict]:
    """A deep copy of the upload bundle, placed in the selected site's slot. A completed upload IS the selected
    site's dataset, so its train/register outputs name that site."""
    b = bundles[upload]
    if b is None:
        return None
    b = copy.deepcopy(b)
    b["site_id"] = slot_site
    if upload == "completed" and selected:
        for step in ("train", "register"):
            b["steps"][step]["site_id"] = selected
    return b


# --------------------------------------------------------------------------- registries
def build_registries(base: Path, reduced_src: Path) -> dict:
    """{(sites, artifacts, model): (MODELS_DIR, selected site id or None)}."""
    regs: dict = {}

    def unvalidated(d: Path, model: str, artifacts: str, site_id: str = U_ID) -> None:
        src = {"trained": UNVALIDATED_SRC, "reduced": reduced_src, "none": UNVALIDATED_SRC}[model]
        s = _copy_site(src, d / site_id, site_id, registration="registered",
                       physics_chain_validated_on_own_holdout=False)
        if model == "none":
            _strip_to_physics(s)
        if artifacts == "absent":
            _strip_to_record(s)

    def validated(d: Path, model: str, artifacts: str) -> str:
        if model == "trained" or artifacts == "absent":
            sid = V_ID
            s = _copy_site(VALIDATED_SRC, d / sid, sid)
        else:
            sid = V_ALT
            s = _copy_site({"reduced": reduced_src, "none": UNVALIDATED_SRC}[model], d / sid, sid,
                           registration="registered", physics_chain_validated_on_own_holdout=True,
                           name="validated smoke site")
            if model == "none":
                _strip_to_physics(s)
        if artifacts == "absent":
            _strip_to_record(s)
        return sid

    d = base / "none"
    d.mkdir(parents=True)
    regs[("none", "absent", "none")] = (d, None)
    for artifacts in ARTIFACTS:
        for model in MODEL:
            if artifacts == "absent" and model != "none":
                continue
            d = base / f"unvalidated_{artifacts}_{model}"
            d.mkdir(parents=True)
            unvalidated(d, model, artifacts)
            regs[("unvalidated", artifacts, model)] = (d, U_ID)

            d = base / f"validated_{artifacts}_{model}"
            d.mkdir(parents=True)
            regs[("validated", artifacts, model)] = (d, validated(d, model, artifacts))

            d = base / f"two_{artifacts}_{model}"
            d.mkdir(parents=True)
            unvalidated(d, model, artifacts)
            _copy_site(UNVALIDATED_SRC, d / SECOND, SECOND, registration="registered", name="second smoke site",
                       physics_chain_validated_on_own_holdout=False)
            regs[("two", artifacts, model)] = (d, U_ID)
    return regs


# --------------------------------------------------------------------------- archives
def _forecast_rows(A, site_id: str, version: str, start: pd.Timestamp, days: int, pred: float) -> list:
    out = []
    for h in range(days * 24):
        t = start + pd.Timedelta(hours=h)
        if 3 <= t.hour <= 11:
            out.append(A.forecast_row(mode="replay", site_id=site_id, issue_time=t - pd.Timedelta(hours=1),
                                      target_time=t, model_name="SYNTHETIC", site_state="ACCUMULATING",
                                      weather_tier="1", predicted_w=pred, model_version=version,
                                      notes="SYNTHETIC smoke row"))
    return out


def build_archives(base: Path) -> dict:
    """{archive state: path of a template SQLite file} (each combination runs on a fresh copy)."""
    import os
    from app.components import activity as A
    out = {}
    old = os.environ.get(A.DB_ENV)
    try:
        for state in ARCHIVE:
            p = base / f"activity_{state}.db"
            os.environ[A.DB_ENV] = str(p)
            with A.connection():                          # schema, no rows
                pass
            if state != "empty":
                t0 = pd.Timestamp("2010-06-01 00:00", tz="UTC")
                versions = ("1.0.0",) if state == "populated" else ("1.0.0", "1.0.1")
                for sid in ALL_IDS:
                    for i, v in enumerate(versions):
                        A.append_forecasts(_forecast_rows(A, sid, v, t0 + pd.Timedelta(days=14 * i), 14, 150.0 - 5 * i))
                    t = A.forecasts(sid, "replay")
                    A.attach_forecast_actuals("replay", sid, {x: 129.0 for x in t["target_time_utc"].map(A.utc_iso)},
                                              "SYNTHETIC")
                    A.record_error("SYNTHETIC smoke question", "llm_error", "SYNTHETIC", site_id=sid)
            out[state] = p
    finally:
        if old is None:
            os.environ.pop(A.DB_ENV, None)
        else:
            os.environ[A.DB_ENV] = old
    return out


# --------------------------------------------------------------------------- the world
@dataclass
class World:
    registries: dict
    archives: dict
    bundles: dict


def build(base: Path) -> World:
    import logging
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    factory = base / "factory"
    factory.mkdir(parents=True)
    bundles = build_bundles(factory)
    reduced_id = bundles["completed"]["steps"]["register"]["site_id"]
    reduced_src = factory / reduced_id
    side = json.loads((reduced_src / "conditional_env.json").read_text(encoding="utf-8"))
    feats = side.get("features") or side.get("feature_names") or []
    assert "module_temp" not in feats and "ambient_temp" not in feats, ("the reduced fixture is not reduced", feats)
    return World(registries=build_registries(base / "registries", reduced_src),
                 archives=build_archives(base / "archives"), bundles=bundles)


__all__ = ["ALL_IDS", "ARCHIVE", "ARTIFACTS", "Combo", "MODEL", "SITES", "THEME", "THEME_NAME", "UPLOAD", "World",
           "all_combos", "build", "bundle_for", "models_dir", "valid"]
_ = np
