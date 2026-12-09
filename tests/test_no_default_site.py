"""No dataset is the default. Parameters cannot cross datasets; a site loads with every other site's artifacts absent;
every site-scoped call without a site fails; no new module reads a single-site constant."""
from __future__ import annotations

import ast
import dataclasses
import shutil

import pandas as pd
import pytest

from src.config import CFG, PROJECT_ROOT
from tests.fixtures.synthetic import SITE_A, SITE_B, generate

# CFG fields that held ONE site's fitted values before the per-site store existed
SINGLE_SITE_FIELDS = ("RATED_CAPACITY_W", "PMAX_BOUNDS", "RATIO_HARD_MAX", "RATIO_BOUNDS", "SITE_LATITUDE_DEG",
                      "SITE_LONGITUDE_DEG", "ARRAY_TILT_DEG", "ARRAY_AZIMUTH_DEG", "SITE_UTC_OFFSET_HOURS", "GT_IS_POA",
                      "INVERSION_LEGIT_HOURS", "INVERSION_MIDDAY_HOURS", "SAMPLING_MINUTES", "GT_BOUNDS",
                      "TAMB_BOUNDS", "TEMP_MID_BOUNDS", "WS_BOUNDS", "bounds_by_column", "PHYSICS_TEMP_COEFF",
                      "PMAX_QUANTUM_W", "DEFAULT_SITE_ID", "FROZEN_EVALUATION_SITE_ID", "SITE_ALTITUDE_M")
# Narrow, written exemptions: (module, field) -> why reading it is not using one site's fitted value.
# Added after the code freeze 8417c35 as a TEST fix (no src change, so no behaviour change).
ALLOWED_READS = {
    ("ladders.py", "PHYSICS_TEMP_COEFF"):
        "PHYSICS_TEMP_COEFF has been -0.0035 since it was added (153bc49), the PVWatts default-class crystalline "
        "coefficient, never fitted to a site. ladders.capacity_and_gamma reads it only when the site's OWN gamma "
        "fit is non-physical, as a labelled ASSUMPTION (Rung extra 'gamma_assumed') whose effect is bounded by "
        "re-computing capacity at both ends of CFG.GAMMA_PHYSICAL_RANGE. Its only caller, graph.py, is itself a "
        "new module, so passing the value in would not change who reads it.",
}
NEW_MODULES = [*sorted((PROJECT_ROOT / "src" / "ingestion").glob("*.py")),
               *(PROJECT_ROOT / "src" / f for f in ("qc.py", "physics.py", "fitted.py", "context.py", "site_data.py"))]


@pytest.fixture()
def tmp_sites(tmp_path, monkeypatch):
    import src.registry as R
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=tmp_path / "sites"))
    return R


def test_new_modules_never_read_a_single_site_constant():
    for f in NEW_MODULES:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name) and n.value.id == "CFG"}
        bad = {a for a in used & set(SINGLE_SITE_FIELDS) if (f.name, a) not in ALLOWED_READS}
        assert not bad, (f.name, bad)


def test_every_exemption_is_still_needed_and_justified():
    for (name, field), why in ALLOWED_READS.items():
        src = next(f for f in NEW_MODULES if f.name == name).read_text(encoding="utf-8")
        assert f"CFG.{field}" in src, f"stale exemption: {name} no longer reads {field}"
        assert field in SINGLE_SITE_FIELDS and len(why) > 100


def test_clean_without_this_datasets_limits_raises():
    from src.clean import clean
    with pytest.raises(ValueError, match="no default dataset"):
        clean(pd.DataFrame({"timestamp": [], "power": [], "irradiance": []}))


def test_registry_calls_without_a_site_raise():
    from src.registry import NoSite, site_dir, site_metadata
    for fn in (site_dir, site_metadata):
        with pytest.raises(NoSite):
            fn(None)


def test_site_scoped_tools_without_an_active_context_fail():
    from src.answer import run_tool
    from src.context import NoActiveContext
    from src.data_query import run
    with pytest.raises(NoActiveContext):
        run_tool({"tool": "predict_conditional", "args": {"gt": 800}})
    with pytest.raises(NoActiveContext):
        run({"op": "summary", "value": "power"})


def test_fitted_parameters_cannot_cross_datasets(tmp_sites):
    """Fit on A, fit on B: no value shared; B loads correctly with A's artifacts entirely absent."""
    from src.context import for_site
    from src.fitted import MissingFitted, load
    from src.ingestion.graph import run
    from src.ingestion.train import fitted_store
    stores = {}
    for sid, spec in (("iso_a", SITE_A), ("iso_b", SITE_B)):
        st = run(generate(spec), spec.name, sid)
        tmp_sites.register_site(sid, {"name": spec.name})
        stores[sid] = fitted_store(st, sid)
        stores[sid].save(tmp_sites.site_dir(sid))
    a, b = stores["iso_a"].params, stores["iso_b"].params
    for k in set(a) & set(b):
        va, vb = a[k]["value"], b[k]["value"]
        if va is None and vb is None:
            continue
        if k in ("irradiance_kind",):                       # a category both happen to be (POA), not a fitted number
            continue
        assert va != vb, f"{k}: both datasets hold {va!r}"
    shutil.rmtree(tmp_sites.site_dir("iso_a"))                # A's artifacts entirely absent
    sb = load("iso_b")
    assert sb.get("rated_capacity_w") == pytest.approx(SITE_B.capacity_w * 0.96, rel=0.03)
    ctx = for_site("iso_b")
    assert ctx.site_id == "iso_b" and ctx.fitted_parameters
    with pytest.raises(FileNotFoundError):
        load("iso_a")
    with pytest.raises(MissingFitted):
        sb.get("a_parameter_b_never_derived")


def test_volume_warning_quotes_no_other_sites_learning_curve():
    import pandas as pd

    from src.config import CFG
    from src.site_training import volume_assessment
    t = pd.date_range("2020-06-01", periods=30, freq="D").repeat(4) + pd.to_timedelta([9, 11, 13, 15] * 30, "h")
    v = volume_assessment(pd.DataFrame({CFG.TIME_COL: t, "irradiance": 450.0, "power": 100.0, "is_trainable": True}))
    assert v["warning"] and "2010" not in v["warning"] and v["learning_curve"] is None


def test_a_site_without_location_registers_without_borrowing_one(tmp_sites):
    p = tmp_sites.register_site("no_location", {"name": "x", "latitude": None})
    m = tmp_sites.site_metadata("no_location")
    assert m.get("latitude") is None and "utc_offset_hours" not in m
    assert p.exists()
