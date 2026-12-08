"""The error class, stopped at the source: empty fits, reduced inputs, refusal versus error, and the failure surface.

* Zero rows or zero features never reach sklearn: the real condition is raised first, naming the stage.
* An irradiance-only dataset (one environmental input) trains: the multivariate reference is 1 x 1, not a crash.
* An internal condition (a path, a permission, a defect) is an ERROR, never a refusal, never an abstention.
* The interface turns any failure into: what failed, in which step, the underlying message, and what is intact.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from tests.fixtures.synthetic import SITE_B, generate


# --------------------------------------------------------------------------- empty fits
def test_zero_rows_names_the_last_stage_that_removed_rows():
    from src.models import EmptyTrainingSet, require_rows
    with pytest.raises(EmptyTrainingSet) as e:
        require_rows("site_x conditional_env", [("cleaning (rows in the cleaned record)", 5000),
                                                ("the quality flags (is_trainable)", 0),
                                                ("building the design matrix", 0)])
    msg = str(e.value)
    assert "0 rows after the quality flags" in msg and "from 5,000 rows after cleaning" in msg
    assert "last stage to remove rows was the quality flags" in msg
    require_rows("ok", [("a", 3), ("b", 2)])                          # rows left: nothing raised


def test_zero_features_names_what_was_dropped():
    from src.models import EmptyTrainingSet, require_features
    with pytest.raises(EmptyTrainingSet, match="0 features after dropping excluded as leakage: module_temp"):
        require_features("s c", [], {"excluded as leakage": ["module_temp"], "absent from the file": []})
    require_features("s c", ["irradiance"], {})


def test_fit_refuses_an_empty_matrix_before_sklearn_can():
    from sklearn.linear_model import LinearRegression
    from src.models import EmptyTrainingSet, _fit
    with pytest.raises(EmptyTrainingSet, match="0 rows x 1 features"):
        _fit(LinearRegression(), pd.DataFrame({"irradiance": []}, dtype=float), pd.Series([], dtype=float))


def test_train_and_compare_reports_an_emptied_frame_not_sklearns_message():
    """Every row flagged untrainable (e.g. power in kW read as W failing plausibility): the real condition."""
    from src.cleaning.provenance import Provenance, tag
    from src.models import EmptyTrainingSet, train_and_compare
    t = pd.date_range("2021-01-01 06:00", periods=24 * 30, freq="h")
    df = pd.DataFrame({CFG.TIME_COL: t, "power": 100.0, "irradiance": 500.0, "is_trainable": False,
                       "quality_flag": "bound_violation:power"})
    with pytest.raises(EmptyTrainingSet) as e:
        train_and_compare(tag(df, Provenance.MEASURED), "conditional", "env", site_id="probe")
    assert "0 rows after the quality flags (is_trainable)" in str(e.value)
    assert "at least one array" not in str(e.value)


def test_a_single_environmental_input_has_a_1x1_reference_and_none_has_no_reference():
    from src.models import mahalanobis_reference
    X = pd.DataFrame({"irradiance": np.linspace(100, 900, 50)})
    m = mahalanobis_reference(X)
    assert m["features"] == ["irradiance"] and np.array(m["cov_inv"]).shape == (1, 1) and m["threshold"] > 0
    assert mahalanobis_reference(pd.DataFrame({"tod_sin": [0.1, 0.2]})) is None


def test_an_irradiance_only_dataset_trains_instead_of_crashing(tmp_path, monkeypatch):
    """Was: LinAlgError '0-dimensional array given' in mahalanobis_reference for every file without temperatures."""
    import src.models as M
    import src.registry as R
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression
    from src.ingestion.graph import run
    from src.ingestion.train import train_and_register
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=tmp_path / "models"))
    monkeypatch.setattr(M, "model_registry", lambda task="conditional", horizon_minutes=0: {
        "mean": (lambda: DummyRegressor(), {}), "linear": (lambda: LinearRegression(), {}),
        "random_forest": (lambda: M.DeterministicRandomForest(n_estimators=5, n_jobs=1, random_state=0), {})})
    b = generate(SITE_B).drop(columns=[SITE_B.columns[k] for k in ("tmod", "tamb", "wind")])
    spikes = b.index[b[SITE_B.columns["power"]] > 0][::40][:40]
    b.loc[spikes, SITE_B.columns["power"]] = SITE_B.capacity_w * 5      # real defects: the checks have something
    st = run(b, "irradiance_only.csv")
    assert st["result"]["status"] == "ok"
    out = train_and_register(st, "irr_only", name="irr_only")
    assert out["summary"] and out["model_rung"].startswith(("irradiance only", "full feature set"))


def test_irradiance_is_never_flagged_as_leakage_however_well_it_correlates():
    """The empty-array root cause: a clean plant's power tracks POA at r >= 0.99, rule 1 flagged irradiance, it was
    excluded, and an irradiance-only file reached sklearn with 0 features."""
    from src.ingestion.graph import run
    from src.leakage import detect_leakage
    b = generate(SITE_B).drop(columns=[SITE_B.columns[k] for k in ("tmod", "wind")])
    st = run(b, "clean_plant.csv")
    tr = st["clean"].loc[st["clean"]["is_trainable"]]
    assert np.corrcoef(tr["power"], tr["irradiance"])[0, 1] >= CFG.LEAKAGE_CORR_THRESHOLD   # the trigger is present
    assert "irradiance" not in st["mapping"].excluded_canonical and not st["mapping"].leakage
    # a genuine copy of the target is still caught
    df = pd.DataFrame({"power": tr["power"].to_numpy(), "irradiance": tr["irradiance"].to_numpy(),
                       "p_copy": tr["power"].to_numpy() * 1.0001})
    found = detect_leakage(df, "power")
    assert "p_copy" in found and "irradiance" not in found


# --------------------------------------------------------------------------- refusal versus error
@pytest.mark.parametrize("exc,internal", [
    (FileExistsError("versions/1.0.0 exists"), True), (FileNotFoundError("no dir"), True),
    (PermissionError("denied"), True), (NotADirectoryError("x"), True), (KeyError("reasons"), True),
    (TypeError("render() got an unexpected keyword argument 'prelude'"), True), (RuntimeError("x"), True),
    (ValueError("no site_id given"), False)])
def test_internal_conditions_are_errors_and_domain_conditions_are_refusals(exc, internal):
    from src.errors import is_internal
    assert is_internal(exc) is internal


def test_domain_refusal_classes_stay_refusals():
    from src.errors import is_internal
    from src.ingestion.train import Refused
    from src.models import EmptyTrainingSet
    from src.registry import NoGeometry, NoSite
    from src.site_training import InsufficientHistory
    for cls in (Refused, InsufficientHistory, EmptyTrainingSet, NoSite, NoGeometry):
        assert not is_internal(cls("x")), cls


def test_a_tool_that_fails_internally_is_an_error_not_an_abstention():
    from src.agents import graph as G
    out = G._tool_failure("prediction", FileNotFoundError("artifacts/sites/x/conditional_env.joblib"))
    assert out["tool_internal"] and out["tool_errors"]
    pre = G.precheck_node({"question": "q", "routing": {}, "tool_internal": out["tool_internal"]})
    assert pre["pre_abstention"]["code"] == "TOOL_ERROR"
    refusal = G._tool_failure("prediction", ValueError("no site_id given: there is no default site"))
    assert "tool_internal" not in refusal                     # a refusal leaves the gate to abstain, naming it


def test_an_error_answer_is_never_counted_as_an_abstention():
    from app.components.activity import outcome_of
    assert outcome_of({"status": "error", "abstain_code": "TOOL_ERROR"}) is None
    assert outcome_of({"status": "error", "abstain_code": "LLM_UNAVAILABLE"}) is None
    assert outcome_of({"status": "abstained", "abstain_code": "A2_INSUFFICIENT_EVIDENCE"}) == "abstained"


def test_checks_not_running_is_an_error_on_the_data_page_not_a_refusal():
    from app.components import upload_chain as U
    ds = {"steps": {"detect": {"status": "ok"}, "confirm": {"status": "ok"}},
          "ingest": {"result": {"status": "failed: checks not running", "findings": [
              {"symptom": "8 checks ran over 13434 values and flagged 1", "diagnosis": "the checks are not running"}]}}}
    U._clean(ds)
    assert ds["steps"]["clean"]["status"] == "error"
    assert "checks are not running" in ds["steps"]["clean"]["error"]
    assert U.current_state(ds)[0] == "3. Clean: error (not a refusal)"


def test_an_interrupted_training_is_recorded_as_interrupted(tmp_path, monkeypatch):
    import json
    import src.registry as R
    from streamlit.runtime.scriptrunner_utils.exceptions import StopException
    from src.ingestion.train import FAILED_MARKER, version_slot
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=tmp_path))
    R.register_site("s", {"name": "s"})
    (tmp_path / "s" / "pvwatts_physics.json").write_text(json.dumps({"model_version": "1.0.0"}), encoding="utf-8")
    with pytest.raises(StopException):
        with version_slot("s"):
            raise StopException()
    marker = next((tmp_path / "s" / "versions").glob(f"*/{FAILED_MARKER}"))
    assert json.loads(marker.read_text(encoding="utf-8"))["error"].startswith("interrupted (StopException)")


# --------------------------------------------------------------------------- the failure surface
def test_a_page_failure_shows_what_where_message_and_what_is_intact():
    from streamlit.testing.v1 import AppTest

    def page():
        import streamlit as st
        from app.components import failure
        with failure.guard("Demo step", "The demo could not be shown"):
            raise FileExistsError("artifacts/sites/x/versions/1.0.0 exists")
        st.rerun  # noqa: B018  (control flow names stay importable)

    at = AppTest.from_function(page).run()
    assert not at.exception                                      # no traceback reaches the screen
    body = "\n".join(h.proto.body for h in at.get("html"))
    assert "The demo could not be shown" in body and "Demo step" in body
    assert "FileExistsError: artifacts/sites/x/versions/1.0.0 exists" in body and "Nothing was changed" in body
    assert at.session_state["_ui_failures"][0]["step"] == "Demo step"


def test_streamlit_control_flow_passes_through_the_guard():
    from streamlit.testing.v1 import AppTest

    def page():
        import streamlit as st
        from app.components import failure
        if not st.session_state.get("again"):
            st.session_state["again"] = True
            with failure.guard("x"):
                st.rerun()
        st.write("reran")

    at = AppTest.from_function(page).run()
    assert not at.exception and at.markdown[0].value == "reran"
    assert "_ui_failures" not in at.session_state                # st.rerun was not recorded as a failure


def test_the_interface_never_shows_error_details():
    from pathlib import Path
    cfg = (Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'showErrorDetails = "none"' in cfg
    main = (Path(__file__).resolve().parents[1] / "app" / "main.py").read_text(encoding="utf-8")
    assert "failure.guard(" in main and "page.run()" in main
