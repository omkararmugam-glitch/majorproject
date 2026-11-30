"""The ingestion graph: six nodes, one conditional edge (ASSESS), one retry; the five refusals and nothing else; every
check states ran / not applicable / could not run; the deliberately degraded copies degrade a rung and say so."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.ingestion import graph as G
from src import qc as Q
from tests.fixtures.synthetic import SITE_A, SITE_B, generate

FIXTURES = Path(__file__).parent / "fixtures"
AMBIGUOUS = FIXTURES / "SYNTHETIC_ambiguous_test.xlsx"


@pytest.fixture(scope="module")
def site_a() -> pd.DataFrame:
    return generate(SITE_A)


@pytest.fixture(scope="module")
def run_a(site_a):
    return G.run(site_a, "SYNTHETIC_site_A")


def _defects(state) -> dict:
    return {d["defect"]: d for d in state["result"]["defects"]}


# --------------------------------------------------------------------------- structure
def test_six_nodes_one_conditional_edge_at_assess():
    g = G.build().get_graph()
    nodes = {n for n in g.nodes if not n.startswith("__")}
    assert nodes == {"INSPECT", "PLAN", "EXECUTE", "ASSESS", "ADAPT", "REPORT"}
    conditional = {e.source for e in g.edges if e.conditional}
    assert conditional == {"ASSESS"}
    assert {(e.source, e.target) for e in g.edges if not e.conditional} >= {
        ("INSPECT", "PLAN"), ("PLAN", "EXECUTE"), ("EXECUTE", "ASSESS"), ("ADAPT", "EXECUTE")}


def test_refusals_are_the_five_and_only_the_five():
    """Every refusal rule named anywhere in intake or the graph is one of the five."""
    names = set()
    for f in ("src/cleaning/intake.py", "src/ingestion/graph.py"):
        for m in re.finditer(r'refuse\(\s*"([^"]+)"', (PROJECT_ROOT / f).read_text(encoding="utf-8")):
            names.add(m.group(1))
    assert names <= set(G.REFUSALS), names - set(G.REFUSALS)


def test_no_llm_anywhere_in_ingestion():
    """No threshold, parameter or rule is chosen by a language model: no ingestion module imports one."""
    llm = ("src.llm", "src.synthesize", "google", "anthropic", "openai", "src.agents")
    for f in [*Path(PROJECT_ROOT / "src" / "ingestion").glob("*.py"), PROJECT_ROOT / "src/qc.py",
              PROJECT_ROOT / "src/physics.py", PROJECT_ROOT / "src/fitted.py", PROJECT_ROOT / "src/cleaning/intake.py",
              PROJECT_ROOT / "src/cleaning/record.py"]:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not any(m.startswith(x) for m in mods for x in llm), (f.name, mods)


# --------------------------------------------------------------------------- the ambiguous fixture
@pytest.mark.skipif(not AMBIGUOUS.exists(), reason="fixture not present")
def test_ambiguous_fixture_processes_with_the_fahrenheit_day_repaired():
    """The Fahrenheit day used to refuse the file. The repair ladder converts it because the data confirms the
    conversion: the converted values land on the same hours of the days either side. Every other defect keeps its
    own outcome."""
    from src.cleaning import repair as R
    raw = pd.read_excel(AMBIGUOUS, sheet_name="data")
    st = G.run(raw, AMBIGUOUS.name)
    r = st["result"]
    assert r["status"] == "ok" and r["refusal"] is None
    rep = next(x for x in r["repairs"] if x["defect"] == R.TEMP_UNITS and x["column"] == "Ambient_Temp_C")
    assert rep["outcome"] == "repaired" and rep["rows"] == 24       # ANSWER_KEY count_in_file
    assert rep["days"] == ["2012-03-12"] and rep["repair"].startswith("°F → °C")
    assert rep["after"] <= rep["threshold"] < rep["before"]
    assert "2012-03-11" in rep["reference"] and "2012-03-13" in rep["reference"]
    assert r["repair_summary"]["applied"] == 1
    fixed = st["fixed"].set_index("Date_Time")["Ambient_Temp_C"]
    day12 = fixed.loc["2012-03-12"]
    assert len(day12) == 24 and day12.between(15, 35).all()         # °C now, like the days either side
    assert "too aggressive" not in str(r).lower()
    d = _defects(st)
    assert d["Mixed units in one column"]["action"] == "repaired" and d["Mixed units in one column"]["count"] == 24
    num = d["Sentinel standing in for null (numeric: -999, -9999, 9999 ...)"]["detail"]
    assert "GHI_Wm2: 14" in num and "Module_Temp_C: 9" in num and "Ambient_Temp_C: 7" in num
    assert d["Sentinel standing in for null (text: NA, N/A, null, missing, empty ...)"]["count"] == 5
    assert "3 nulled" in d["Text in a numeric column"]["detail"]
    assert "Notes" in d["Null: whole column"]["detail"]
    assert "2 agreed exactly, 1 disagreed" in d["Duplicate timestamps"]["detail"]
    assert d["Null: leading or trailing (target)"]["count"] == 9
    assert d["Unsorted or out-of-order timestamps"]["count"] > 0
    assert "15 min: 3" in d["Irregular sampling interval"]["detail"]
    assert "Array_ID" in d["Constant or zero-variance column"]["detail"]
    # zero counts are reported, never omitted
    assert any(x["count"] == 0 and x["action"] == "none found" for x in r["defects"])
    assert r["llm_calls"] == 0


# --------------------------------------------------------------------------- a clean synthetic site
def test_synthetic_site_runs_with_no_human_input_and_recovers_its_parameters(run_a):
    r = run_a["result"]
    assert r["status"] == "ok" and r["nodes"][:4] == ["INSPECT", "PLAN", "EXECUTE", "ASSESS"]
    lad = {x["ladder"]: x for x in r["ladders"]}
    assert lad["temperature coefficient"]["value"] == pytest.approx(SITE_A.gamma, abs=0.0003)
    assert lad["capacity"]["value"] == pytest.approx(SITE_A.capacity_w * 0.96, rel=0.03)    # 0.96 = generator derate
    assert lad["irradiance type"]["value"] == "poa"
    loc = lad["location"]["value"]
    assert loc["latitude"] == pytest.approx(SITE_A.lat, abs=3.0) and loc["tilt"] == pytest.approx(SITE_A.tilt, abs=5)
    assert lad["daylight window"]["rung"] == "solar geometry"
    by = {c["name"]: c for c in r["checks"]}
    assert by["closure GHI / (DHI + DNI cos z)"]["state"] == Q.RAN
    assert all(c["state"] in (Q.RAN, Q.NOT_APPLICABLE, Q.COULD_NOT_RUN, Q.SUPPRESSED) for c in r["checks"])
    assert all(c["source"] in (Q.LIB, Q.OURS) for c in r["checks"])
    assert 0.8 < r["performance_ratio"]["median"] < 1.1


def test_two_sites_share_no_fitted_value(run_a):
    rb = G.run(generate(SITE_B), "SYNTHETIC_site_B")["result"]
    va = {x["ladder"]: x["value"] for x in run_a["result"]["ladders"]}
    vb = {x["ladder"]: x["value"] for x in rb["ladders"]}
    for k in ("capacity", "temperature coefficient"):
        assert va[k] != vb[k]
    assert rb["ladders"] and vb["capacity"] == pytest.approx(SITE_B.capacity_w * 0.96, rel=0.03)


# --------------------------------------------------------------------------- the two degraded copies
def test_copy_without_module_temperature_estimates_gamma_and_says_so(site_a):
    st = G.run(site_a.drop(columns=[SITE_A.columns["tmod"]]), "A without module temperature")
    lad = {x["ladder"]: x for x in st["result"]["ladders"]}
    g = lad["temperature coefficient"]
    assert g["level"] == 2 and g["extra"]["estimated"] is True and "ESTIMATED" in g["method"]
    assert any("no module temperature column" in t for t in g["tried"])
    assert any("temperature coefficient" in d for d in st["result"]["degradations"])


def test_copy_with_one_irradiance_column_records_consistency_could_not_run(site_a):
    c = SITE_A.columns
    st = G.run(site_a.drop(columns=[c["ghi"], c["dhi"], c["dni"]]), "A with POA only")
    by = {x["name"]: x for x in st["result"]["checks"]}
    for name in ("closure GHI / (DHI + DNI cos z)", "diffuse ratio DHI / GHI"):
        assert by[name]["state"] == Q.COULD_NOT_RUN
    assert st["result"]["status"] == "ok"
    # a tilted column alone cannot separate latitude from tilt: the joint fit is recorded but not accepted
    loc = {x["ladder"]: x for x in st["result"]["ladders"]}["location"]
    assert loc["level"] == 3 and any("trade off" in t for t in loc["tried"])


# --------------------------------------------------------------------------- energy-only files
def test_energy_only_file_becomes_mean_power_per_interval():
    """'No power OR energy column' is the refusal: an energy column is converted (dE/dt), never refused."""
    b = generate(SITE_B)
    c = SITE_B.columns
    e = b.assign(energy_wh=b[c["power"]] * 1.0).drop(columns=[c["power"]])        # hourly rows: Wh per interval = W
    st = G.run(e, "B as per-interval energy")
    r = st["result"]
    assert r["status"] == "ok" and r["mapping"]["power"] == "power_from_energy_W"
    assert any(d["defect"] == "Energy column converted to power" for d in r["defects"])
    cap = {x["ladder"]: x for x in r["ladders"]}["capacity"]["value"]
    assert cap == pytest.approx(SITE_B.capacity_w * 0.96, rel=0.05)


def test_energy_column_without_a_stated_unit_is_refused_naming_it():
    b = generate(SITE_B)
    c = SITE_B.columns
    st = G.run(b.assign(energy=b[c["power"]]).drop(columns=[c["power"]]), "unit not stated")
    r = st["result"]
    assert r["refusal"]["rule"] == "No power or energy column" and "'energy'" in r["refusal"]["detail"]


# --------------------------------------------------------------------------- ASSESS
def test_pr_median_far_from_one_re_derives_capacity_instead_of_flagging_rows(site_a):
    wrong = site_a.assign(rated_power_w=SITE_A.capacity_w * 3)          # a stated nameplate three times too large
    st = G.run(wrong, "A with a wrong stated capacity")
    r = st["result"]
    assert r["nodes"].count("EXECUTE") == 2 and "ADAPT" in r["nodes"]   # one retry, no more
    assert any("capacity is wrong" in f["diagnosis"] for f in r["findings"])
    cap = {x["ladder"]: x for x in r["ladders"]}["capacity"]
    assert cap["rung"] != "stated in the file" and cap["value"] == pytest.approx(SITE_A.capacity_w * 0.96, rel=0.05)
    assert 0.8 < r["performance_ratio"]["median"] < 1.1
    assert len(r["adaptations"]) == 1


def test_checks_that_do_not_run_fail_loudly(site_a, monkeypatch):
    monkeypatch.setattr(Q, "irradiance_checks", lambda *a, **k: [])
    monkeypatch.setattr(Q, "weather_checks", lambda *a, **k: [])
    monkeypatch.setattr(Q, "power_checks", lambda *a, **k: [])
    st = G.run(site_a, "A with every check disabled")
    assert st["result"]["status"] == "failed: checks not running"
    assert any("FAIL LOUDLY" in f["action"] for f in st["result"]["findings"])
