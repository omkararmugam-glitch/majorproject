"""The quality rules come from standards: BSRN / QCRad limits as functions of Sa and zenith, the comparison tests,
the POA rule, the -4 W/m² lower bound, and every check's state recorded (ran / not applicable / could not run)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import physics as PH
from src import qc as Q


def test_library_tables_equal_the_primary_source():
    """pvanalytics' QCRad tables say what Long & Dutton say (BSRN QC V2.0 p.1-2), transcription in src.physics."""
    for lib, paper in ((PH.QCRAD_PHYSICAL, PH.BSRN_PHYSICAL), (PH.QCRAD_EXTREME, PH.BSRN_EXTREME)):
        for k in ("ghi", "dhi", "dni"):
            assert lib[f"{k}_ub"] == {x: paper[k][x] for x in ("mult", "exp", "min")}
            assert lib[f"{k}_lb"] == paper[k]["lb"]


def test_dni_extremely_rare_exponent_is_0_2_and_is_the_direct_horizontal_1_2_over_mu0():
    """Verified on p.2: DNI max Sa 0.95 mu0^0.2 + 10; the direct-horizontal form is Sa 0.95 mu0^1.2 + 10."""
    assert PH.BSRN_EXTREME["dni"]["exp"] == 0.2
    mu0 = np.linspace(0.05, 1, 20)
    sa = 1361.0
    dni_ub = 0.95 * sa * mu0 ** 0.2 + 10
    direct_horizontal_ub = 0.95 * sa * mu0 ** 1.2 + 10
    np.testing.assert_allclose((dni_ub - 10) * mu0, direct_horizontal_ub - 10)


def test_lower_bound_is_minus_four_quarantined_below_clamped_above():
    t = pd.Series(pd.date_range("2021-06-21 06:00", periods=5, freq="h"))
    g = pd.Series([-10.0, -4.5, -3.9, -0.5, 300.0])
    checks = {c.name: c for c in Q.irradiance_checks({"irradiance": g}, {"irradiance": "poa"}, t, None)}
    below = checks["irradiance: below the physical lower bound"]
    clamp = checks["irradiance: thermal-offset negatives clamped to 0"]
    assert below.mask.tolist() == [True, True, False, False, False] and below.action == Q.QUARANTINE
    assert clamp.mask.tolist() == [False, False, True, True, False] and clamp.action == Q.CLAMP


def test_no_fixed_irradiance_ceiling_the_poa_bound_moves_with_the_date():
    """Sa is ~1412 W/m² at perihelion (January) and ~1321 at aphelion (July): the same reading can pass in one and
    fail in the other."""
    t = pd.Series(pd.to_datetime(["2021-01-03 12:00", "2021-07-04 12:00"]))
    g = pd.Series([1470.0, 1470.0])
    c = next(c for c in Q.irradiance_checks({"irradiance": g}, {"irradiance": "poa"}, t, None)
             if c.name.startswith("irradiance: POA above Sa"))
    assert c.mask.tolist() == [False, True]


def test_poa_is_never_judged_by_the_ghi_limit():
    """A tilted plane at low winter sun legitimately exceeds the GHI limit; as POA it must pass."""
    t = pd.Series(pd.to_datetime(["2021-12-21 09:00"]))
    zen = np.array([75.0])
    sa = Q.extraterrestrial(t)[0]
    ghi_limit = 1.5 * sa * np.cos(np.radians(75.0)) ** 1.2 + 100
    g = pd.Series([ghi_limit + 150.0])                        # above the GHI limit, far below Sa
    as_ghi = {c.name: c for c in Q.irradiance_checks({"g": g}, {"g": "ghi"}, t, zen)}
    as_poa = {c.name: c for c in Q.irradiance_checks({"g": g}, {"g": "poa"}, t, zen)}
    assert as_ghi["g: GHI physically possible limit"].n_flagged == 1
    assert not any(c.n_flagged for c in as_poa.values() if c.action == Q.QUARANTINE)


def test_consistency_tests_record_could_not_run_when_components_are_missing():
    t = pd.Series(pd.date_range("2021-06-21 06:00", periods=3, freq="h"))
    checks = Q.irradiance_checks({"g": pd.Series([100.0, 300.0, 500.0])}, {"g": "ghi"}, t, np.array([70, 50, 30.]))
    by = {c.name: c for c in checks}
    for name in ("closure GHI / (DHI + DNI cos z)", "diffuse ratio DHI / GHI"):
        assert by[name].state == Q.COULD_NOT_RUN and "DHI, DNI" in by[name].reason
        assert by[name].n_flagged == 0 and by[name].n_evaluated == 0       # never counted as passed


def test_location_dependent_limits_could_not_run_without_a_location():
    t = pd.Series(pd.date_range("2021-06-21 06:00", periods=3, freq="h"))
    by = {c.name: c for c in Q.irradiance_checks({"g": pd.Series([1.0, 2.0, 3.0])}, {"g": "ghi"}, t, None)}
    assert by["g: GHI physically possible limit"].state == Q.COULD_NOT_RUN


def test_closure_runs_and_flags_an_inconsistent_component():
    t = pd.Series(pd.to_datetime(["2021-06-21 12:00", "2021-06-21 13:00"]))
    zen = np.array([30.0, 35.0])
    dni = pd.Series([800.0, 800.0])
    dhi = pd.Series([100.0, 100.0])
    ghi = pd.Series([dhi[0] + dni[0] * np.cos(np.radians(30)), 1.4 * (dhi[1] + dni[1] * np.cos(np.radians(35)))])
    by = {c.name: c for c in Q.irradiance_checks({"G": ghi, "D": dhi, "N": dni}, {"G": "ghi", "D": "dhi", "N": "dni"},
                                                 t, zen)}
    assert by["closure GHI / (DHI + DNI cos z)"].mask.tolist() == [False, True]


def test_performance_ratio_definition():
    p = pd.Series([800.0, 400.0])
    g = pd.Series([1000.0, 500.0])
    assert Q.performance_ratio(p, g, 1000.0)["pr"] == pytest.approx(0.8)
    tc = Q.performance_ratio(p, g, 1000.0, module_temp_c=pd.Series([45.0, 45.0]), gamma_per_c=-0.004)
    assert tc["pr_temperature_corrected"] == pytest.approx(0.8 / (1 - 0.004 * 20))
    assert tc["iec_text_verified"] is False
