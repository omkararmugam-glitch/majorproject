from dataclasses import replace

import pandas as pd
import pytest

from src.research_governance import Evidence, drift, manifest, review


def test_only_matched_independent_improvement_can_reach_review():
    base = Evidence(10, 12, 0.1, 1, 0, 0, 5, 100, 0.05, 0, 240, "same", True)
    better = replace(base, mae=8, delta_mae_ci_upper=-0.3, skill=0.2)

    def check(e):
        return review(base, e, p95_ms=10, peak_mib=200, minimum_gain=0.05)

    assert check(better) == []
    for case in [
        dict(independent=False),
        dict(sample_hash="other"),
        dict(physical_violations=1),
        dict(bias=4),
        dict(p95_ms=15),
        dict(peak_mib=220),
        dict(skill=float("nan")),
        dict(delta_mae_ci_upper=0.1),
        dict(ood_fraction=0.2),
    ]:
        assert check(replace(better, **case))


def test_drift_and_manifest(tmp_path):
    a = pd.Series(range(50))
    assert drift(a, a + 50)["outside_reference"] == 1
    assert drift(a * 0, a)["iqr_shift"] is None
    with pytest.raises(ValueError):
        drift(a, a[:5])
    p = tmp_path / "sample"
    p.write_text("1")
    before = manifest([p])
    p.write_text("2")
    assert before != manifest([p])
