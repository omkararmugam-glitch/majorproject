import numpy as np
import pandas as pd
import pytest

from scripts.pvdaq_seasonal import design, gross, INVERTERS, LEADS, read_channels


@pytest.mark.parametrize("lead", LEADS)
def test_delayed_cutoff_applies_to_all_features(lead):
    t = pd.date_range("2019", periods=420 * 24, freq="h")
    values = pd.Series(np.arange(len(t), dtype=float), index=t)
    original = design(values, lead).iloc[-1]
    assert original["annual_median"] == values.iloc[-1 - 365 * 24]
    assert original["latest_0"] == values.iloc[-lead - 2]
    assert original["latest_2"] == values.iloc[-lead - 4]
    assert (
        original["recent_median"] == values.iloc[-1 - 24 * (1 + lead // 24)] - 13.5 * 24
    )
    values.iloc[-lead - 1 :] = -1.0
    pd.testing.assert_series_equal(original, design(values, lead).iloc[-1])


def test_no_inverter_imputation_or_double_count():
    values = pd.DataFrame(
        {
            INVERTERS[0]: [20.0, 40.0, np.nan, 1.0],
            INVERTERS[1]: [10.0, np.nan, 40.0, np.inf],
            "submodule": [10.0] * 4,
        }
    )
    assert gross(values).dropna().tolist() == [30.0]


def test_wrong_input_rejected_before_analysis(tmp_path):
    filename = "9068_ac_power_data.csv"
    (tmp_path / filename).write_text("not observations")
    with pytest.raises(ValueError, match="identity"):
        read_channels(tmp_path, filename, INVERTERS)
