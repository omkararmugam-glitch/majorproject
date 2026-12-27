import pandas as pd

from scripts.check_adaptive import select_model


def test_selection_uses_only_completed_site_windows_before_embargo():
    rows = pd.DataFrame(dict(site="A", hours=720, actual=100., original=120., adaptive=101.,
                             start=pd.date_range("2021-01-01", periods=6, freq="30D", tz="UTC")))
    result = select_model(rows)
    assert result.chosen.tolist() == ["original"] * 4 + ["adaptive"] * 2
    rows.loc[3:, "actual"] = 120.
    assert select_model(rows).prediction.iloc[4] == 101.
    rows.loc[0, "site"] = "B"
    assert select_model(rows).prediction.iloc[4] == 120.
    rows.loc[0, "site"] = "A"
    rows.loc[1, "actual"] = float("nan")
    assert select_model(rows).prediction.iloc[4] == 120.
