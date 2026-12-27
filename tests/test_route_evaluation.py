import pytest

from scripts.evaluate_routes import decide, evaluate

SITE = "forecast-location-2024-08-12"
SITES = [dict(site_id=SITE, site_name="Rooftop")]


def test_identifier_is_not_intent_or_a_date():
    _, calls = decide(f"What was the MAE of {SITE} on 2024-10-03?", SITES)
    assert calls == [
        {
            "name": "compare_actual_vs_predicted",
            "arguments": {"site_id": SITE, "start": "2024-10-03"},
        }
    ]
    _, calls = decide(f"Is {SITE} validated?", SITES)
    assert [c["name"] for c in calls] == ["get_site_status"]
    _, calls = decide(f"Explain why {SITE} is not validated", SITES)
    assert any(c["name"] == "get_validation_metrics" for c in calls)


def test_no_tools_on_unbound_or_action():
    assert decide("Delete " + SITE, SITES)[1] == []
    assert decide("What is the forecast for my site?", SITES)[1] == []
    assert decide("What is the largest stadium in the world?", SITES) == (
        "out_of_scope",
        [],
    )


def test_route_and_argument_scoring_are_separate():
    item = dict(
        id="1",
        question=f"Quality at {SITE}",
        expected_route="data",
        expected_tools=["get_quality_summary"],
        expected_args={"get_quality_summary": {"site_id": "other"}},
    )
    assert evaluate([item], SITES)["correct"] == dict(route_ok=1, tool_ok=1, args_ok=0)
    with pytest.raises(ValueError):
        evaluate([item, item], SITES)
