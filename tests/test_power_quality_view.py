from streamlit.testing.v1 import AppTest

from app.components import failure
from src.cleaning.record import derived_domain_from_report


def test_domain_accepts_text_and_structured_notes():
    assert derived_domain_from_report({"notes": ["power only"]}) == {}
    note = {"rule": "validity_domain", "derived_domain": {"irradiance": {"min": 50}}}
    assert derived_domain_from_report({"notes": ["comment", note]}) == note["derived_domain"]


def test_hourly_power_quality_view():
    at = AppTest.from_string("""
import pandas as pd
import numpy as np
from app.components.upload_chain import clean_output
from src.ingestion.pipeline import analyse, read

times = pd.date_range('2020-01-01', periods=30*24, freq='h')
power = 3000*np.maximum(0., np.sin((times.hour.to_numpy()-6)*np.pi/12))
power[12] = -100
power[35] = np.nan
power[57:65] = 1500
df = pd.DataFrame(dict(timestamp=times, ac_power_w=power)).drop(index=83)
up = analyse(read(df.to_csv(index=False).encode(), "power.csv"), "power")
assert not up.refusal
state = up.state
assert state["power_only"]
assert len(state["report"].gaps) == 1
clean_output(dict(steps={"clean":{"status":"ok"}}, ingest=state, report=state["report"]))
""", default_timeout=45).run()
    assert not at.exception
    assert failure.FAILURES not in at.session_state or not at.session_state[failure.FAILURES]
    assert any("120 min" in m.value for m in at.markdown)
    assert any("validity chart" in m.value for m in at.caption)
    assert len(at.get("vega_lite_chart")) >= 2
