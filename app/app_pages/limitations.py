"""LIMITATIONS (assurance): the canonical list, the same content the API's GET /limitations serves."""
import streamlit as st

from app.components import artifacts, ui

SKIP = {"id", "applies_to", "statement", "sources", "training_ranges", "registered_sites"}


def render() -> None:
    st.caption("The system's bounds, as data. This is the list GET /limitations returns, read from the same function, "
               "so the app and the API cannot disagree.")
    for item in artifacts.limitations():
        with ui.card("notice"):
            ui.card_head(item["id"].replace("_", " ").capitalize(), "notice", glyph="info",
                         chips=[f"applies to {', '.join(item.get('applies_to', []))}"])
            st.markdown(item["statement"])
            facts = {k: v for k, v in item.items() if k not in SKIP and not isinstance(v, (dict, list))}
            if facts:
                st.html('<div class="ui-row">' + "".join(
                    f'<span class="chip num">{ui.e(k.replace("_", " "))}: {ui.e(v)}</span>' for k, v in facts.items())
                    + "</div>")
            for k in ("tier2_mae_by_regime_w", "training_ranges"):
                if isinstance(item.get(k), dict):
                    with st.expander(k.replace("_", " ")):
                        st.json(item[k])
    ui.provenance_footer(source="api.routes.system.limitations(), computed from the model sidecars and "
                         "data/knowledge_base/sources.csv", computed=artifacts.now())


render()
