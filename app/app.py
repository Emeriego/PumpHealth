"""PumpHealth dashboard. Start with: streamlit run app/app.py"""

import streamlit as st

st.set_page_config(page_title="PumpHealth", page_icon=":material/water_drop:", layout="wide")

st.html("<style>.block-container {padding-top: 4.5rem; max-width: 1200px}</style>")

page = st.navigation(
    [
        st.Page("screens/overview.py", title="Overview", icon=":material/map:", default=True),
        st.Page("screens/one_pump.py", title="Check one pump", icon=":material/water_drop:"),
        st.Page("screens/inspection_list.py", title="Plan inspections", icon=":material/checklist:"),
        st.Page("screens/model_quality.py", title="How good is it?", icon=":material/analytics:"),
    ],
    position="top",
)
page.run()

st.divider()
st.caption(
    "Data: Taarifa and the Tanzanian Ministry of Water, through DrivenData's Pump it Up competition. "
    "Built by Godwin Ojukwu and Gamaliel Toka at ReDI School."
)
