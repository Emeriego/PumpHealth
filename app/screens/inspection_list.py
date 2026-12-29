import pandas as pd
import streamlit as st
from ui import STATUS, load_table, percent_column

from pumphealth.config import APP_ASSETS, REQUIRED_COLUMNS
from pumphealth.data import InvalidDataError
from pumphealth.predict import predict

MAX_ROWS = 100_000


@st.cache_data(show_spinner="Checking pumps", max_entries=5)
def rank(pumps: pd.DataFrame) -> pd.DataFrame:
    """Riskiest pumps first. Risk is the chance that a pump needs repair or does not work."""
    predictions = predict(pumps)
    ranked = pumps.assign(
        condition=predictions["prediction"].map({label: status["name"] for label, status in STATUS.items()}),
        risk=1 - predictions["p_functional"],
    )
    return ranked.sort_values("risk", ascending=False, ignore_index=True)


st.title("Plan inspections")
st.markdown("Upload a list of pumps and get it back in the order they should be visited, riskiest first.")

upload = st.file_uploader("Pump list (CSV)", type="csv")
example = (APP_ASSETS / "example_pumps.csv").read_bytes()
left, right = st.columns([1, 3], vertical_alignment="center")
left.download_button("Download the example file", example, "example_pumps.csv", "text/csv", icon=":material/download:")
with right.popover("Columns the file needs"):
    st.markdown(", ".join(f"`{column}`" for column in REQUIRED_COLUMNS))

try:
    pumps = load_table("example_pumps.csv") if upload is None else pd.read_csv(upload, nrows=MAX_ROWS + 1)
    if len(pumps) > MAX_ROWS:
        raise InvalidDataError(f"The file has more than {MAX_ROWS:,} rows. Split it and upload the parts.")
    ranked = rank(pumps)
except InvalidDataError as error:
    st.error(str(error), icon=":material/error:")
    st.stop()
except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
    st.error("This file could not be read as a CSV table.", icon=":material/error:")
    st.stop()

if upload is None:
    st.info("Showing the example file. Its pumps are made up.", icon=":material/info:")

visits = st.slider("How many pumps can you visit?", 1, len(ranked), max(1, len(ranked) // 5)) if len(ranked) > 1 else 1
plan = ranked.head(visits)
columns = st.columns(3)
columns[0].metric("Pumps in the list", f"{len(ranked):,}", border=True)
columns[1].metric("Pumps to visit", f"{visits:,}", border=True)
columns[2].metric("Visits expected to find a problem", f"{plan['risk'].sum():.0f}", border=True)

first = [column for column in ("id", "risk", "condition", "lga", "quantity", "construction_year") if column in plan]
st.dataframe(
    plan[first].assign(risk=plan["risk"] * 100),
    hide_index=True,
    column_config={
        "id": st.column_config.NumberColumn("Pump", format="%d"),
        "risk": percent_column("Risk", bar=True),
        "condition": "Likely condition",
        "lga": "District",
        "quantity": "Water quantity",
        "construction_year": st.column_config.NumberColumn("Year built", format="%d"),
    },
)
st.download_button(
    "Download the visit plan",
    plan.to_csv(index=False).encode(),
    "visit_plan.csv",
    "text/csv",
    type="primary",
    icon=":material/download:",
)
