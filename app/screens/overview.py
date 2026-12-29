import plotly.graph_objects as go
import streamlit as st
from ui import BLUES, INK, load_metrics, load_table, percent, percent_column, share_bars, show

metrics = load_metrics()
districts = load_table("districts.csv")
rates = load_table("failure_rates.csv")
inspection = metrics["test"]["inspection"][1]

st.title("Which water pumps need attention?")
st.markdown(
    "In rural Tanzania a broken pump can mean a long walk for water. PumpHealth learns from "
    f"{metrics['training_pumps']:,} surveyed pumps to point repair teams to the ones most likely to need work."
)

not_working = districts["non functional"].sum() / districts["pumps"].sum()
columns = st.columns(3)
columns[0].metric("Pumps not working", percent(not_working), border=True)
columns[1].metric(
    "Riskiest 20%: visits that find a problem",
    percent(inspection["hit_rate"]),
    border=True,
    help=(
        "Measured on pumps the model had not seen. Dry pumps are left out because they are easy to spot. "
        "A problem means the pump needs repair or does not work."
    ),
)
columns[2].metric("The same visits, chosen at random", percent(inspection["hit_rate_random"]), border=True)

st.subheader("Where pumps have failed")
region = st.selectbox("Region", ["All regions", *sorted(districts["region"].unique())], width=320)
shown = districts if region == "All regions" else districts[districts["region"] == region]
shown = shown.assign(failed=shown["non functional"] / shown["pumps"])

left, right = st.columns([3, 2], gap="large")
with left:
    figure = go.Figure(
        go.Scattermap(
            lat=shown["latitude"],
            lon=shown["longitude"],
            mode="markers",
            marker={
                "size": (shown["pumps"] ** 0.5 * 0.7).clip(9, 34),
                "color": shown["failed"],
                "colorscale": BLUES,
                "cmin": 0,
                "cmax": 0.8,
                "opacity": 0.85,
                "colorbar": {
                    "title": {"text": "Not working", "font": {"color": INK}},
                    "tickformat": ".0%",
                    "thickness": 10,
                    "len": 0.6,
                    "outlinewidth": 0,
                },
            },
            customdata=shown[["lga", "region", "failed", "pumps"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b>, %{customdata[1]}<br>%{customdata[2]:.0%} not working"
                "<br>%{customdata[3]:,} pumps<extra></extra>"
            ),
        )
    )
    zoom = 4.6 if region == "All regions" else 6.2
    center = {"lat": shown["latitude"].mean(), "lon": shown["longitude"].mean()}
    figure.update_layout(map={"style": "carto-positron", "center": center, "zoom": zoom})
    show(figure, 460)
    st.caption("One circle per district. Larger circles have more pumps; darker circles have more failures.")
with right:
    st.dataframe(
        shown.assign(failed=shown["failed"] * 100).sort_values("failed", ascending=False)[
            ["lga", "region", "failed", "pumps"]
        ],
        hide_index=True,
        height=460,
        column_config={
            "lga": "District",
            "region": "Region",
            "failed": percent_column("Not working", bar=True),
            "pumps": st.column_config.NumberColumn("Pumps", format="localized"),
        },
    )

st.subheader("What failed pumps have in common")
st.caption("Share of pumps not working. These are patterns in the survey, not proof of a cause.")
for column, factor in zip(st.columns(3, gap="large"), ["Water quantity", "Pump age", "Payment"], strict=True):
    rows = rates[rates["factor"] == factor]
    if factor != "Pump age":
        rows = rows.sort_values("failed_share", ascending=False)
    else:
        rows = rows.sort_values("value", key=lambda values: values.str.extract(r"(\d+)")[0].astype(int))
        rows = rows.sort_values("value", key=lambda values: values.str.startswith("Over"), kind="stable")
    names = [value.capitalize() for value in rows["value"]]
    hover = [f"{percent(s)} of {n:,} pumps" for s, n in zip(rows["failed_share"], rows["pumps"], strict=True)]
    with column:
        st.markdown(f"**{factor}**")
        show(share_bars(names, rows["failed_share"].tolist(), hover), 230, key=factor)
