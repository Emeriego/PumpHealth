import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui import BLUES, INK, STATUS_NAMES, load_metrics, percent, percent_column, show

from pumphealth.config import LABELS

metrics = load_metrics()
test = metrics["test"]
repair = test["per_class"]["functional needs repair"]

st.title("How good is it?")
st.markdown(
    f"The model was tested on {test['pumps']:,} pumps that were set aside before training. "
    f"It gets {percent(test['accuracy'])} of them right."
)
st.warning(
    f"**Known weakness:** it finds only {percent(repair['recall'])} of the pumps that work but need repair. "
    "They are rare in the data and look much like working pumps. Use the risk order, not only the label.",
    icon=":material/warning:",
)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Where it is right and wrong")
    matrix = pd.DataFrame(test["confusion_matrix"])
    shares = matrix.div(matrix.sum(axis=1), axis=0)
    figure = go.Figure(
        go.Heatmap(
            z=shares,
            x=STATUS_NAMES,
            y=STATUS_NAMES,
            zmin=0,
            zmax=1,
            colorscale=["#f4f7fb", *BLUES],
            showscale=False,
            xgap=2,
            ygap=2,
            customdata=matrix,
            hovertemplate="Really: %{y}<br>Predicted: %{x}<br>%{customdata:,} pumps (%{z:.0%})<extra></extra>",
        )
    )
    for row in range(3):
        for column in range(3):
            share = shares.iloc[row, column]
            color = "white" if share > 0.5 else INK
            figure.add_annotation(x=column, y=row, text=percent(share), showarrow=False, font={"color": color})
    figure.update_yaxes(autorange="reversed", title={"text": "Real condition", "standoff": 14}, ticks="")
    figure.update_xaxes(title={"text": "Predicted condition", "standoff": 14}, ticks="")
    show(figure, 340)
    st.caption("Each row adds up to 100% of the pumps with that real condition.")
with right:
    st.subheader("Result for each condition")
    st.dataframe(
        pd.DataFrame(
            {
                "Condition": STATUS_NAMES,
                "Found": [100 * test["per_class"][label]["recall"] for label in LABELS],
                "Correct when predicted": [100 * test["per_class"][label]["precision"] for label in LABELS],
                "Pumps": [int(test["per_class"][label]["support"]) for label in LABELS],
            }
        ),
        hide_index=True,
        column_config={
            "Found": percent_column("Found", help="Recall"),
            "Correct when predicted": percent_column("Correct when predicted", help="Precision"),
            "Pumps": st.column_config.NumberColumn(format="localized"),
        },
    )
    st.subheader("If a team can only visit some pumps")
    st.dataframe(
        pd.DataFrame(test["inspection"])[["share_visited", "hit_rate", "hit_rate_random", "share_of_problems_found"]]
        * 100,
        hide_index=True,
        column_config={
            "share_visited": percent_column("Visited", help="Riskiest pumps first"),
            "hit_rate": percent_column("Visits that find a problem"),
            "hit_rate_random": percent_column("At random"),
            "share_of_problems_found": percent_column("Problems found", help="Share of all pumps with a problem"),
        },
    )
    st.caption("Dry pumps are left out here. Almost all of them have failed, so they are easy to find without a model.")

st.subheader("Compared with simpler models")
st.markdown(
    "Macro-F1 averages the three conditions equally, so ignoring the rare one costs points. "
    "*New areas* means whole wards were hidden during training. That is harder and closer to real use."
)
table = (
    pd.DataFrame(metrics["cross_validation"])
    .rename(columns={"model": "Model"})
    .pivot(index="Model", columns="setting", values=["macro_f1", "accuracy"])
)
table.columns = [f"{'Macro-F1' if score == 'macro_f1' else 'Accuracy'}, {setting}" for score, setting in table.columns]
st.dataframe(table.sort_values("Macro-F1, new areas", ascending=False).style.format("{:.3f}"))
st.caption(f"5-fold cross-validation on the training pumps. The app uses {metrics['model']}.")
