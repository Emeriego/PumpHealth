"""Things the screens share: colours, status names, saved results and chart styling."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pumphealth.config import APP_ASSETS, LABELS, METRICS_PATH

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#c4c9d1", "#191919", "#666666", "#e8ebf0"
BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

STATUS = {
    "functional": {"name": "Working", "color": "#0aac23", "icon": ":material/check_circle:"},
    "functional needs repair": {"name": "Needs repair", "color": "#fbb315", "icon": ":material/build:"},
    "non functional": {"name": "Not working", "color": "#dc3c3d", "icon": ":material/cancel:"},
}
STATUS_NAMES = [STATUS[label]["name"] for label in LABELS]


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(APP_ASSETS / name)


def percent(value: float) -> str:
    return f"{value:.0%}"


def percent_column(label: str, bar: bool = False, **options):
    """For values already multiplied by 100: Streamlit's own percent format shows two decimals."""
    if bar:
        return st.column_config.ProgressColumn(label, format="%.0f%%", min_value=0, max_value=100, **options)
    return st.column_config.NumberColumn(label, format="%.0f%%", **options)


def show(figure: go.Figure, height: int, key: str | None = None) -> None:
    figure.update_layout(
        height=height,
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        font={"color": INK, "size": 14},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        bargap=0.35,
        hoverlabel={"bgcolor": "white", "font": {"color": INK}},
    )
    figure.update_xaxes(automargin=True)
    figure.update_yaxes(automargin=True)
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False}, key=key)


def share_bars(names: list[str], shares: list[float], hover: list[str], colors=BLUE) -> go.Figure:
    """Horizontal bars for shares between 0 and 1, with the value written at the end of each bar."""
    figure = go.Figure(
        go.Bar(
            x=shares,
            y=names,
            orientation="h",
            marker={"color": colors, "cornerradius": 4},
            text=[percent(share) for share in shares],
            textposition="outside",
            textfont={"color": INK},
            hovertext=hover,
            hoverinfo="text",
            cliponaxis=False,
        )
    )
    figure.update_xaxes(range=[0, 1.12], visible=False)
    figure.update_yaxes(autorange="reversed", ticks="", tickfont={"color": INK}, ticksuffix="  ")
    return figure
