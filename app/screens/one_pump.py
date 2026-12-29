from datetime import date

import pandas as pd
import streamlit as st
from ui import STATUS, STATUS_NAMES, load_table, percent, share_bars, show

from pumphealth.config import LABELS
from pumphealth.predict import predict

districts = load_table("districts.csv")
UNKNOWN = "unknown"


def options(values: list[str]) -> list[str]:
    return [*values, UNKNOWN]


st.title("Check one pump")
st.markdown("Describe a pump and see its likely condition. Leave anything you don't know as *unknown*.")

form, answer = st.columns([3, 2], gap="large")
with form:
    first, second = st.columns(2)
    region = first.selectbox("Region", sorted(districts["region"].unique()), index=None, placeholder="Unknown")
    in_region = districts[districts["region"] == region]
    lga = second.selectbox("District", sorted(in_region["lga"]), index=None, placeholder="Unknown", disabled=not region)
    place = in_region[in_region["lga"] == lga].iloc[0] if lga else None

    first, second = st.columns(2)
    quantity = first.selectbox("Water quantity", options(["enough", "insufficient", "seasonal", "dry"]))
    built = second.number_input("Year built", 1960, date.today().year, value=None, placeholder="Unknown")
    waterpoint = first.selectbox(
        "Type of water point",
        options(
            [
                "communal standpipe",
                "communal standpipe multiple",
                "hand pump",
                "improved spring",
                "cattle trough",
                "dam",
                "other",
            ]
        ),
    )
    extraction = second.selectbox(
        "How the water is lifted",
        options(
            [
                "gravity",
                "nira/tanira",
                "submersible",
                "swn 80",
                "mono",
                "india mark ii",
                "afridev",
                "ksb",
                "other - rope pump",
                "windmill",
                "other",
            ]
        ),
    )
    payment = first.selectbox(
        "How people pay",
        options(["never pay", "pay per bucket", "pay monthly", "pay annually", "pay when scheme fails", "other"]),
    )
    population = second.number_input("People served", 0, 50_000, value=None, placeholder="Unknown")

    with st.expander("More details"):
        first, second = st.columns(2)
        source = first.selectbox(
            "Water source",
            options(
                [
                    "spring",
                    "shallow well",
                    "machine dbh",
                    "river",
                    "rainwater harvesting",
                    "hand dtw",
                    "lake",
                    "dam",
                    "other",
                ]
            ),
            index=9,
            help="machine dbh: borehole drilled by machine. hand dtw: tube well drilled by hand.",
        )
        quality = second.selectbox(
            "Water quality", options(["soft", "salty", "milky", "coloured", "fluoride"]), index=5
        )
        management = first.selectbox(
            "Who runs it",
            options(["vwc", "wug", "water board", "wua", "private operator", "parastatal", "water authority", "other"]),
            index=8,
            help="vwc: village water committee. wug: water user group. wua: water user association.",
        )
        permit = second.selectbox("Has a permit", options(["True", "False"]), index=2)

pump = pd.DataFrame(
    [
        {
            "date_recorded": date.today().isoformat(),
            "amount_tsh": 0,
            "gps_height": place["gps_height"] if lga else 0,
            "longitude": place["longitude"] if lga else 0,
            "latitude": place["latitude"] if lga else 0,
            "population": population or 0,
            "construction_year": built or 0,
            "basin": place["basin"] if lga else UNKNOWN,
            "lga": lga or UNKNOWN,
            "public_meeting": UNKNOWN,
            "permit": permit,
            "scheme_management": UNKNOWN,
            "extraction_type": extraction,
            "management": management,
            "payment": payment,
            "water_quality": quality,
            "quantity": quantity,
            "source": source,
            "waterpoint_type": waterpoint,
            "funder": UNKNOWN,
            "installer": UNKNOWN,
        }
    ]
)

result = predict(pump).iloc[0]
status = STATUS[result["prediction"]]
shares = [float(result[f"p_{label.replace(' ', '_')}"]) for label in LABELS]
with answer, st.container(border=True):
    st.caption("Most likely condition")
    st.markdown(f"## {status['icon']} {status['name']}")
    hover = [f"{name}: {percent(share)}" for name, share in zip(STATUS_NAMES, shares, strict=True)]
    show(share_bars(STATUS_NAMES, shares, hover, [STATUS[label]["color"] for label in LABELS]), 170)
    if max(shares) < 0.6:
        st.warning("The model is unsure about this pump. Treat it as a hint only.", icon=":material/help:")
    st.caption("The answer updates as you change the form. It is an estimate and does not replace a visit.")
