"""Shared look and chart helpers for every page."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import weather
from utils.crops import display_name

DATA = Path(__file__).resolve().parent.parent / "data"
INK, MUTED, GRID = "#e9efea", "#a3b0a6", "#26332a"
# Colour-blind-checked order. Charts always assign these in the same order.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
MAIN = SERIES[0]
LEVEL_ICON = {"serious": "🔴", "warning": "🟡"}

CSS = """
<style>
.block-container {max-width: 1200px; padding-top: 3.5rem;}
[data-testid="stMetric"] {background: #142019; border: 1px solid #2a3a2f; border-radius: 10px; padding: .8rem 1rem;}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
[data-testid="stMetricValue"] *, [data-testid="stPageLink"] p {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
</style>
"""


def header(title: str, intro: str):
    st.title(title)
    st.markdown(intro)


def simulated_note(what: str):
    st.caption(f"ℹ️ {what} Use it to explore, not to make a real farming decision.")


def style(fig: go.Figure, title: str, height: int = 340, x: str = "", y: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK), x=0, xanchor="left", y=0.98, yanchor="top"), height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED),
        margin=dict(l=10, r=20, t=80, b=10), bargap=0.35,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#142019", font=dict(color=INK)))
    fig.update_xaxes(title=x, gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    fig.update_yaxes(title=y, gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    return fig


def show(fig: go.Figure, key: str):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def hbar(labels, values, title, text, height=300, x=""):
    fig = go.Figure(go.Bar(x=list(values), y=list(labels), orientation="h", marker=dict(color=MAIN, cornerradius=4),
                           text=text, textposition="outside", cliponaxis=False, textfont=dict(color=INK),
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    style(fig, title, height, x=x)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, max([*values, 0.01]) * 1.18], showticklabels=False, showgrid=False)
    return fig


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"] if name == "market_data.csv" else None)


@st.cache_data(ttl=1800, show_spinner="Loading the forecast…")
def forecast(lat: float, lon: float) -> list[dict]:
    return weather.fetch_forecast(lat, lon)


@st.cache_data(ttl=86400, show_spinner="Searching…")
def find_place(name: str) -> list[dict]:
    return weather.search_place(name)


def pick_location(key: str):
    """City list plus a search for any town in India. Returns (name, lat, lon) or None."""
    other = "Search for another place…"
    city = st.selectbox("Location", [*weather.CITIES, other], key=f"{key}_city")
    if city != other:
        return (city, *weather.CITIES[city])
    text = st.text_input("Town or district in India", key=f"{key}_search", max_chars=60).strip()
    if len(text) < 3:
        st.caption("Type at least 3 letters.")
        return None
    try:
        places = find_place(text)
    except weather.WeatherError as e:
        st.warning(str(e))
        return None
    if not places:
        st.warning("No place found with that name. Check the spelling.")
        return None
    i = st.selectbox("Choose the match", range(len(places)), format_func=lambda n: places[n]["label"], key=f"{key}_match")
    return places[i]["label"], places[i]["lat"], places[i]["lon"]


def get_forecast(place):
    """Forecast days, or None after showing a friendly message."""
    if not place:
        return None
    try:
        return forecast(place[1], place[2])
    except weather.WeatherError as e:
        st.warning(str(e))
        return None


def fit_table(checks) -> pd.DataFrame:
    names = {"N": "Nitrogen (kg/ha)", "P": "Phosphorus (kg/ha)", "K": "Potassium (kg/ha)", "temperature": "Temperature (°C)",
             "humidity": "Humidity (%)", "ph": "Soil pH", "rainfall": "Rainfall (mm)"}
    mark = {"OK": "✅ In range", "Low": "🔽 Low", "High": "🔼 High"}
    return pd.DataFrame([{"Factor": names[c["factor"]], "Yours": f"{c['value']:g}",
                          "Preferred": f"{c['low']:g} – {c['high']:g}", "Result": mark[c["status"]]} for c in checks])


def crop_label(crop: str) -> str:
    return display_name(crop)


def irrigation_chart(dates, days):
    fig = go.Figure()
    for name, field, color in (("Irrigate", "irrigate_mm", SERIES[0]), ("Crop water use", "crop_use_mm", SERIES[1]),
                               ("Useful rain", "useful_rain_mm", SERIES[2])):
        fig.add_bar(name=name, x=dates, y=[d[field] for d in days], marker=dict(color=color, cornerradius=4),
                    hovertemplate="%{y:.1f} mm")
    fig.update_layout(barmode="group", hovermode="x unified")
    return style(fig, "Water balance by day", 360, y="mm")
