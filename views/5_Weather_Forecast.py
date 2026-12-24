"""Weather forecast"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.ui import LEVEL_ICON, SERIES, get_forecast, header, pick_location, show, style
from utils.weather import describe, farm_alerts

header("🌦️ Weather forecast", "Live seven-day forecast from Open-Meteo, with alerts for field work.")
with st.columns(2)[0]:
    place = pick_location("weather")
days = get_forecast(place)
if not days:
    st.stop()


def val(v, unit="", digits=0):
    return "–" if v is None else f"{v:.{digits}f}{unit}"


today = days[0]
st.subheader(f"Today in {place[0]}: {' '.join(describe(today['code']))}")
for col, (name, text) in zip(st.columns(5), (
        ("High", val(today["t_max"], " °C")), ("Low", val(today["t_min"], " °C")), ("Rain", val(today["rain"], " mm", 1)),
        ("Wind", val(today["wind"], " km/h")), ("UV index", val(today["uv"])))):
    col.metric(name, text)

st.subheader("Farm alerts")
alerts = farm_alerts(days)
for x in alerts:
    st.markdown(f"{LEVEL_ICON[x['level']]} **{pd.Timestamp(x['date']):%a %d %b}: {x['title']}.** {x['text']}")
if not alerts:
    st.success("No weather alerts in the next seven days.")

dates = [f"{pd.Timestamp(d['date']):%a %d}" for d in days]
left, right = st.columns(2, gap="large")
with left:
    fig = go.Figure()
    for name, key, color in (("High", "t_max", SERIES[1]), ("Low", "t_min", SERIES[0])):
        fig.add_scatter(name=name, x=dates, y=[d[key] for d in days], mode="lines+markers", line=dict(color=color, width=2),
                        marker=dict(size=8), hovertemplate="%{y:.0f} °C")
    fig.update_layout(hovermode="x unified")
    show(style(fig, "Temperature", y="°C"), "temp")
with right:
    fig = go.Figure()
    for name, key, color in (("Rain", "rain", SERIES[0]), ("Evaporation (ET₀)", "et0", SERIES[1])):
        fig.add_bar(name=name, x=dates, y=[d[key] for d in days], marker=dict(color=color, cornerradius=4), hovertemplate="%{y:.1f} mm")
    fig.update_layout(barmode="group", hovermode="x unified")
    show(style(fig, "Rain and evaporation", y="mm"), "rain")

table = pd.DataFrame([{"Day": f"{pd.Timestamp(d['date']):%a %d %b}", "Weather": " ".join(describe(d["code"])), "High °C": d["t_max"],
                       "Low °C": d["t_min"], "Rain mm": d["rain"], "Wind km/h": d["wind"], "Humidity %": d["humidity"], "UV": d["uv"]} for d in days])
st.dataframe(table, hide_index=True, width="stretch")
st.download_button("Download forecast (CSV)", table.to_csv(index=False).encode("utf-8-sig"), "forecast.csv", "text/csv")
