"""Farm plan: fertilizer, watering and weather in one place"""

import pandas as pd
import streamlit as st

from utils.crops import FERTILIZER_DOSE, IRRIGATION_METHODS, SOIL_WATER, STAGES, WATER_PROFILES
from utils.predictor import fertilizer_plan, irrigation_plan
from utils.report import farm_report
from utils.ui import LEVEL_ICON, get_forecast, header, irrigation_chart, pick_location, show
from utils.weather import farm_alerts

header("📋 Farm plan", "Fertilizer, this week's watering and weather alerts for one field, ready to download.")

crops = [c for c in WATER_PROFILES if c in FERTILIZER_DOSE]
left, right = st.columns([2, 3], gap="large")
with left.container(border=True):
    place = pick_location("plan")
    crop = st.selectbox("Crop", crops)
    stage = st.selectbox("Growth stage", list(STAGES))
    area = st.number_input("Farm area (hectares)", 0.1, 1000.0, 1.0, 0.5)
    soil = st.selectbox("Soil", list(SOIL_WATER), index=2)
    method = st.selectbox("Irrigation method", list(IRRIGATION_METHODS))
    moisture = st.slider("Water left in the soil (%)", 0, 100, 60, 5)
    st.markdown("**Soil test (kg/ha)**")
    a, b, c = st.columns(3)
    n = a.number_input("N", 0, 1000, 240, help="Available nitrogen")
    p = b.number_input("P", 0, 200, 15, help="Available phosphorus")
    k = c.number_input("K", 0, 1500, 200, help="Available potassium")
    ph = st.number_input("Soil pH", 3.5, 10.0, 6.8, 0.1)

with right:
    fert = fertilizer_plan(crop, n, p, k, ph, area)
    st.subheader("Fertilizer")
    st.dataframe(pd.DataFrame([{"Fertilizer": x["product"], "Total (kg)": x["total_kg"], "Bags": f"{x['bags']:g} × {x['bag_kg']} kg"}
                               for x in fert["products"]]), hide_index=True, width="stretch")
    st.caption(fert["ph_note"])

    days = [d for d in get_forecast(place) or [] if d["et0"] is not None and d["rain"] is not None]
    water, dates, alerts = None, [], []
    st.subheader("Watering this week")
    if days:
        dates = [f"{pd.Timestamp(d['date']):%a %d}" for d in days]
        water = irrigation_plan(crop, stage, soil, moisture, [d["et0"] for d in days], [d["rain"] for d in days], area, method)
        due = [f"**{d}** ({x['irrigate_mm']:g} mm)" for d, x in zip(dates, water["days"]) if x["irrigate_mm"] > 0]
        st.markdown("Water on: " + ", ".join(due) if due else "No irrigation needed this week.")
        show(irrigation_chart(dates, water["days"]), "plan_water")
        st.subheader("Weather alerts")
        found = farm_alerts(days)
        alerts = [f"{pd.Timestamp(x['date']):%a %d %b}: {x['title']}. {x['text']}" for x in found]
        for x, text in zip(found, alerts):
            st.markdown(f"{LEVEL_ICON[x['level']]} {text}")
        if not found:
            st.markdown("No weather alerts this week.")
    else:
        st.info("The watering plan needs a location and a forecast.")

    today = pd.Timestamp.now(tz="Asia/Kolkata")
    st.download_button("Download the plan", farm_report(place[0] if place else "No location", crop, area, f"{today:%d %b %Y}", fert, water, dates, alerts),
                       f"farm-plan-{crop.lower()}.html", "text/html", type="primary")
    st.caption("Open the file in a browser to print it or save it as a PDF.")
