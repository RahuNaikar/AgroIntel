"""Irrigation advisor"""

import pandas as pd
import streamlit as st

from utils.crops import IRRIGATION_METHODS, SOIL_WATER, STAGES, WATER_PROFILES
from utils.predictor import irrigation_plan
from utils.ui import get_forecast, header, irrigation_chart, pick_location, show

header("💧 Irrigation advisor", "Find out which days to water this week, and how much.")

left, right = st.columns([2, 3], gap="large")
with left.container(border=True):
    crop = st.selectbox("Crop", list(WATER_PROFILES), index=list(WATER_PROFILES).index("Tomato"))
    stage = st.selectbox("Growth stage", list(STAGES), index=2)
    soil = st.selectbox("Soil", list(SOIL_WATER), index=2)
    moisture = st.slider("Water left in the soil (%)", 0, 100, 60, 5, help="100% is a well-watered soil after it drains. 0% is when plants wilt.")
    method = st.selectbox("Irrigation method", list(IRRIGATION_METHODS))
    area = st.number_input("Farm area (hectares)", 0.1, 1000.0, 1.0, 0.5)
    source = st.radio("Weather", ["Live forecast", "Enter my own"], horizontal=True)
    if source == "Live forecast":
        days = get_forecast(pick_location("irrigation"))
    else:
        et0 = st.slider("Evaporation, ET₀ (mm a day)", 1.0, 12.0, 4.5, 0.1, help="About 3 to 4 on cool days and 6 to 8 on hot, dry days.")
        rain = st.slider("Rain (mm a day)", 0.0, 50.0, 0.0, 0.5)
        days = [{"date": d, "et0": et0, "rain": rain} for d in pd.date_range(pd.Timestamp.now(tz="Asia/Kolkata").date(), periods=7)]

with right:
    if days:
        days = [d for d in days if d["et0"] is not None and d["rain"] is not None]
    if not days:
        st.info("Choose a location, or enter your own weather, to see the plan.")
        st.stop()
    plan = irrigation_plan(crop, stage, soil, moisture, [d["et0"] for d in days], [d["rain"] for d in days], area, method)
    dates = [f"{pd.Timestamp(d['date']):%a %d}" for d in days]
    water_days = [(d, p) for d, p in zip(dates, plan["days"]) if p["irrigate_mm"] > 0]
    if water_days:
        st.success("Water on: " + ", ".join(f"**{d}** ({p['irrigate_mm']:g} mm)" for d, p in water_days))
    else:
        st.success(f"No irrigation needed in the next {len(days)} days.")
    a, b, c = st.columns(3)
    a.metric("Water to apply", f"{plan['total_mm']:g} mm")
    b.metric("For the farm", f"{plan['total_litres'] / 1000:,.0f} m³", help="1 m³ is 1,000 litres.")
    c.metric("Crop factor (Kc)", plan["kc"])
    show(irrigation_chart(dates, plan["days"]), "balance")
    with st.expander("How this is worked out"):
        st.markdown(f"""
This is a daily soil-water balance, based on the FAO-56 method.

1. The root zone can hold about **{plan['root_zone_capacity_mm']:g} mm** of usable water in this soil at this stage.
2. Each day the crop uses ET₀ × Kc. The plan counts 80% of rain as useful.
3. Water is due when the shortage reaches **{plan['allowed_deficit_mm']:g} mm**, before the crop is stressed.
4. The amount includes the usual losses of the chosen irrigation method.
""")
    if crop == "Rice":
        st.caption("Flooded rice also loses water by seepage, so it needs more than shown here.")
    st.caption("Crop and soil values are general. Check the soil by hand before you water.")
