"""Crop recommendation"""

import streamlit as st

from utils.predictor import LIMITS, load_models, recommend_crop
from utils.ui import crop_label, fit_table, hbar, header, show, simulated_note

header("🌾 Crop recommendation", "Enter your soil and climate values. The list updates as you change them.")

left, right = st.columns([2, 3], gap="large")
with left.container(border=True):
    st.subheader("Soil nutrients (kg/ha)")
    a, b, c = st.columns(3)
    values = {
        "N": a.number_input("N", *LIMITS["N"], 80, help="Nitrogen"),
        "P": b.number_input("P", *LIMITS["P"], 48, help="Phosphorus"),
        "K": c.number_input("K", *LIMITS["K"], 40, help="Potassium"),
        "ph": st.slider("Soil pH", *map(float, LIMITS["ph"]), 6.5, 0.1),
    }
    st.subheader("Climate")
    values["temperature"] = st.slider("Average temperature (°C)", *map(float, LIMITS["temperature"]), 26.0, 0.5)
    values["humidity"] = st.slider("Humidity (%)", *map(float, LIMITS["humidity"]), 80.0, 1.0)
    values["rainfall"] = st.slider("Rainfall (mm)", *map(float, LIMITS["rainfall"]), 200.0, 5.0)

with right:
    with st.spinner("Loading the model…"):
        load_models()
    results = recommend_crop(**values)
    best = results[0]
    in_range = sum(c["status"] == "OK" for c in best["checks"])
    if best["probability"] < 0.4 or in_range < 4:
        st.warning(f"No strong match. **{crop_label(best['crop'])}** is the closest, with {in_range} of 7 values in its preferred range.")
    else:
        st.success(f"Best match: **{crop_label(best['crop'])}** ({best['probability']:.0%} model score, {in_range} of 7 values in range)")
    show(hbar([crop_label(r["crop"]) for r in results], [r["probability"] for r in results], "Top five matches",
              [f"{r['probability']:.0%}" for r in results]), "top5")
    pick = st.selectbox("Compare your values with", [r["crop"] for r in results], format_func=crop_label)
    st.dataframe(fit_table(next(r for r in results if r["crop"] == pick)["checks"]), hide_index=True, width="stretch")
    simulated_note("This model was trained on simulated data built from general crop ranges.")
