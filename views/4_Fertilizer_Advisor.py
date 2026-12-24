"""Fertilizer advisor"""

import pandas as pd
import streamlit as st

from utils.crops import FERTILIZER_DOSE
from utils.predictor import SOIL_RATINGS, fertilizer_plan
from utils.ui import header

header("🧪 Fertilizer advisor", "Copy the values from your Soil Health Card to get a dose and a shopping list.")

left, right = st.columns([2, 3], gap="large")
with left.container(border=True):
    crop = st.selectbox("Crop", list(FERTILIZER_DOSE))
    area = st.number_input("Farm area (hectares)", 0.1, 1000.0, 1.0, 0.5, help="1 hectare is about 2.47 acres.")
    st.subheader("Soil test")
    n = st.number_input("Available nitrogen, N (kg/ha)", 0, 1000, 240)
    p = st.number_input("Available phosphorus, P (kg/ha)", 0, 200, 15)
    k = st.number_input("Available potassium, K (kg/ha)", 0, 1500, 200)
    ph = st.number_input("Soil pH", 3.5, 10.0, 6.8, 0.1)

plan = fertilizer_plan(crop, n, p, k, ph, area)
with right:
    icon = {"Low": "🔽", "Medium": "✅", "High": "🔼"}
    for col, (name, rating) in zip(st.columns(3), plan["ratings"].items()):
        col.metric(f"Soil {name}", f"{icon[rating]} {rating}")
    st.subheader(f"What to buy for {area:g} ha of {crop.lower()}")
    st.dataframe(pd.DataFrame([{"Fertilizer": x["product"], "Per hectare (kg)": x["kg_per_ha"], "Total (kg)": x["total_kg"],
                                "Bags": f"{x['bags']:g} × {x['bag_kg']} kg"} for x in plan["products"]]), hide_index=True, width="stretch")
    d = plan["dose_kg_ha"]
    st.markdown(f"**Nutrient dose:** {d['N']:g} kg nitrogen, {d['P2O5']:g} kg phosphate (P₂O₅) and {d['K2O']:g} kg potash (K₂O) per hectare.")
    st.markdown(f"**pH:** {plan['ph_note']}")
    st.markdown("**When to apply:** give DAP, SSP and MOP at sowing. Split urea into two or three doses, and do not apply it before heavy rain.")
    with st.expander("How this is worked out"):
        st.markdown(f"""
1. Each soil value is rated. Medium means {SOIL_RATINGS['nitrogen'][0]}–{SOIL_RATINGS['nitrogen'][1]} kg/ha for nitrogen,
   {SOIL_RATINGS['phosphorus'][0]}–{SOIL_RATINGS['phosphorus'][1]} for phosphorus and {SOIL_RATINGS['potassium'][0]}–{SOIL_RATINGS['potassium'][1]} for potassium.
2. The crop's general dose is raised by 25% for a low rating and cut by 25% for a high one.
3. DAP covers the phosphate, SSP fills any gap, urea supplies the remaining nitrogen and MOP the potash.
""")
    st.caption("These are general doses. Follow your Soil Health Card or state recommendation where it differs.")
