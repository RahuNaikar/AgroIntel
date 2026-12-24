"""Yield prediction"""

import plotly.graph_objects as go
import streamlit as st

from utils.crops import YIELD_PROFILES
from utils.predictor import fertilizer_curve, load_models, predict_yield
from utils.ui import INK, MAIN, header, show, simulated_note, style

header("📈 Yield prediction", "Estimate the harvest for eight field crops, and see what more fertilizer would change.")

left, right = st.columns([2, 3], gap="large")
with left.container(border=True):
    crop = st.selectbox("Crop", list(YIELD_PROFILES))
    area = st.number_input("Farm area (hectares)", 0.1, 1000.0, 2.0, 0.5, help="1 hectare is about 2.47 acres.")
    values = {
        "crop": crop,
        "rainfall_mm": st.slider("Water over the season, rain plus irrigation (mm)", 200, 2000, YIELD_PROFILES[crop]["rain"], 10, key=f"rain_{crop}"),
        "temperature": st.slider("Average temperature (°C)", 12.0, 42.0, float(YIELD_PROFILES[crop]["temp"]), 0.5, key=f"temp_{crop}"),
        "fertilizer_kg": st.slider("Total fertilizer (kg/ha)", 0, 400, 150, 5),
    }

with right:
    with st.spinner("Loading the model…"):
        load_models()
    result = predict_yield(area_ha=area, **values)
    a, b, c = st.columns(3)
    a.metric("Expected yield", f"{result['yield_t_ha']:.2f} t/ha")
    b.metric("Likely range", f"{result['low_t_ha']:.1f} – {result['high_t_ha']:.1f} t/ha", help="About 8 in 10 simulated farms fall in this range.")
    c.metric("Whole farm", f"{result['total_t']:,.1f} t")

    curve = fertilizer_curve(**values)
    fig = go.Figure(go.Scatter(x=curve["fertilizer_kg"], y=curve["yield_t_ha"], mode="lines", line=dict(color=MAIN, width=2),
                               hovertemplate="%{x} kg/ha: %{y:.2f} t/ha<extra></extra>"))
    fig.add_scatter(x=[values["fertilizer_kg"]], y=[result["yield_t_ha"]], mode="markers+text", text=["You"], textposition="bottom center",
                    textfont=dict(color=INK), marker=dict(color=MAIN, size=11, line=dict(color=INK, width=2)), hoverinfo="skip")
    style(fig, "How fertilizer changes the estimate", x="Fertilizer (kg/ha)", y="Yield (t/ha)")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(rangemode="tozero")
    show(fig, "curve")
    simulated_note("This model was trained on simulated yields, not farm records.")
