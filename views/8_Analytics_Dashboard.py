"""Analytics and model results"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.crops import CROP_PROFILES, YIELD_PROFILES
from utils.predictor import load_models
from utils.ui import MAIN, crop_label, hbar, header, load_csv, show, style

BLUES = [[0, "#142019"], [0.35, "#1b64be"], [1, "#b6d5f8"]]
header("📊 Analytics and models", "Compare what crops need, explore the simulated yields and see how the models were tested.")
crops_tab, yield_tab, model_tab = st.tabs(["Crop needs", "Yield data", "Model results"])

with crops_tab:
    factors = {"Nitrogen": "N", "Phosphorus": "P", "Potassium": "K", "Temperature": "T", "Humidity": "H", "Soil pH": "ph", "Rainfall": "R"}
    units = {"T": "°C", "H": "%", "ph": "", "R": "mm"}
    middle = pd.DataFrame({f: {crop_label(c): sum(p[k]) / 2 for c, p in CROP_PROFILES.items()} for f, k in factors.items()})
    scaled = (middle - middle.min()) / (middle.max() - middle.min())
    text = [[f"{p[k][0]:g}–{p[k][1]:g} {units.get(k, 'kg/ha')}" for k in factors.values()] for p in CROP_PROFILES.values()]
    fig = go.Figure(go.Heatmap(z=scaled, x=list(factors), y=middle.index, customdata=text, colorscale=BLUES, xgap=2, ygap=2,
                               hovertemplate="%{y}, %{x}: %{customdata}<extra></extra>", colorbar=dict(title="Need", tickvals=[0, 1], ticktext=["Lowest", "Highest"])))
    style(fig, "What each crop prefers, compared with the others", 640)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    show(fig, "needs")
    st.dataframe(pd.DataFrame(text, columns=list(factors), index=middle.index), width="stretch")

with yield_tab:
    df = load_csv("yield_data.csv")
    crop = st.selectbox("Crop", list(YIELD_PROFILES))
    part = df[df["crop"] == crop]
    st.caption(f"{len(part):,} simulated records for {crop.lower()}. These are not farm measurements.")
    a, b = st.columns(2, gap="large")
    for col, (field, label, width) in zip((a, b), (("rainfall_mm", "Seasonal water (mm)", 200), ("temperature", "Average temperature (°C)", 3))):
        bins = (part[field] // width * width + width / 2)
        avg = part.groupby(bins)["yield_tons_ha"].mean()
        fig = go.Figure(go.Scatter(x=avg.index, y=avg, mode="lines+markers", line=dict(color=MAIN, width=2), marker=dict(size=8),
                                   hovertemplate="%{x:g}: %{y:.2f} t/ha<extra></extra>"))
        style(fig, f"Average yield by {label.split(' (')[0].lower()}", x=label, y="t/ha")
        fig.update_yaxes(rangemode="tozero")
        with col:
            show(fig, field)
    st.download_button("Download the yield data (CSV)", df.to_csv(index=False), "yield_data.csv", "text/csv")

with model_tab:
    with st.spinner("Loading the models…"):
        m = load_models()["metrics"]
    c, y = m["crop"], m["yield"]
    st.warning("Both models were tested on simulated data held back from training. The scores show that they learned the simulation. "
               "They do not show accuracy on real farms.", icon="⚠️")
    st.subheader("Crop recommendation: random forest")
    for col, (name, value, tip) in zip(st.columns(4), (
            ("Test accuracy", f"{c['accuracy']:.1%}", f"{c['test_rows']} test rows, {c['classes']} crops. A random guess scores {c['baseline_accuracy']:.0%}."),
            ("Correct crop in top 3", f"{c['top3_accuracy']:.1%}", "How often the right crop is among the first three."),
            ("Macro F1", f"{c['macro_f1']:.2f}", "Balances missed and wrong answers for every crop. 1 is perfect."),
            ("5-fold accuracy", f"{c['cv_mean']:.1%}", f"Average of five training splits, ± {c['cv_std']:.1%}."))):
        col.metric(name, value, help=tip)
    a, b = st.columns([3, 2], gap="large")
    with a:
        names = [crop_label(x) for x in c["labels"]]
        fig = go.Figure(go.Heatmap(z=np.array(c["confusion"]), x=names, y=names, colorscale=BLUES, xgap=1, ygap=1, showscale=False,
                                   hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} rows<extra></extra>"))
        style(fig, "Actual crop (rows) and predicted crop (columns)", 560)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(tickangle=-60, showgrid=False)
        show(fig, "confusion")
    with b:
        labels = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "ph": "Soil pH"}
        imp = sorted(c["importance"].items(), key=lambda x: -x[1])
        show(hbar([labels.get(k, k.capitalize()) for k, _ in imp], [v for _, v in imp], "What the model relies on", [f"{v:.0%}" for _, v in imp], 340), "importance")
        st.markdown("Most mistakes are between crops with similar needs, such as mung bean and black gram.")
    st.subheader("Yield prediction: gradient boosting")
    for col, (name, value, tip) in zip(st.columns(3), (
            ("R² on test rows", f"{y['r2']:.2f}", "Share of the variation explained, measured as a share of each crop's maximum. 1 is perfect."),
            ("Average error", f"{y['mae_share_of_max']:.1%} of maximum", f"Always guessing the average would be off by {y['baseline_mae_share_of_max']:.0%}."),
            ("Likely range is right", f"{y['range_coverage']:.0%}", "Share of test rows inside the predicted range. The target is 80%."))):
        col.metric(name, value, help=tip)
    st.dataframe(pd.DataFrame({"Crop": y["mae_by_crop"].keys(), "Average error (t/ha)": y["mae_by_crop"].values()}), hide_index=True)
