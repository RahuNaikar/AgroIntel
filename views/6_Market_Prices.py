"""Market prices"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.market import MarketFileError, monthly_average, read_market_file, summarize
from utils.ui import SERIES, hbar, header, load_csv, show, style

header("💰 Market prices", "Explore price trends in the sample data, or upload prices from your own market.")

with st.expander("Use my own prices"):
    st.markdown("Upload a CSV with the columns `date`, `crop` and `price_per_quintal`. Prices from "
                "[Agmarknet](https://agmarknet.gov.in/) work after you rename the columns.")
    file = st.file_uploader("Price file", type="csv")
    st.download_button("Download an example file", load_csv("market_data.csv").groupby("crop").tail(4).to_csv(index=False), "example_prices.csv", "text/csv")

if file:
    try:
        prices = read_market_file(file)
    except MarketFileError as e:
        st.error(str(e))
        st.stop()
    st.success(f"Using your file: {len(prices):,} prices for {prices['crop'].nunique()} crops.")
else:
    prices = load_csv("market_data.csv")
    st.warning("These are simulated sample prices for 2022–2024. They are not real mandi rates.", icon="⚠️")

crops = sorted(prices["crop"].unique())
colors = {c: SERIES[i % len(SERIES)] for i, c in enumerate(crops)}
a, b = st.columns([3, 1])
chosen = a.multiselect("Crops", crops, default=crops[:3], max_selections=4)
PERIODS = {"Last 3 months": 3, "Last 6 months": 6, "Last 12 months": 12, "All dates": None}
months = PERIODS[b.selectbox("Period", list(PERIODS), index=2)]
if not chosen:
    st.info("Choose at least one crop.")
    st.stop()

start = prices["date"].max() - pd.DateOffset(months=months) if months else prices["date"].min()
fig = go.Figure()
for crop in chosen:
    part = prices[(prices["crop"] == crop) & (prices["date"] >= start)]
    fig.add_scatter(name=crop, x=part["date"], y=part["price_per_quintal"], mode="lines" if len(part) > 1 else "markers",
                    line=dict(color=colors[crop], width=2), hovertemplate="₹%{y:,.0f}")
fig.update_layout(hovermode="x unified", showlegend=True)
show(style(fig, "Price per quintal (100 kg)", 400, y="₹"), "trend")

st.subheader("Latest prices")
st.dataframe(pd.DataFrame([summarize(prices, c) for c in crops]), hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="₹%,.0f") for c in ("Latest", "12-month average", "12-month high", "12-month low")}
             | {"Change in 3 months": st.column_config.NumberColumn(format="%+.1f%%")})

crop = st.selectbox("Average price by month for", chosen)
monthly = monthly_average(prices, crop)
show(hbar(monthly.index, monthly.values, f"{crop}: average price by month", [f"₹{v:,.0f}" for v in monthly], 420), "monthly")
st.caption(f"Highest average in this data: **{monthly.idxmax()}**. Past prices do not guarantee future ones.")
