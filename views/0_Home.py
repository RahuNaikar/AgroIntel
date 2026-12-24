"""Home"""

import streamlit as st

from utils.crops import CROP_PROFILES

st.title("🌿 AgroIntel")
st.markdown("#### Plan a crop, look after it and check the numbers behind each suggestion.")

a, b, c = st.columns(3)
a.metric("Crops compared", len(CROP_PROFILES))
b.metric("Tools", 9)
c.metric("Weather", "Live, 7 days")

st.page_link("views/9_Farm_Plan.py", label="**Start here: make a farm plan** from your soil test and local weather", icon="📋")

TOOLS = [
    ("views/1_Crop_Recommendation.py", "🌾", "Crop recommendation", "Ranks 23 crops for your soil and climate and shows why.", "Random forest"),
    ("views/2_Yield_Prediction.py", "📈", "Yield prediction", "Estimates tonnes per hectare, with a likely range.", "Gradient boosting"),
    ("views/4_Fertilizer_Advisor.py", "🧪", "Fertilizer advisor", "Turns a soil test into kilograms and bags to buy.", "Soil-test calculation"),
    ("views/5_Weather_Forecast.py", "🌦️", "Weather forecast", "Seven days for any place in India, with farm alerts.", "Live data"),
    ("views/7_Irrigation_Advisor.py", "💧", "Irrigation advisor", "Says which days to water and how much.", "FAO-56 water balance"),
    ("views/3_Leaf_Health_Check.py", "🍃", "Leaf health check", "Measures yellow, brown, orange and white areas on a leaf.", "Image processing"),
    ("views/6_Market_Prices.py", "💰", "Market prices", "Explore price trends in sample data or your own file.", "Sample data"),
    ("views/8_Analytics_Dashboard.py", "📊", "Analytics and models", "Compare crops and see how well the models really do.", "Test results"),
]
for start in range(0, len(TOOLS), 4):
    for col, (path, icon, name, text, method) in zip(st.columns(4), TOOLS[start:start + 4]):
        with col.container(border=True, height="stretch"):
            st.page_link(path, label=f"**{name}**", icon=icon)
            st.write(text)
            st.caption(method)

st.subheader("What is real and what is simulated")
st.markdown("""
- **Live:** the weather forecast.
- **Published values:** fertilizer doses, soil-test ratings and crop water use. They are general figures, so confirm them locally.
- **Simulated:** the data used to train the crop and yield models, and the sample market prices. No farm records were used.
""")
