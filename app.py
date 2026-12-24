"""AgroIntel – run with:  streamlit run app.py"""

import streamlit as st

from utils.ui import CSS

st.set_page_config(page_title="AgroIntel", page_icon="🌿", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

page = st.navigation({
    "": [st.Page("views/0_Home.py", title="Home", icon="🌿", default=True),
         st.Page("views/9_Farm_Plan.py", title="Farm plan", icon="📋", url_path="farm-plan")],
    "Plan the crop": [
        st.Page("views/1_Crop_Recommendation.py", title="Crop recommendation", icon="🌾", url_path="crop"),
        st.Page("views/2_Yield_Prediction.py", title="Yield prediction", icon="📈", url_path="yield"),
        st.Page("views/4_Fertilizer_Advisor.py", title="Fertilizer advisor", icon="🧪", url_path="fertilizer")],
    "Look after it": [
        st.Page("views/5_Weather_Forecast.py", title="Weather forecast", icon="🌦️", url_path="weather"),
        st.Page("views/7_Irrigation_Advisor.py", title="Irrigation advisor", icon="💧", url_path="irrigation"),
        st.Page("views/3_Leaf_Health_Check.py", title="Leaf health check", icon="🍃", url_path="leaf")],
    "Data": [
        st.Page("views/6_Market_Prices.py", title="Market prices", icon="💰", url_path="market"),
        st.Page("views/8_Analytics_Dashboard.py", title="Analytics and models", icon="📊", url_path="analytics")],
})
page.run()
st.divider()
st.caption("AgroIntel · Built by Rahul Naikar · [Source code](https://github.com/RahuNaikar/AgroIntel) · "
           "Weather by [Open-Meteo](https://open-meteo.com/)")
