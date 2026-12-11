from src.api_client import LiveAQIPredictor
import streamlit as st

st.set_page_config(page_title="Hyderabad Live AQI Predictor", layout="centered")
st.title("🌬️ Hyderabad Live Air Quality & Health Advisor")
st.write(
    "Fetches real-time satellite/station pollutant readings via Open-Meteo API and classifies AQI risk."
)

@st.cache_resource
def load_service():
    return LiveAQIPredictor("aqi_model.pkl")

try:
    service = load_service()
except FileNotFoundError:
    st.error("Model file not found! Run `python src/pipeline.py` first.")
    st.stop()

if st.button("Fetch Live Hyderabad Air Quality", type="primary"):
    with st.spinner("Connecting to Open-Meteo API..."):
        try:
            result = service.predict_live()
            p = result["pollutants"]

            st.divider()
            st.subheader(f"Predicted Air Quality Status: {result['aqi_bucket']}")
            st.info(f"**Health Advisory:** {result['advisory']}")

            st.write("### Live Pollutant Readings (Hyderabad)")
            c1, c2, c3 = st.columns(3)
            c1.metric("PM2.5 (µg/m³)", p["PM2.5"])
            c2.metric("PM10 (µg/m³)", p["PM10"])
            c3.metric("NO₂ (µg/m³)", p["NO2"])

            c4, c5, c6 = st.columns(3)
            c4.metric("CO (mg/m³)", p["CO"])
            c5.metric("SO₂ (µg/m³)", p["SO2"])
            c6.metric("Ozone O₃ (µg/m³)", p["O3"])

        except Exception as e:
            st.error(f"Could not fetch live API data: {e}")
