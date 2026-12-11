import joblib
import pandas as pd
import requests

class LiveAQIPredictor:

    def __init__(self, model_path: str = "aqi_model.pkl"):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.api_url = "https://air-quality-api." "open-meteo.com" "/v1/air-quality"



    def fetch_live_hyderabad_pollutants(self) -> dict:
        params = {
            "latitude": 17.3850,
            "longitude": 78.4867,
            "current": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone",
        }
        response = requests.get(self.api_url, params=params, timeout=10)
        response.raise_for_status()
        current = response.json()["current"]

        # Map API fields to training feature names (convert CO from ug/m3 to mg/m3)
        return {
            "PM2.5": current["pm2_5"],
            "PM10": current["pm10"],
            "NO2": current["nitrogen_dioxide"],
            "CO": round(current["carbon_monoxide"] / 1000.0, 2),
            "SO2": current["sulphur_dioxide"],
            "O3": current["ozone"],
        }

    def get_health_advisory(self, bucket: str) -> str:
        advisories = {
            "Good": "Air quality is clean. Safe for all outdoor workouts and activities.",
            "Satisfactory": "Acceptable air quality. Sensitive individuals should monitor symptoms.",
            "Moderate": "Moderate pollution. Limit prolonged heavy outdoor exertion near traffic.",
            "Poor": "Unhealthy for sensitive groups. Wear a mask outdoors if you have asthma.",
            "Very Poor": "High health risk. Avoid outdoor exercise and keep windows closed.",
            "Severe": "Hazardous air quality. Stay indoors and use air purification if available.",
        }
        return advisories.get(bucket, "Monitor local air quality updates.")

    def predict_live(self) -> dict:
        pollutants = self.fetch_live_hyderabad_pollutants()
        input_df = pd.DataFrame([pollutants])[self.features]
        predicted_bucket = str(self.model.predict(input_df)[0])

        return {
            "pollutants": pollutants,
            "aqi_bucket": predicted_bucket,
            "advisory": self.get_health_advisory(predicted_bucket),
        }
