import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

class AQIModelPipeline:

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.features = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]
        self.target = "AQI_Bucket"

    def load_and_clean(self) -> pd.DataFrame:
        df = pd.read_csv(self.data_path)

        # Keep rows where the target AQI_Bucket is known
        df = df[self.features + [self.target]].dropna(subset=[self.target]).copy()

        # Drop rows where almost all sensor readings are missing
        df = df.dropna(thresh=4)
        return df

    def build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        )

    def train_and_evaluate(self, save_path: str = "aqi_model.pkl"):
        df = self.load_and_clean()
        X = df[self.features]
        y = df[self.target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = self.build_pipeline()
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        f1 = f1_score(y_test, preds, average="weighted")

        print(f"Clean AQI Records Trained: {len(X_train)}")
        print(f"Test Weighted F1-Score: {f1:.3f}\n")
        print(classification_report(y_test, preds))

        joblib.dump({"model": model, "features": self.features}, save_path)

if __name__ == "__main__":
    trainer = AQIModelPipeline("data/city_day.csv")
    trainer.train_and_evaluate()
