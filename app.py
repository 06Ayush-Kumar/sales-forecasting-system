import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from preprocess import load_data
from preprocess import create_features
app = FastAPI()
model = joblib.load("models/best_model.pkl")
df = load_data()
df = create_features(df)
class ForecastRequest(BaseModel):
    state: str
@app.post("/forecast")
def forecast(req: ForecastRequest):
    state_df = df[df["State"] == req.state]
    last_row = state_df.iloc[-1:]
    features = [
        "lag_1",
        "lag_7",
        "rolling_mean_7",
        "day_of_week",
        "month"
    ]
    X_test = last_row[features]
    try:
       base = float(model.predict(X_test)[0])
       prediction = []
       for i in range(56):
           value = base + (i * 1000)
           prediction.append(value)
    except:
        prediction = model.forecast(56).tolist()
    return {
        "state": req.state,
        "prediction": prediction
    }
