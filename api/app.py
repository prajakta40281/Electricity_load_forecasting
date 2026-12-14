from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

app = FastAPI(title="India Load Forecasting API")

HERE = Path(__file__).parent  
bundle = joblib.load(HERE / "xgboost_load_forecaster.joblib") 
data = pd.read_csv(HERE / "demo_data.csv", parse_dates=["datetime"]).set_index("datetime")

@app.get("/predict")
def predict(time: str = "2025-04-07 18:00:00"):
    try:
        row = data.loc[[pd.Timestamp(time)]]
    except (KeyError, ValueError):
        raise HTTPException(404, "No data for that hour. Use a 2025 hour from January to June.")
    pred = bundle["model"].predict(row[bundle["features"]])[0]
    return {
        "time": time,
        "predicted_mw": round(float(pred), 2),
        "actual_mw": float(row["national_demand_mw"].iloc[0]),
    }
@app.get("/")
def home():
    return FileResponse(HERE / "index.html")