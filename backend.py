from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import xgboost as xgb

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

df = pd.read_csv("dataset1_reserve_prospecting.csv")

model_1 = xgb.XGBClassifier()
model_1.load_model("model_1_classifier.json")

model_2 = xgb.XGBRegressor()
model_2.load_model("model_2_regressor.json")

DEMAND_BENCHMARK = 250.0

ACTION_MAP = 
{
    "No Shortfall": "None required.",
    "High Vegetation Cover": "Deploy SAR Radar or Hyperspectral imaging.",
    "Heavy Rainfall / Cloud Cover": "Schedule satellite passes during dry season.",
    "Low Infrastructure / Mining Activity": "Invest in local mining gear and roads.",
    "Under-Explored Area": "Conduct ground drilling surveys to confirm reserves.",
    "General Low Reserves": "Source ore from neighboring reserves."
}

class RegionRequest(BaseModel):
    min_lat: float
    max_lat: float
    min_lng: float
    max_lng: float
    rainfall_mm: float = 850.0
    mining_activity: float = 65.0

@app.post("/api/v1/analyze-region")
def analyze_region(request: RegionRequest):
    mask = (
        (df["latitude"] >= request.min_lat) & (df["latitude"] <= request.max_lat) &
        (df["longitude"] >= request.min_lng) & (df["longitude"] <= request.max_lng)
    )
    selected_points = df[mask].copy()

    if selected_points.empty:
        return {"error": "No coordinates found in the selected boundary."}

    feature_cols = ["swir_ratio", "ndvi", "slope_deg", "elevation_m", "dist_to_fault_m"]
    y_prob_pred = model_1.predict_proba(selected_points[feature_cols])
    ore_probabilities = y_prob_pred[:, 1]
    
    selected_points["Prob"] = ore_probabilities
    selected_points["Prediction"] = (ore_probabilities >= 0.50).astype(int)

    viable_points = selected_points[selected_points["Prediction"] == 1]
    n_viable = len(viable_points)

    historical_extract_calc = (n_viable * 900.0 * 10.0 * 3.5) / 1000.0
    vegetation_index_calc = float(selected_points["ndvi"].mean())
    rainfall_mm_val = request.rainfall_mm
    mining_activity_val = request.mining_activity

    X_model_2 = np.array([[
        vegetation_index_calc,
        rainfall_mm_val,
        mining_activity_val,
        historical_extract_calc
    ]])

    pred = float(model_2.predict(X_model_2)[0])
    has_shortfall = pred < DEMAND_BENCHMARK
    missing_tonnes = max(0.0, DEMAND_BENCHMARK - pred)

    if not has_shortfall:
        reason = "No Shortfall"
    else:
        scores = {
            "High Vegetation Cover": max(0.0, vegetation_index_calc - 0.5),
            "Heavy Rainfall / Cloud Cover": max(0.0, (rainfall_mm_val - 900.0) / 600.0),
            "Low Infrastructure / Mining Activity": max(0.0, (40.0 - mining_activity_val) / 40.0),
            "Under-Explored Area": max(0.0, (400.0 - historical_extract_calc) / 400.0),
        }
        top_reason = max(scores, key=scores.get)
        reason = top_reason if scores[top_reason] > 0.0 else "General Low Reserves"

    recommended_action = ACTION_MAP[reason]

    return {
        "region_summary": {
            "total_points": len(selected_points),
            "viable_ore_points": n_viable,
            "calculated_reserve_tonnes": round(historical_extract_calc, 2),
            "predicted_ore": round(pred, 2),
            "demand_benchmark": DEMAND_BENCHMARK,
            "has_shortfall": has_shortfall,
            "missing_tonnes": round(missing_tonnes, 2),
            "primary_reason": reason,
            "recommended_action": recommended_action
        },
        "heatmap_points": selected_points[["point_id", "latitude", "longitude", "Prob", "Prediction"]].to_dict(orient="records")
    }
