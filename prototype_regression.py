import numpy as np
import xgboost as xgb
import csv
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Set seed for reproducible results
np.random.seed(42)

# ============================================================================
# STEP 1: CREATE SAMPLE DATA (LISTS)
# ============================================================================
n_regions = 100

vegetation_index = np.random.uniform(0.0, 1.0, n_regions).tolist()
rainfall_mm = np.random.uniform(300, 1500, n_regions).tolist()
mining_activity = np.random.uniform(0, 100, n_regions).tolist()
historical_extract = np.random.uniform(0, 1000, n_regions).tolist()

# Target calculation (synthetic ore quantity)
ore_quantity = []
for i in range(n_regions):
    val = (
        (1 - vegetation_index[i]) * 400
        + historical_extract[i] * 0.3
        + mining_activity[i] * 1.2
        - rainfall_mm[i] * 0.05
        + np.random.normal(0, 30)
    )
    ore_quantity.append(max(0, val))

DEMAND_BENCHMARK = 400.0

# ============================================================================
# STEP 2: BUILD FEATURE MATRIX X AND TARGET Y
# ============================================================================
X = []
for i in range(n_regions):
    X.append([
        vegetation_index[i],
        rainfall_mm[i],
        mining_activity[i],
        historical_extract[i]
    ])

y = ore_quantity

# Train/Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================================
# STEP 3: TRAIN REGULARIZED MODEL & PREDICT
# ============================================================================
model = xgb.XGBRegressor(
    n_estimators=50,
    max_depth=3,
    learning_rate=0.08,
    
    # --- REGULARIZATION PARAMETERS ---
    reg_alpha=0.1,            # L1 Regularization
    reg_lambda=1.2,           # L2 Regularization
    gamma=1.0,                # Minimum loss reduction
    subsample=0.8,            # 80% row sampling
    colsample_bytree=0.8,     # 80% feature sampling
    
    random_state=42
)

# FIX 1: Fit model before predicting
model.fit(X_train, y_train)

# FIX 2: Generate predictions for both Train (overfit check) and Test
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# ============================================================================
# STEP 4: ACCURACY METRICS REPORT
# ============================================================================
train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)
test_rmse = root_mean_squared_error(y_test, y_pred_test)
test_r2 = r2_score(y_test, y_pred_test)

print("=" * 80)
print("              MODEL PERFORMANCE & VALIDATION REPORT              ")
print("=" * 80)
print(f" Train MAE (Memorization Check) : {train_mae:.2f} tonnes")
print(f" Test MAE  (Real World Error)   : {test_mae:.2f} tonnes")
print(f" Test RMSE (Outlier Risk)       : {test_rmse:.2f} tonnes")
print(f" Test R²   (True Accuracy)      : {test_r2 * 100:.2f}%")
print("=" * 80)

# Generate predictions for all regions to build the final report
predictions = model.predict(X).tolist()

# ============================================================================
# STEP 5: DIAGNOSE SHORTFALL & MAP RECOMMENDATIONS
# ============================================================================
ACTION_MAP = {
    "No Shortfall": "None required.",
    "High Vegetation Cover": "Deploy SAR Radar or Hyperspectral imaging.",
    "Heavy Rainfall / Cloud Cover": "Schedule satellite passes during dry season.",
    "Low Infrastructure / Mining Activity": "Invest in local mining gear and roads.",
    "Under-Explored Area": "Conduct ground drilling surveys to confirm reserves.",
    "General Low Reserves": "Source ore from neighboring reserves."
}

results = []
for i in range(n_regions):
    pred = predictions[i]
    has_shortfall = pred < DEMAND_BENCHMARK
    missing_tonnes = max(0.0, DEMAND_BENCHMARK - pred)
    
    if not has_shortfall:
        reason = "No Shortfall"
    else:
        scores = {
            "High Vegetation Cover": max(0, vegetation_index[i] - 0.5),
            "Heavy Rainfall / Cloud Cover": max(0, (rainfall_mm[i] - 900) / 600),
            "Low Infrastructure / Mining Activity": max(0, (40 - mining_activity[i]) / 40),
            "Under-Explored Area": max(0, (400 - historical_extract[i]) / 400),
        }
        top_reason = max(scores, key=scores.get)
        reason = top_reason if scores[top_reason] > 0 else "General Low Reserves"

    results.append({
        "region_id": i,
        "predicted_ore": pred,
        "has_shortfall": has_shortfall,
        "missing_tonnes": missing_tonnes,
        "primary_reason": reason,
        "recommended_action": ACTION_MAP[reason]
    })

# ============================================================================
# STEP 6: PRINT REPORT & SAVE TO CSV
# ============================================================================
shortfall_regions = [r for r in results if r["has_shortfall"]]

for r in shortfall_regions[:5]:
    print(f"\n[Region #{r['region_id']}]")
    print(f"  Predicted Ore      : {r['predicted_ore']:.1f} tonnes")
    print(f"  Missing Ore        : {r['missing_tonnes']:.1f} tonnes")
    print(f"  Primary Reason     : {r['primary_reason']}")
    print(f"  Recommended Action : {r['recommended_action']}")

with open("simple_shortfall_report.csv", mode="w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 80)
print("Saved complete report to 'simple_shortfall_report.csv'")
model.save_model("model_2_regressor.json")